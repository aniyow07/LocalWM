"""How fast would the planned model play on this machine? The networks are untrained: this measures speed and memory,
not picture quality.   python -m lastlocal.bench [--minutes 5] [--out bench.json]

One frame = `steps` denoising passes + one pass that stores the finished frame in the cache + decoding + copying the
picture to the CPU, with a full cache of 23 past and 8 recalled frames.
"""
import argparse
import json
import platform
import subprocess
import time

import torch

from . import model as M


class Player:
    """Everything one played frame needs, on fixed buffers, so that it can be recorded as a CUDA graph."""

    def __init__(self, net, dec, steps, dev, dt):
        self.net, self.dec, self.steps, self.dev = net, dec, steps, dev
        S, dh = M.PAST + M.RECALL, net.d // net.heads
        self.K = torch.randn(net.depth, M.N, net.heads, S, dh, device=dev, dtype=dt)
        self.V = torch.randn_like(self.K)
        self.noise = torch.zeros(M.C, M.GH, M.GW, device=dev, dtype=dt)
        self.sig = torch.zeros(M.SIGNALS, device=dev, dtype=dt)
        self.threat = torch.zeros(M.THREAT, M.GH, M.GW, device=dev, dtype=dt)
        self.pos = torch.zeros(1, device=dev)
        self.ts = torch.linspace(1, 0, steps + 1, device=dev)
        self.tgt, self.ctx = torch.ones(1, dtype=torch.long, device=dev), torch.zeros(1, dtype=torch.long, device=dev)
        self.tau = torch.full((1,), 0.05, device=dev)
        self.i, self.graph = 0, None

    @torch.inference_mode()
    def draw(self):
        x, last = self.noise.float(), None
        for i in range(self.steps):
            v, _, _ = self.net(x.to(self.noise.dtype), self.ts[i:i + 1], self.sig, self.threat, self.tgt, self.pos,
                               self.K, self.V)
            v = v.float()
            d = v if last is None else 1.5 * v - 0.5 * last        # second order, as noclip plays
            x, last = x + (self.ts[i + 1] - self.ts[i]) * d, v
        z = x.to(self.noise.dtype)
        _, k, v = self.net(z, self.tau, self.sig, self.threat, self.ctx, self.pos, self.K, self.V)
        return M.to_pic(self.dec(z[None])[0]), k, v

    def record(self):
        for _ in range(3):
            self.draw()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.res = self.draw()

    @torch.inference_mode()
    def frame(self):
        self.noise.normal_(); self.sig.normal_(); self.pos.fill_(float(self.i % 4096))
        if self.graph:
            self.graph.replay()
            pic, k, v = self.res
        else:
            pic, k, v = self.draw()
        slot = M.RECALL + self.i % M.PAST
        self.K[:, :, :, slot:slot + 1].copy_(k); self.V[:, :, :, slot:slot + 1].copy_(v)
        self.i += 1
        return pic.cpu()


def stats(ms):
    s = sorted(ms)
    q = lambda p: round(s[min(len(s) - 1, int(p * len(s)))], 2)
    return {"frames": len(s), "mean": round(sum(s) / len(s), 2), "p50": q(.5), "p95": q(.95), "p99": q(.99), "max": round(s[-1], 2)}


def run(player, seconds, fps=0):
    for _ in range(10):
        player.frame()
    ms, end, due = [], time.perf_counter() + seconds, time.perf_counter()
    while time.perf_counter() < end:
        t = time.perf_counter(); player.frame(); ms.append((time.perf_counter() - t) * 1000)
        if fps:                                               # wait for the next frame's time, as the game would
            due += 1 / fps
            time.sleep(max(0.0, due - time.perf_counter()))
            due = max(due, time.perf_counter() - 1 / fps)
    return stats(ms)


def smi():
    try:
        q = "temperature.gpu,power.draw,clocks.sm,memory.used"
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return repr(e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--short", type=float, default=30, help="seconds for each of the other runs")
    p.add_argument("--out", default="bench.json")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    dev, cuda = a.device, a.device == "cuda"
    dt = torch.bfloat16 if cuda else torch.float32
    free0 = torch.cuda.mem_get_info()[0] if cuda else 0
    res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name() if cuda else platform.processor(), "before": smi(), "runs": []}
    dec = M.Decoder().to(dev, dt).eval()

    def note(**kw):
        res["runs"].append(kw); print(json.dumps(kw), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)

    note(what="decoder", params=M.params(dec))
    for name, size in (("25M", {}), ("70M", dict(d=512, depth=12, heads=8))):
        net = M.NextFrame(**size).to(dev, dt).eval()
        note(what=name, params=M.params(net))
        for graph in ([False, True] if cuda else [False]):
            for steps in ((4, 6, 8, 12) if name == "25M" else (6, 8)):
                pl = Player(net, dec, steps, dev, dt)
                if graph:
                    pl.record()
                note(model=name, steps=steps, graph=graph, paced=0, ms=run(pl, a.short), gpu=smi())
                if name == "25M" and steps == 8:
                    for fps in (15, 10):
                        note(model=name, steps=steps, graph=graph, paced=fps, ms=run(pl, a.short, fps), gpu=smi())
                    if graph or not cuda:
                        note(model=name, steps=steps, graph=graph, paced=15, long=True, ms=run(pl, a.minutes * 60, 15), gpu=smi())
                        note(model=name, steps=steps, graph=graph, paced=0, long=True, ms=run(pl, a.minutes * 60), gpu=smi())
                        if cuda:
                            note(what="25M memory while playing", torch_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2),
                                 process_gb=round((free0 - torch.cuda.mem_get_info()[0]) / 2**30, 2))
                del pl
        if name == "25M":                                     # the work hidden in the dark: 1 view + 8 reference views
            rst = M.Reset().to(dev, dt).eval()
            state, rays = torch.randn(9, 70, 32, device=dev, dtype=dt), torch.randn(9, M.N, 6, device=dev, dtype=dt)
            pl, ms = Player(net, dec, 1, dev, dt), []
            for _ in range(30):
                t = time.perf_counter()
                with torch.inference_mode():
                    z = rst(state, rays)
                    for j in range(9):
                        net(z[j], pl.tau, pl.sig, pl.threat, pl.ctx, pl.pos, pl.K, pl.V)
                    dec(z[:1]).float().cpu()
                ms.append((time.perf_counter() - t) * 1000)
            note(what="reset in the dark, 9 views", params=M.params(rst), ms=stats(ms[5:]))
            del rst, pl
        del net
        if cuda:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
