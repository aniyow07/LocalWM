"""Trains the next-frame model on packed latents, and lets it dream.

  python -m lastlocal.train --data runs/ae --out runs/one --only 00000-0 --first 60 --length 64 --steps 3000 --mb 3     # one clip
  python -m lastlocal.train --data runs/ae --out runs/wm --steps 30000 --mb 12 --compile                               # the long run
  python -m lastlocal.train --data runs/ae --out runs/wm --dream 12 --split val                                        # only dream

How it learns (after noclip): the frames of a window enter twice, as lightly noised context and as targets mixed with noise.
Target i sees context 0..i-1, itself and the recalled frames, and learns the direction from noise to the frame. In half of the
batches most context frames are the model's own estimates, so that it learns to continue from its own mistakes.
Started again, it continues. RUN/log.jsonl holds the losses, RUN/model.pt the model.
"""
import argparse
import copy
import json
import math
import os
import subprocess
import time

import numpy as np
import torch

from . import autoencoder as AE
from . import clips as CL
from . import model as M
from . import record as REC
from . import render as R
from .dream import Dream

TAU, TAU_P = 0.3, 0.8               # noise on context: up to TAU, on this share of the frames
HAT_P, HAT_FRAMES, HAT_LO = 0.5, 0.75, 0.3
F = M.PAST + 1


def layout(dev):
    """Frames of the long pass: recalled, context, targets. -> stream ids, positions, who may see whom (without empty slots)"""
    R, i = M.RECALL, torch.arange(F, device=dev)
    stream = torch.cat((torch.full((R,), 2, device=dev), torch.zeros(F, dtype=torch.long, device=dev), torch.ones(F, dtype=torch.long, device=dev)))
    pos = torch.cat((torch.full((R,), M.MEM_POS, device=dev), i, i))
    see = torch.zeros(R + 2 * F, R + 2 * F, dtype=torch.bool, device=dev)
    see[:R, :R] = torch.eye(R, dtype=torch.bool, device=dev)
    c, t = slice(R, R + F), slice(R + F, R + 2 * F)
    see[c, c] = i[:, None] >= i[None]
    see[t, c] = i[:, None] > i[None]
    see[t, t] = i[:, None] == i[None]
    return stream, pos, see


def levels(shape, dev, g):
    r = lambda: torch.rand(shape, device=dev, generator=g)
    t = torch.where(r() < .9, torch.sigmoid(torch.randn(shape, device=dev, generator=g)), r())
    return t.clamp(1e-4, 1), TAU * r() ** 1.5 * (r() < TAU_P)


class Trainer:
    def __init__(self, net, dev, compiled=False, fade=0.0, black=None):
        """fade: share of windows whose past gets darker or brighter than it should. black [C, 9, 16]: a black picture's latent."""
        self.net, self.dev, self.fade, self.black = net, dev, fade, black
        self.fwd = torch.compile(net.train_pass) if compiled else net.train_pass
        self.stream, self.pos, self.see = layout(dev)

    def run(self, b, t, tau, g, ctx=None):
        """One pass over a batch from clips.Latents. -> velocity and noisy targets, noise"""
        lat, sig, threat, mem, ok, _, pose, mem_pose, things = b[:9]
        n = M.RECALL
        rnd = lambda x: torch.randn(x.shape, device=self.dev, generator=g)
        ex = lambda x: x[:, :, None, None, None]
        eps, mt = rnd(lat), TAU * torch.rand(mem.shape[:2], device=self.dev, generator=g) ** 1.5
        noisy = (1 - ex(t)) * lat + ex(t) * eps
        z = torch.cat(((1 - ex(mt)) * mem + ex(mt) * rnd(mem), (1 - ex(tau)) * (lat if ctx is None else ctx) + ex(tau) * rnd(lat), noisy), 1)
        zs, zt = sig.new_zeros(len(sig), n, sig.shape[2]), threat.new_zeros(len(sig), n, *threat.shape[2:])
        threat, zt = (M.told_maps(self.net.maps, h, p, things[:, None]) for h, p in ((threat, pose), (zt, mem_pose)))
        see = self.see.repeat(len(lat), 1, 1)
        see[:, n:, :n] = ok[:, None]
        with torch.autocast(self.dev, torch.bfloat16, enabled=self.dev == "cuda"):
            v = self.fwd(z, torch.cat((mt, tau, t), 1), torch.cat((zs, sig, sig), 1), torch.cat((zt, threat, threat), 1), self.stream, self.pos, see)
        return v[:, n + F:].float(), noisy, eps

    def faded(self, z, g):
        """The past z [B, F, C, 9, 16] with a level that wanders off, as the model's own pictures do. The encoder is nearly
        linear in the square root of brightness, so darker means closer to black. Some colour and contrast wander too."""
        B, n, C = z.shape[:3]
        r = lambda *s: torch.rand(s, device=self.dev, generator=g)
        norm = lambda *s: torch.randn(s, device=self.dev, generator=g)
        up = ((torch.arange(n, device=self.dev) + 1 - r(B, 1) * n * .6) / (1 + r(B, 1) * n)).clamp(0, 1)[:, :, None, None, None]
        k = 1 + up * (r(B, 1, 1, 1, 1) * 1.1 - .65)
        tint = norm(B, 1, C, 1, 1) * .08 + torch.nn.functional.interpolate(norm(B, C, 2, 3) * .12, (M.GH, M.GW), mode="bilinear")[:, None]
        return torch.where(r(B, 1, 1, 1, 1) < self.fade, self.black + k * (z - self.black) + up * tint, z)

    def loss(self, b, g, hat=False):
        lat, first = b[0], b[5]
        t, tau = levels(lat.shape[:2], self.dev, g)
        ctx = b[9] if len(b) > 9 else lat                               # the past it is shown, which may have lost its way
        if hat:
            t0 = HAT_LO + (1 - HAT_LO) * torch.rand(t.shape, device=self.dev, generator=g)
            with torch.no_grad():
                v, noisy, _ = self.run(b, t0, tau, g, ctx)
                true = (ctx == lat).flatten(2).all(-1).all(-1, keepdim=True)
                own = true & (torch.rand(t.shape, device=self.dev, generator=g) < HAT_FRAMES)
                ctx = torch.where(own[:, :, None, None, None], noisy - t0[:, :, None, None, None] * v, ctx)
        if self.fade:
            ctx = self.faded(ctx, g)
        v, _, eps = self.run(b, t, tau, g, ctx)
        w = 1 + b[2][:, :, :1]                                          # cells he covers count up to twice
        if self.net.maps > M.THREAT + M.PLACE:
            w = M.matters(M.crowd_map(b[6], b[8][:, None]))
        w = w * (1 + (first[:, None] & (torch.arange(F, device=self.dev) < 8)))[:, :, None, None, None]     # and so do frames after a reset
        return ((v - (eps - lat)) ** 2 * w).sum() / (w.sum() * lat.shape[2])


def load(path, dev, dt=None):
    ck = torch.load(path, map_location=dev, weights_only=True)
    net = M.NextFrame(**ck["size"])
    net.load_state_dict(ck["ema"])
    return net.to(dev, dt).eval(), ck


def dream(net, ae, lat, c, start, n, steps=8, recall=M.RECALL, given=8, own=True, tau=0.0):
    """Shows `given` recorded frames of clip c, then lets the model draw n more from the movements alone.
    -> its pictures, the recorded ones as the autoencoder gives them back"""
    d = Dream(net, steps, recall=recall, own=own, tau=tau)
    d.reset(lat.vlat[c, :CL.REFS], lat.vpose[c, :CL.REFS], seed=c, things=None if lat.things is None else lat.things[c])
    z = []
    for i in range(start, start + given + n):
        a = lat.sig[c, i], lat.threat[c, i], lat.pose[c, i]
        if i < start + given:
            d.show(lat.lat[c, i].astype("f4"), *a)
        else:
            z.append(d.draw(*a).cpu())
    return ae.decode(torch.stack(z)).numpy(), ae.decode(torch.from_numpy(lat.lat[c, start + given:start + given + n].astype("f4"))).numpy()


def video(path, rows, fps=15, scale=3):
    """rows: [T, H, W, 3] pictures side by side."""
    x = np.concatenate(rows, 2)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{x.shape[2]}x{x.shape[1]}", "-r", str(fps), "-i", "-",
                          "-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor", "-pix_fmt", "yuv420p", "-crf", "18", path], stdin=subprocess.PIPE)
    p.communicate(x.tobytes())
    if p.returncode:
        raise RuntimeError("ffmpeg failed")


def response(net, lat, dev, batches=8):
    """How much the drawn picture depends on each thing the model is told: the change when that thing is replaced by another
    window's, as a share of the picture's size. Near 0 means the model ignores it."""
    tr, out = Trainer(net.float(), dev), {}
    parts = {"forward, sideways": (1, slice(0, 2)), "turn": (1, slice(2, 3)), "tilt": (1, slice(3, 4)), "fan": (1, slice(4, 6)), "doors": (1, slice(6, 8)), "him": (2, slice(None)), "place": (6, slice(None)), "people": (8, slice(None))}
    for i in range(batches):
        b = [torch.from_numpy(np.asarray(x)).to(dev) for x in lat.batch(4, np.random.default_rng([3, i]), no_memory=0)]
        t = torch.full(b[0].shape[:2], .8, device=dev)
        x0 = lambda b: (lambda v, noisy, _: noisy - .8 * v)(*tr.run(b, t, t * 0, torch.Generator(device=dev).manual_seed(i)))
        with torch.no_grad():
            base = x0(b)
            for k, (j, s) in parts.items():
                if j == 6 and net.maps == M.THREAT or j == 8 and net.maps <= M.THREAT + M.PLACE:
                    continue
                c = list(b); c[j] = b[j].clone(); c[j][:, :, s] = b[j].roll(1, 0)[:, :, s]
                out.setdefault(k, []).append(((x0(c) - base)[:, 8:].std() / base[:, 8:].std()).item())
    return {k: round(float(np.mean(v)), 3) for k, v in out.items()}


def his_head(lat, c, i):
    """Where his head is in frame i of clip c: (row, column) of a 32-pixel square around it, or None if out of view or far away.
    Benches and people in front of him are ignored."""
    e, (x, z, yaw, tilt, eye) = lat.things[c], lat.pose[c, i]
    e = e[(e[:, 0] == 1) & (e[:, 1] == 0) & (e[:, 8] == 1)]
    if not len(e) or np.hypot(e[0, 2] - x, e[0, 3] - z) > 3.5:
        return None
    p = (R.projection() @ R.view_matrix(x, eye, z, yaw, tilt)) @ np.array([e[0, 2], e[0, 6] - .13, e[0, 3], 1])
    if p[3] < .3:
        return None
    y, x = (1 - p[1] / p[3]) * 72, (1 + p[0] / p[3]) * 128
    return (int(y) - 16, int(x) - 16) if 16 <= y <= 128 and 16 <= x <= 240 else None


def dreams(a, net, ae, lat, dev):
    """Several dreams with their scores: dB against the recording, for each second."""
    rng, out, vids = np.random.default_rng(5), [], []
    given = 8
    n = min(int(a.seconds * 15), lat.T - given)
    picks, face = [(i * lat.n // a.dream, int(rng.integers(lat.T - given - n + 1))) for i in range(a.dream)], []
    crowd = []
    if a.near:                                                          # where his head is in view most, one for each clip
        see = np.array([[his_head(lat, c, i) is not None for i in range(lat.T)] for c in range(lat.n)]).cumsum(1)
        see = see[:, given + n - 1:] - see[:, given - 1:lat.T - n]
        picks = [(int(c), int(see[c].argmax())) for c in np.argsort(-see.max(1), kind="stable")[:a.dream]]
    for c, s in picks:
        got, real = dream(net, ae, lat, c, s, n, a.denoise, a.recall, given, not a.refs, a.tau)
        out.append([AE.db(got[j:j + 15], real[j:j + 15]) for j in range(0, n, 15)])
        still = np.repeat(real[:1], len(real), 0)
        vids.append((got, real))
        if lat.things is not None:                                      # only where people are, hidden or not
            i = slice(s + given, s + given + n)
            m = M.crowd_map(torch.from_numpy(lat.pose[c, i]), torch.from_numpy(lat.things[c])[None])[:, 0].numpy() > .5
            m = m.repeat(16, 1).repeat(16, 2)
            crowd.append([AE.db(got[j:j + 15], real[j:j + 15], m[j:j + 15]) for j in range(0, n, 15)])
        for j in range(n if lat.things is not None else 0):
            at = his_head(lat, c, s + given + j)
            if at:
                y, x = at
                face.append((j // 15, got[j, y:y + 32, x:x + 32], real[j, y:y + 32, x:x + 32]))
        print(json.dumps({"clip": str(lat.name[c]), "from": s, "dB, all": round(AE.db(got, real), 2), "dB, each second": [round(x, 1) for x in out[-1]],
                          "a still picture": round(AE.db(still, real), 2)}), flush=True)
    tag = f"{a.split}-{a.denoise}-{a.recall}" + ("-near" if a.near else "") + ("-refs" if a.refs else "") + (f"-tau{a.tau}" if a.tau else "")
    level = np.array([[[v[j:j + 15].mean() for j in range(0, n, 15)] for v in pair] for pair in vids])
    print(json.dumps({"mean brightness off by, each second": np.abs(level[:, 0] - level[:, 1]).mean(0).round(1).tolist(), "of": round(float(level[:, 1].mean()), 1)}))
    if crowd:
        print(json.dumps({"where people are, mean dB, each second": [round(float(x), 2) for x in np.nanmean(crowd, 0)]}))
    if face:
        g, r = (np.stack([f[k] for f in face]) for k in (1, 2))
        spots, crisp = [(i, 0, 0) for i in range(len(g))], lambda x: np.abs(np.diff(np.sqrt(x / 255.0).mean(-1), axis=-1)).mean()
        by = [[AE.db(f[1], f[2]) for f in face if f[0] == k] for k in range(n // 15)]
        print(json.dumps({"his head": len(face), "dB": round(AE.db(g, r), 2), "detail in the right place": round(AE.sharpness(g, r, spots, 32), 3),
                          "contrast against the recording": round(float(crisp(g) / crisp(r)), 3), "dB, each second": [round(float(np.mean(v)), 1) if v else None for v in by]}))
    video(os.path.join(a.out, f"dream-{tag}.mp4"), [np.concatenate([v[k] for v in vids]) for k in (0, 1)])      # left: the model. right: the recording
    print(json.dumps({"dreams": len(out), "seconds": n / 15, "mean dB, each second": [round(float(x), 2) for x in np.mean(out, 0)]}))


def train(a, dev):
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    lat = CL.Latents(os.path.join(a.data, "train.npz"), a.skip, F, a.only, a.first, a.length)
    val = lat if a.only else CL.Latents(os.path.join(a.data, "val.npz"), a.skip)
    net = M.NextFrame(a.d, a.depth, a.heads, lat.lat.shape[2], M.THREAT + (M.PLACE if a.place or a.people else 0) + (M.CROWD if a.people else 0) + (M.LIGHT if a.light else 0)).to(dev)
    if a.light and not a.people:
        raise SystemExit("--light goes with --people")
    if a.people and (lat.things is None or val.things is None):
        raise SystemExit("--people needs `python -m lastlocal.clips` first")
    if a.init:
        sd = torch.load(a.init, map_location=dev, weights_only=True)["ema"]
        w, new = sd["inp.weight"], torch.zeros_like(net.inp.weight)
        new[:, :w.shape[1]] = w                                         # what it is newly told starts out changing nothing
        net.load_state_dict({**sd, "inp.weight": new})
    lat.drift = a.drift
    if a.people:
        lat.seek_him()
        print(f"{len(lat.near)} windows with him close", flush=True)
    ema, step = copy.deepcopy(net).requires_grad_(False).eval(), 0
    ps, es = list(net.parameters()), list(ema.parameters())
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(.9, .99), weight_decay=0.0, fused=dev == "cuda")
    path, log = os.path.join(a.out, "model.pt"), open(os.path.join(a.out, "log.jsonl"), "a")
    if os.path.exists(path):
        ck = torch.load(path, map_location=dev, weights_only=True)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
    black = AE.AE(os.path.join(a.data, "ae.pt"), dev).encode(np.zeros((1, *R.RES, 3), np.uint8))[0].to(dev) if a.fade else None
    tr, ev = Trainer(net, dev, a.compile, a.fade, black), Trainer(ema, dev)
    g = torch.Generator(device=dev).manual_seed(1000 + step)
    feed, coin = CL.Feeder(lat, a.mb, 1 + step), np.random.default_rng(7 + step)
    put = lambda b: tuple(torch.from_numpy(np.asarray(x)).to(dev, non_blocking=True) for x in b)
    vb = [val.batch(2, np.random.default_rng([99, i])) for i in range(a.val_batches)]
    print(f"{M.params(net) / 1e6:.1f}M parameters, {lat.n} clips of {lat.T} frames, from step {step}", flush=True)

    def save():
        torch.save({"size": dict(d=a.d, depth=a.depth, heads=a.heads, c=net.c, maps=net.maps), "net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step}, path + ".tmp")
        REC.finish(path + ".tmp", path)

    t0 = saved = time.time()
    acc, n0 = torch.zeros((), device=dev), step
    while step < a.steps:
        lr = a.lr * min(1, (step + 1) / a.warmup) * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / a.steps)))
        for q in opt.param_groups:
            q["lr"] = lr
        hat = coin.random() < HAT_P * (1 if a.init else min(1, max(0, step / a.steps - .1) / .05))      # a new model: not in the first tenth
        loss = tr.loss(put(feed.get()), g, hat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        acc += loss.detach()
        with torch.no_grad():
            torch._foreach_lerp_(es, ps, 1 - min(a.ema, (1 + step) / (10 + step)))
        if step % a.log_every == 0 or step == a.steps:
            m, dt = acc.item() / (step - n0), time.time() - t0
            if not math.isfinite(m):
                raise SystemExit(f"step {step}: the loss is not a number")
            rec = {"step": step, "loss": round(m, 4), "frames_s": round((step - n0) * a.mb * F / dt, 1)}
            if dev == "cuda":
                rec["gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            if step % a.eval_every == 0 or step == a.steps:
                gv = torch.Generator(device=dev).manual_seed(4)
                with torch.no_grad():
                    rec["val"] = round(float(np.mean([ev.loss(put(b), gv).item() for b in vb])), 4)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if time.time() - saved > a.save_s or step == a.steps:
                save(); saved = time.time()
            acc.zero_(); t0, n0 = time.time(), step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="the folder with ae.pt and the packed latents")
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--mb", type=int, default=12, help="windows a step")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--d", type=int, default=384)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--place", action="store_true", help="tell the model where each picture is seen from")
    p.add_argument("--people", action="store_true", help="also tell it where people and bags are and what they look like")
    p.add_argument("--light", action="store_true", help="also tell it how brightly each lamp shines")
    p.add_argument("--fade", type=float, default=0.0, help="share of windows whose past has become too dark or too bright")
    p.add_argument("--drift", type=float, default=0.0, help="share of windows whose past has lost its way, so that it learns to come back")
    p.add_argument("--init", default="", help="a trained model to go on from")
    p.add_argument("--skip", default="full,facing,uniform", help="kinds of coach the three-minute game does not need")
    p.add_argument("--only", default="", help="learn a single clip")
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--length", type=int, default=0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=16)
    p.add_argument("--save_s", type=float, default=600)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--dream", type=int, default=0, help="do not train; let the model dream this many times")
    p.add_argument("--near", action="store_true", help="dream where he is close and in view, instead of anywhere")
    p.add_argument("--refs", action="store_true", help="recall only the reference views, not its own pictures")
    p.add_argument("--tau", type=float, default=0.0, help="noise mixed into its own past while dreaming")
    p.add_argument("--split", default="val")
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--denoise", type=int, default=8, help="passes a frame")
    p.add_argument("--recall", type=int, default=M.RECALL, help="recalled frames while dreaming, 0 to 8")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not a.dream:
        return train(a, dev)
    net, ck = load(os.path.join(a.out, "model.pt"), dev, torch.bfloat16 if dev == "cuda" else torch.float32)
    print(f"model at step {ck['step']}")
    lat = CL.Latents(os.path.join(a.data, f"{a.split}.npz"), "" if a.only else a.skip, F, a.only, a.first, a.length)
    if not a.only:
        print(json.dumps({"response": response(copy.deepcopy(net), lat, dev)}), flush=True)
    dreams(a, net, AE.AE(os.path.join(a.data, "ae.pt"), dev), lat, dev)


if __name__ == "__main__":
    main()
