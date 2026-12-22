"""Short trials on head crops: which autoencoder keeps fine detail?   python tools/ae_trials.py data_v2 [seconds for each] [only these, "a,b"]

Trains each variant from scratch on 48 x 48 cuts around people's heads and prints dB and kept detail (1 is all) on coaches it did not see.
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lastlocal import autoencoder as A  # noqa: E402
from lastlocal import clips as C  # noqa: E402
from lastlocal import model as M  # noqa: E402


def cuts(data, split, clips, rng):
    out, dirs = [], C.folders(data, split)
    for d in dirs[::max(1, len(dirs) // clips)][:clips]:
        p, k = C.stills(d)
        out += [p[i, y:y + 48, x:x + 48] for _ in range(3) for i, y, x in A.heads(k * (k < 255), rng)]
    return np.array(out)


class NormRes(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.m = torch.nn.GroupNorm(8, c), torch.nn.GroupNorm(8, c)
        self.a, self.b = torch.nn.Conv2d(c, c, 3, padding=1), torch.nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.silu(self.m(self.a(F.silu(self.n(x))))))


TRIALS = {  # channels, noise, pull, weight of the edge loss, blocks, shortcuts
    "as now":                 (16, .10, 1e-3, 0, M.Res, False),
    "32 channels":            (32, .05, 1e-3, 0, M.Res, False),
    "16, edges":              (16, .05, 1e-3, 2, M.Res, False),
    "32, edges":              (32, .05, 1e-3, 2, M.Res, False),
    "32, shortcuts":          (32, .05, 1e-3, 0, M.Res, True),
    "32, shortcuts, edges":   (32, .05, 1e-3, 2, M.Res, True),
    "32, norm, edges":        (32, .05, 1e-3, 2, NormRes, False),
    "32, all, less noise":    (32, .02, 1e-4, 2, NormRes, True),
}


def main():
    data, secs, only = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 100, sys.argv[3].split(";") if len(sys.argv) > 3 else TRIALS
    dev, rng = "cuda" if torch.cuda.is_available() else "cpu", np.random.default_rng(0)
    X, V = (M.to_net(torch.tensor(cuts(data, s, n, rng), device=dev)) for s, n in (("train", 120 if dev == "cuda" else 4), ("val", 20 if dev == "cuda" else 2)))
    V = V[torch.randperm(len(V), generator=torch.Generator().manual_seed(0)).to(dev)][:512]
    print(f"{len(X)} cuts to learn from, {len(V)} to check", flush=True)
    k = torch.tensor([[0, -1., 0], [-1, 4, -1], [0, -1, 0]], device=dev)[None, None]
    hp = lambda x: F.conv2d(x.mean(1, keepdim=True), k)
    rows, plain = [], M.Res
    for name in only:
        c, noise, pull, edge, res, short = TRIALS[name]
        torch.manual_seed(0)
        M.Res = res
        e, d = M.Encoder(c=c, short=short).to(dev), M.Decoder(c=c, short=short).to(dev)
        M.Res = plain
        ps = [*e.parameters(), *d.parameters()]
        o = torch.optim.AdamW(ps, 4e-4, betas=(.9, .99), weight_decay=0)
        t0, i = time.time(), 0
        while (t := (time.time() - t0) / secs) < 1:
            for g in o.param_groups:
                g["lr"] = 4e-4 * min(1, (i + 1) / 200) * (.05 + .95 * .5 * (1 + math.cos(math.pi * t)))
            x = X[torch.randint(len(X), (64 if dev == "cuda" else 8,), device=dev)]
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
                z = e(x); y = d(z + noise * torch.randn_like(z))
            y, z = y.float(), z.float()
            loss = (y - x).abs().mean() + 4 * ((y - x) ** 2).mean() + pull * (z ** 2).mean() + edge * (hp(y) - hp(x)).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ps, 1.0)
            o.step(); o.zero_grad(set_to_none=True); i += 1
            if i % 200 == 0 and dev == "cuda":
                torch.cuda.synchronize()
        with torch.no_grad():
            z = e(V)
            y = d(z + noise * torch.randn_like(z)).float().clamp(-1, 1)
            a, b = hp(y), hp(V)
        print(f"{name:22s} {i:6d} steps   {-10 * math.log10(((y - V) ** 2).mean().item() / 4):5.1f} dB   detail {((a * b).sum() / (b * b).sum()).item():.2f}   "
              f"strength of detail {(b.norm() and a.norm() / b.norm()).item():.2f}   size {z.std().item():.2f}", flush=True)
        rows.append(y[:12])
    from PIL import Image
    im = torch.cat([torch.cat(list(r), 2) for r in [V[:12], *rows]], 1)
    Image.fromarray(M.to_pic(im).cpu().numpy()).resize((im.shape[2] * 3, im.shape[1] * 3), 0).save("trials.png")      # first row: real


if __name__ == "__main__":
    main()
