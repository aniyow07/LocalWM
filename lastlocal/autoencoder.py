"""The autoencoder: pictures to latents and back.

  python -m lastlocal.autoencoder train  --data data_v2 --out runs/ae [--steps 30000]
  python -m lastlocal.autoencoder test   --data data_v2 --out runs/ae        # the scores on coaches it never saw
  python -m lastlocal.autoencoder encode --data data_v2 --out runs/ae        # packs every clip into runs/ae/<split>.npz

  python -m lastlocal.autoencoder train  --data data_v2 --out runs/ae2 --init runs/ae/ae.pt --heads .5 --steps 10000   # sharper faces

Started again, `train` continues. Scores are in dB, on brightened pictures (the square roots the networks work with), over
the whole picture and over the pixels of each kind of thing.
"""
import argparse
import copy
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

from . import clips as CL
from . import model as M
from . import record as REC
from . import render as R

WEIGHT = {"passenger": 3, "man": 4, "lookalike": 4, "pole": 2, "door": 1.5, "bag": 2, "fan": 2}
PULL = 1e-3                         # keeps the latents from outgrowing the noise added to them
TARGET = {"all": 30, "passenger": 26, "man": 26, "pole": 26, "door": 26}


class AE:
    """A trained autoencoder. Its latents have mean 0 and size 1 in each channel."""

    def __init__(self, path, dev):
        ck = torch.load(path, map_location=dev, weights_only=True)
        self.dev, self.dt = dev, torch.bfloat16 if dev == "cuda" else torch.float32
        kw = dict(c=len(ck["mean"]), short=ck.get("short", False))
        self.enc, self.dec = M.Encoder(**kw).to(dev).eval(), M.Decoder(**kw).to(dev).eval()
        self.enc.load_state_dict(ck["ema_enc"]); self.dec.load_state_dict(ck["ema_dec"])
        self.mean, self.std = (torch.tensor(ck[k], device=dev).view(-1, 1, 1) for k in ("mean", "std"))
        self.step = ck["step"]

    @torch.inference_mode()
    def encode(self, pics, n=64):
        """uint8 [T, 144, 256, 3] -> float32 [T, 16, 9, 16] on the CPU"""
        out = []
        for i in range(0, len(pics), n):
            with torch.autocast(self.dev, self.dt, enabled=self.dev == "cuda"):
                z = self.enc(M.to_net(torch.tensor(pics[i:i + n], device=self.dev)))
            out.append(((z.float() - self.mean) / self.std).cpu())
        return torch.cat(out)

    @torch.inference_mode()
    def decode(self, z, n=64):
        """-> uint8 [T, 144, 256, 3] on the CPU"""
        out = []
        for i in range(0, len(z), n):
            with torch.autocast(self.dev, self.dt, enabled=self.dev == "cuda"):
                x = self.dec(z[i:i + n].to(self.dev).float() * self.std + self.mean)
            out.append(M.to_pic(x).cpu())
        return torch.cat(out)


def db(a, b, mask=None):
    """dB between uint8 pictures, brightened. mask: which pixels count."""
    d = (np.sqrt(np.asarray(a, "f4") / 255) - np.sqrt(np.asarray(b, "f4") / 255)) ** 2
    d = d if mask is None else d[mask]
    return -10 * math.log10(max(float(d.mean()), 1e-9)) if d.size else float("nan")


def heads(kinds, rng, size=48):
    """For each picture with people: a square around somebody's head, him in half of the pictures that show him.
    -> [(picture, top, left)]. A head is taken to be the top of a person's outline."""
    out = []
    for i, k in enumerate(kinds):
        him, all_ = k == R.K["man"], (k == R.K["man"]) | (k == R.K["passenger"]) | (k == R.K["lookalike"])
        m = him if him.sum() > 60 and rng.random() < .5 else all_
        if m.sum() < 60:
            continue
        cols = np.flatnonzero(m.any(0))
        x = int(rng.choice(cols))
        near = np.arange(max(0, x - 8), min(m.shape[1], x + 9))         # the highest point close by, not a shoulder
        tops = np.where(m[:, near].any(0), m[:, near].argmax(0), 999)
        x, y = int(near[tops.argmin()]), int(tops.min()) + 8
        out.append((i, min(max(y - size // 2, 0), k.shape[0] - size), min(max(x - size // 2, 0), k.shape[1] - size)))
    return out


def sharpness(got, real, spots, size=48):
    """How much of the fine detail around heads survives: 1 is all of it."""
    def fine(x):
        x = np.sqrt(np.asarray(x, "f4") / 255).mean(-1)
        return x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    ab = [(fine(got[i, y:y + size, x:x + size]), fine(real[i, y:y + size, x:x + size])) for i, y, x in spots]
    return float(sum((a * b).sum() for a, b in ab) / max(1e-9, sum((b * b).sum() for _, b in ab)))


def use_of_new(ae, pics, old=16):
    """What the picture score loses, in dB, when the channels after the first `old` are blanked."""
    z = ae.encode(pics)
    full, z = db(ae.decode(z).numpy(), pics), z.clone()
    z[:, old:] = 0
    return full - db(ae.decode(z).numpy(), pics)


def scores(ae, pics, kinds):
    got = ae.decode(ae.encode(pics)).numpy()
    out = {"all": db(got, pics)}
    for i, k in enumerate(R.KINDS):
        if (kinds == i).any():
            out[k] = db(got, pics, kinds == i)
    out["head detail"] = sharpness(got, pics, heads(kinds, np.random.default_rng(0)))
    return {k: round(v, 2) for k, v in out.items()}, got


def held_out(root, split, n):
    """n pictures with their kinds, spread over a split's clips."""
    dirs = CL.folders(root, split)
    dirs = [dirs[i] for i in np.linspace(0, len(dirs) - 1, min(len(dirs), 30)).astype(int)]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(CL.stills, dirs))
    pics, kinds = (np.concatenate([g[i][g[1][:, 0, 0] < 255] for g in got]) for i in (0, 1))
    i = np.linspace(0, len(pics) - 1, min(n, len(pics))).astype(int)
    return pics[i], kinds[i]


def edges(x):
    """Fine detail: each pixel against its four neighbours, for each colour by itself."""
    return 4 * x - sum(F.pad(x, p, mode="replicate")[:, :, a, b] for p, a, b in (
        ((1, 0, 0, 0), slice(None), slice(None, -1)), ((0, 1, 0, 0), slice(None), slice(1, None)),
        ((0, 0, 1, 0), slice(None, -1), slice(None)), ((0, 0, 0, 1), slice(1, None), slice(None))))


def wider(sd, net):
    """The weights of an autoencoder with fewer channels made to fit. The new channels carry something from
    the start, but the pictures do not change until the decoder learns to use them."""
    out = {}
    for k, v in net.state_dict().items():
        w = sd[k]
        if w.shape != v.shape:
            new = torch.zeros_like(v)
            if k.startswith("out"):
                new = torch.randn_like(v) * (w.std() if w.numel() > 99 else 0)   # as strong as the old ones: near zero, the noise would drown them
            new[tuple(slice(n) for n in w.shape)] = w
            w = new
        out[k] = w
    return out


def train(a, dev):
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    enc, dec = M.Encoder(c=a.channels, short=a.short).to(dev), M.Decoder(c=a.channels, short=a.short).to(dev)
    ps = [*([] if a.decoder_only else enc.parameters()), *dec.parameters()]
    opt = torch.optim.AdamW(ps, lr=a.lr, betas=(.9, .99), weight_decay=0.0, fused=dev == "cuda")
    ee, ed, step = copy.deepcopy(enc), copy.deepcopy(dec), 0
    path = os.path.join(a.out, "ae.pt")
    if os.path.exists(path):
        ck = torch.load(path, map_location=dev, weights_only=True)
        for m, k in ((enc, "enc"), (dec, "dec"), (ee, "ema_enc"), (ed, "ema_dec"), (opt, "opt")):
            m.load_state_dict(ck[k])
        step = ck["step"]
    elif a.init:
        ck = torch.load(a.init, map_location=dev, weights_only=True)
        for m, k in ((enc, "ema_enc"), (dec, "ema_dec"), (ee, "ema_enc"), (ed, "ema_dec")):
            m.load_state_dict(wider(ck[k], m))
    size = {k: ck[k] for k in ("mean", "std")} if a.decoder_only else {}        # codes keep their scale
    perc, rng = None, np.random.default_rng(step)
    if a.lpips:
        import lpips
        perc = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    dirs = [d for d in CL.folders(a.data, "train") if not a.only or os.path.basename(d) == a.only]
    src = CL.Pictures(dirs, a.batch, a.threads, a.pool, seed=step)
    vp, vk = CL.stills(dirs[0]) if a.only else held_out(a.data, "val", 120)
    if a.only:
        vp, vk = vp[vk[:, 0, 0] < 255], vk[vk[:, 0, 0] < 255]
    wt = torch.ones(256, device=dev)
    for k, v in WEIGHT.items():
        wt[R.K[k]] = v
    amp = lambda: torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda")
    print(f"{M.params(enc) / 1e6:.1f}M + {M.params(dec) / 1e6:.1f}M parameters, {len(dirs)} clips, from step {step}", flush=True)

    def save():
        with torch.no_grad(), amp():
            z = torch.cat([ee(M.to_net(torch.as_tensor(src.get()[0], device=dev))).float() for _ in range(1 + 512 // a.batch)])
        torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(), "ema_enc": ee.state_dict(), "ema_dec": ed.state_dict(),
                    "opt": opt.state_dict(), "step": step, "short": a.short,
                    **(size if a.decoder_only else {"mean": z.mean((0, 2, 3)).tolist(), "std": z.std((0, 2, 3)).tolist()})}, path + ".tmp")
        os.replace(path + ".tmp", path)

    t0, acc, n0 = time.time(), torch.zeros(4, device=dev), step
    while step < a.steps:
        lr = a.lr * min(1, (step + 1) / 500) * (.05 + .95 * .5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        pics, kinds = src.get()
        x = M.to_net(torch.as_tensor(pics, device=dev))
        w = wt[torch.as_tensor(kinds, device=dev).long()][:, None]
        with amp():
            with torch.set_grad_enabled(not a.decoder_only):
                z = enc(x)
            y = dec(z + a.noise * torch.randn_like(z))
        y, z = y.float(), z.float()
        l1 = ((y - x).abs() * w).mean() / w.mean()
        lp = perc(y, x).mean() if perc else y.new_zeros(())
        lh = y.new_zeros(())
        spots = heads(kinds, rng) if a.heads else []
        if spots:                                                       # heads again, enlarged, so that a face is not a few stray pixels
            cut = lambda t: F.interpolate(torch.stack([t[i, :, u:u + 48, v:v + 48] for i, u, v in spots]), scale_factor=4, mode="bilinear")
            cy, cx = cut(y), cut(x)
            lh = (cy - cx).abs().mean() + (perc(cy, cx).mean() if perc else 0)
        le = ((edges(y) - edges(x)).abs() * w).mean() / w.mean() if a.edges else 0
        loss = a.edges * le + a.heads * lh + l1 + 4 * ((y - x) ** 2 * w).mean() / w.mean() + a.lpips * lp + PULL * (z ** 2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        with torch.no_grad():
            k = 1 - min(.999, (1 + step) / (10 + step))
            torch._foreach_lerp_([*([] if a.decoder_only else ee.parameters()), *ed.parameters()], ps, k)
            acc += torch.stack((l1, lp, z.std(), lh))
        if step % a.every == 0 or step == a.steps:
            m = (acc / (step - n0)).tolist()
            dt = time.time() - t0
            if not all(map(math.isfinite, m)):
                raise SystemExit(f"step {step}: the loss is not a number")
            save()
            s, _ = scores(AE(path, dev), vp, vk)
            if a.channels > 16:
                s["new channels"] = round(use_of_new(AE(path, dev), vp), 2)
            rec = {"step": step, "l1": round(m[0], 4), "lpips": round(m[1], 4), "size": round(m[2], 2), "heads": round(m[3], 4), "steps_s": round((step - n0) / dt, 2), "db": s}
            print(json.dumps(rec), flush=True)
            with open(os.path.join(a.out, "log.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            t0, n0 = time.time(), step
            acc.zero_()


def encode(a, dev):
    ae = AE(os.path.join(a.out, "ae.pt"), dev)
    for split in a.splits.split(","):
        rows = {k: [] for k in ("name", "mix", "lat", "sig", "threat", "pose", "view_lat", "view_pose")}

        def read(d):
            with np.load(os.path.join(d, "clip.npz")) as z:
                c = {k: z[k] for k in ("move", "fan", "doors", "threat", "pose", "view_pose")}
            with open(os.path.join(d, "scene.json")) as f:
                mix = json.load(f)["mix"]
            return d, mix, c, REC.read_video(os.path.join(d, "frames.mkv")), REC.read_video(os.path.join(d, "views.mkv"))

        dirs, t0 = [d for d in CL.folders(a.data, split) if not a.only or os.path.basename(d) == a.only], time.time()
        with ThreadPoolExecutor(4) as ex:
            for i in range(0, len(dirs), 8):                            # a few at a time: raw clips are large
                for d, mix, c, pics, views in ex.map(read, dirs[i:i + 8]):
                    sig = np.concatenate((c["move"], c["fan"], np.broadcast_to(c["doors"], (len(pics), 2))), 1)
                    for k, v in (("name", os.path.basename(d)), ("mix", mix), ("lat", ae.encode(pics).numpy().astype("f2")), ("sig", sig.astype("f4")),
                                 ("threat", c["threat"].astype("f2")), ("pose", c["pose"]), ("view_lat", ae.encode(views).numpy().astype("f2")),
                                 ("view_pose", c["view_pose"])):
                        rows[k].append(v)
        if not dirs:
            continue
        out = os.path.join(a.out, f"{split}.npz")
        np.savez(out + ".tmp.npz", ae_step=ae.step, **{k: np.stack(v) for k, v in rows.items()})
        os.replace(out + ".tmp.npz", out)
        lat = np.stack(rows["lat"])
        print(f"{split}: {len(dirs)} clips, latents {lat.shape}, size {lat.astype('f4').std():.2f}, {time.time() - t0:.0f} s, "
              f"{os.path.getsize(out) / 1e9:.2f} GB", flush=True)


def test(a, dev):
    from PIL import Image
    pics, kinds = held_out(a.data, a.split, 300)
    ae = AE(os.path.join(a.out, "ae.pt"), dev)
    s, got = scores(ae, pics, kinds)
    bad = {k: s[k] for k, v in TARGET.items() if k in s and s[k] < v}
    print(json.dumps({"split": a.split, "step": ae.step, "db": s, "below target": bad}))
    face = [(i, y, x) for i, y, x in heads(kinds, np.random.default_rng(1))]
    face = [face[j] for j in np.linspace(0, len(face) - 1, 24).astype(int)]
    big = [np.concatenate((pics[i, y:y + 48, x:x + 48], got[i, y:y + 48, x:x + 48]), 1).repeat(4, 0).repeat(4, 1) for i, y, x in face]
    Image.fromarray(np.concatenate([np.concatenate(big[k::4], 0) for k in range(4)], 1)).save(os.path.join(a.out, "heads.png"))
    i = np.linspace(0, len(pics) - 1, 12).astype(int)
    rows = [np.concatenate((pics[j], got[j]), 1) for j in i]
    im = np.concatenate([np.concatenate(rows[k::2], 0) for k in (0, 1)], 1)
    Image.fromarray(im).save(os.path.join(a.out, "test.png"))          # real, redrawn | real, redrawn


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["train", "test", "encode"])
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--lpips", type=float, default=0.1, help="weight of the perceptual loss; 0 leaves it out")
    p.add_argument("--heads", type=float, default=0.0, help="extra weight on people's heads")
    p.add_argument("--channels", type=int, default=M.C, help="numbers for each of the 9 x 16 cells of a code")
    p.add_argument("--short", action="store_true", help="shortcuts past every change of size: keeps more detail and colour")
    p.add_argument("--edges", type=float, default=0.0, help="weight of fine detail")
    p.add_argument("--noise", type=float, default=0.1, help="noise added to codes in training; less of it lets a code hold more detail")
    p.add_argument("--decoder_only", action="store_true", help="leave the encoder as it is, so that packed clips and trained models stay valid")
    p.add_argument("--init", default="", help="weights to start from")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--pool", type=int, default=4000, help="pictures kept in memory to draw from (0.15 MB each)")
    p.add_argument("--split", default="test")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--only", default="", help="a single clip, by its folder's name")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
    {"train": train, "test": test, "encode": encode}[a.what](a, dev)


if __name__ == "__main__":
    main()
