"""Checks a recorded dataset and makes what a person needs to judge it.

  python -m lastlocal.review --data data --out review

review/report.txt      what was recorded, against what was planned, and any problem found
review/ride-*.mp4      whole rides with a caption: what the player does, where he is, what changed in the dark
review/sheet-*.png     many coaches at a glance
"""
import argparse
import collections
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from . import record as REC
from . import render as R
from . import world as W

DOING = {"walk": "walking", "away": "looks at someone, away, and back", "look": "looking at a passenger", "window": "looking out of a window",
         "idle": "standing still", "spin": "turning round", "push": "pushing against something", "side": "stepping sideways",
         "stare": "watching him", "back": "backing away from him", "pass": "walking past him"}


def load(d):
    with np.load(os.path.join(d, "clip.npz")) as z:
        c = {k: z[k] for k in z.files}
    with open(os.path.join(d, "scene.json")) as f:
        c["scene"] = json.load(f)
    return c


def clips(root, split):
    p = os.path.join(root, split)
    return sorted(os.path.join(p, d) for d in os.listdir(p) if os.path.exists(os.path.join(p, d, "clip.npz"))) if os.path.isdir(p) else []


def changes(a, b):
    """What a cut changed, in words."""
    out, man = [], lambda s: next((p for p in s["people"] if p["kind"] == "man"), None)
    m, n = man(a), man(b)
    if m and n and (m["x"], m["z"], m["seat"]) != (n["x"], n["z"], n["seat"]):
        out.append(f"he moved to bay {W.bay_of(n['x']) + 1}")
    k = sum(p["kind"] == "passenger" for p in a["people"]) - sum(p["kind"] == "passenger" for p in b["people"])
    if k:
        out.append(f"{k} passenger{'s' * (k > 1)} gone")
    if a["doors"] != b["doors"]:
        out.append("a door changed")
    return ", ".join(out) or "nothing"


def ride_video(dirs, path, scale=3):
    h, w = R.RES
    p, prev = None, None
    for d in dirs:
        c, v = load(d), REC.read_video(os.path.join(d, "frames.mkv"))
        fps = int(c["fps"])
        if p is None:
            p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w * scale}x{h * scale + 44}", "-r", str(fps),
                                  "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
        men = [q for q in c["scene"]["people"] if q["kind"] == "man"]
        changed = changes(prev, c["scene"]) if prev else None
        for i, f in enumerate(v):
            im = Image.new("RGB", (w * scale, h * scale + 44), (0, 0, 0))
            im.paste(Image.fromarray(f).resize((w * scale, h * scale), Image.BICUBIC), (0, 0))
            dr = ImageDraw.Draw(im)
            x, z = c["pose"][i, :2]
            who = f"he is {math.hypot(men[0]['x'] - x, men[0]['z'] - z):.1f} m away, {'in' if c['threat'][i, 0].sum() > 0 else 'out of'} view" if men else "he is not in this coach"
            dr.text((10, h * scale + 5), f"{os.path.basename(d)}   {DOING.get(str(c['doing'][c['tick'][i]]), '')}   |   {who}", fill=(230, 230, 230))
            dr.text((10, h * scale + 23), f"coach: {c['scene']['mix']}" + (f"   |   changed in the dark: {changed}" if changed else ""), fill=(150, 170, 200))
            p.stdin.write(im.tobytes())
        for _ in range(int(fps * .8)):                                    # the cut, as the game's code would show it
            p.stdin.write(bytes(w * scale * (h * scale + 44) * 3))
        prev = c["scene"]
    p.stdin.close()
    if p.wait():
        raise RuntimeError(path)


def sheet(dirs, path, cols=6):
    pics = []
    for d in dirs:
        v = REC.read_video(os.path.join(d, "frames.mkv"))
        pics.append(v[len(v) // 2])
    pics = pics[:len(pics) // cols * cols]
    Image.fromarray(np.concatenate([np.concatenate(pics[i:i + cols], 1) for i in range(0, len(pics), cols)], 0)).save(path)


def report(root):
    say, bad = [], []
    for split in REC.SPLITS:
        ds = clips(root, split)
        if not ds:
            continue
        n = man = stand = close = seen = shown = moving = white = 0
        mix, doing, bright, moves = collections.Counter(), collections.Counter(), [], []
        for d in ds:
            c = load(d)
            T, sc = len(c["pose"]), c["scene"]
            for k in ("move", "threat", "fan", "pixels"):
                if len(c[k]) != T or not np.isfinite(c[k]).all():
                    bad.append(f"{d}: {k}")
            n += T
            mix[sc["mix"]] += d.endswith("-0")
            doing.update(c["doing"][c["tick"]].tolist())
            moving += int((np.abs(c["move"][:, :2]).sum(1) > 1e-3).sum()); moves.append(np.abs(c["move"]).max(0))
            white += any(p["kind"] == "lookalike" for p in sc["people"])
            m = [p for p in sc["people"] if p["kind"] == "man"]
            if m:
                dist = np.hypot(c["pose"][:, 0] - m[0]["x"], c["pose"][:, 1] - m[0]["z"])
                px = c["pixels"][:, R.K["man"]] > 60
                man += T; stand += T * (m[0]["seat"] < 0); close += int((dist < 3).sum()); shown += int(px.sum()); seen += int((px & ((dist < 2) | (m[0]["seat"] < 0))).sum())
        rides = sum(mix.values())
        fps = int(c["fps"])
        say += [f"{split}: {len(ds)} clips from {rides} rides, {n:,} pictures at {fps} a second = {n / fps / 3600:.2f} hours",
                "  kind of coach, by ride: " + ", ".join(f"{k} {v / rides:.0%} (planned {W.MIX[k]:.0%})" for k, v in mix.most_common()),
                f"  he is in the coach in {man / n:.0%} of pictures (planned 80%), standing in {stand / max(man, 1):.0%} of those (planned 40%), within 3 m in {close / max(man, 1):.0%} (planned 30%)",
                f"  he is really visible in {shown / n:.0%} of all pictures; standing or within 2 m and visible in {seen / n:.0%} (planned 10%)",
                f"  clips with a lookalike: {white / len(ds):.0%} (planned 25%)   pictures with the player moving: {moving / n:.0%}",
                "  what the player does: " + ", ".join(f"{k} {v / n:.0%}" for k, v in doing.most_common()),
                "  largest movement between two pictures: forward %.3f m, sideways %.3f m, turn %.2f rad, tilt %.2f rad" % tuple(np.max(moves, 0)), ""]
    # a random share of the videos is read back in full
    ds = [d for s in REC.SPLITS for d in clips(root, s)]
    pick = [ds[i] for i in np.random.default_rng(0).permutation(len(ds))[:60]]
    def look(d):
        v, o = REC.read_video(os.path.join(d, "frames.mkv")), REC.read_video(os.path.join(d, "views.mkv"))
        c = load(d)
        return d, len(v) == len(c["pose"]) and len(o) == len(c["view_pose"]), v[::15].mean(), float((v.reshape(len(v), -1)[::5].mean(1) < 8).mean())
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(look, pick))
    bad += [f"{d}: video length" for d, ok, *_ in got if not ok] + [f"{d}: black pictures" for d, _, _, b in got if b > 0]
    lum = [g[2] for g in got]
    say += [f"{len(pick)} clips read back in full: average brightness {np.mean(lum):.0f} of 255 (from {min(lum):.0f} to {max(lum):.0f})",
            f"problems: {len(bad)}"] + bad[:20]
    return "\n".join(say)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="review")
    p.add_argument("--rides", type=int, default=6)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    txt = report(a.data)
    print(txt)
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    ds = clips(a.data, "train")
    rides = collections.OrderedDict()
    for d in ds:
        rides.setdefault(os.path.basename(d)[:-2], []).append(d)
    kinds = {}
    for r, dd in rides.items():                                           # one ride of each kind of coach, with him in it
        s = json.load(open(os.path.join(dd[0], "scene.json")))
        if any(q["kind"] == "man" for q in s["people"]) and s["seated_view"] < 0:
            kinds.setdefault(s["mix"], r)
    todo = [(rides[r], os.path.join(a.out, f"ride-{r}-{k}.mp4")) for k, r in list(kinds.items())[:a.rides]]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda t: ride_video(*t), todo))
    for i in range(2):
        sheet([ds[j] for j in np.random.default_rng(i).permutation(len(ds))[:36]], os.path.join(a.out, f"sheet-{i}.png"))


if __name__ == "__main__":
    main()
