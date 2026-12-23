"""The forgetting test: look at somebody, look away for 1, 3 and 5 seconds, look back, and log what changed.

  python tools/forget.py --model runs/wm3 --ae runs/ae_c --out runs/forget

The player stands still and the lights stay on, so nothing in the coach really changes. Each look is made with and without
recalled views. OUT/log.jsonl has every look, OUT/looks-1s.png and so on show each: before, on looking back, half a second later, the truth.
"on looking back" is the first picture after the turn, before the network has had time to settle.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lastlocal import autoencoder as AE     # noqa: E402
from lastlocal import model as M            # noqa: E402
from lastlocal import play as P             # noqa: E402
from lastlocal import render as R           # noqa: E402
from lastlocal import world as W            # noqa: E402

PEOPLE = [R.K["man"], R.K["passenger"], R.K["lookalike"]]


def setting(seed):
    """A coach with the player near somebody. -> coach, that person, the way to them"""
    for s in range(seed * 1000, seed * 1000 + 1000):
        c = P.Coach(s)
        c.lit = 1e9                                                     # the lights stay on
        b = c.body
        near = [p for p in c.scene.people if 1.5 < math.hypot(p.x - b.x, p.z - b.z) < 3.5]
        man = [p for p in near if p.kind == "man"]
        if near and (man or seed % 2):                                  # him in every second one
            p = (man if not seed % 2 else near)[0]
            return c, p, math.atan2(p.z - b.z, p.x - b.x)
    raise SystemExit("nobody to look at")


def look(net, sim, seed, away, n_recall):
    """-> scores and pictures of one look away"""
    c, who, yaw = setting(seed)
    c.body.yaw, c.body.pitch = yaw, -.05
    net.dream.n_recall = n_recall
    turn = (-1) ** seed * 2.4                                           # far enough that nothing of the first view stays in sight
    swing, still = 8, lambda s: [0.0] * int(s * P.FPS)                  # pictures for a turn
    moves = still(2) + [turn / swing] * swing + still(away - swing / P.FPS) + [-turn / swing] * swing + still(1)
    at = {"before": 2 * P.FPS - 1, "back": len(moves) - P.FPS - 1, "later": len(moves) - P.FPS // 2 - 1}
    got, real, kinds = {}, {}, None
    for i, t in enumerate(moves):
        moved = c.step(0, 0, t, 0.0)
        pic = net.frame(c, moved)
        for k, j in at.items():
            if i == j:
                got[k] = np.array(pic)
                if c.cuts not in sim.drawn:
                    sim.rend.scene(c.scene, c.cuts); sim.drawn = {c.cuts}
                b = c.body
                real[k], kinds = sim.rend.draw(b.x, b.z, b.yaw, b.pitch, c.fan, c.t, R.EYE)
    sim.drawn = set()                                                   # the next look is another coach
    mask = np.isin(kinds, PEOPLE)
    col = lambda x: np.sqrt(x[mask] / 255.0).mean(0)
    out = {"seed": seed, "looks at": "him" if who.kind == "man" else "a passenger", "away": away, "recalled views": n_recall,
           "people's share of the picture": round(float(mask.mean()), 3)}
    if mask.sum() < 60:
        return None, None
    for k in ("back", "later"):
        out[k] = {"same as before, dB": round(AE.db(got[k], got["before"]), 1), "people same as before, dB": round(AE.db(got[k], got["before"], mask), 1),
                  "right, dB": round(AE.db(got[k], real[k]), 1), "people right, dB": round(AE.db(got[k], real[k], mask), 1),
                  "people's colour moved by": round(float(np.abs(col(got[k]) - col(got["before"])).max()), 3)}
    out["before, right, dB"] = round(AE.db(got["before"], real["before"]), 1)
    out["before, people right, dB"] = round(AE.db(got["before"], real["before"], mask), 1)
    out["what really changed (fans, rain), dB"] = round(AE.db(real["back"], real["before"]), 1)
    return out, np.concatenate((got["before"], got["back"], got["later"], real["later"]), 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ae", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--looks", type=int, default=10, help="coaches")
    p.add_argument("--away", default="1,3,5")
    p.add_argument("--recall", default=f"{M.RECALL},0")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net, sim = P.Network(a.model, a.ae), P.Simulator()
    sim.drawn, rows, pics = set(), [], []
    with open(os.path.join(a.out, "log.jsonl"), "w") as f:
        for n in map(int, a.recall.split(",")):
            for away in map(float, a.away.split(",")):
                for seed in range(1, a.looks + 1):
                    row, pic = look(net, sim, seed, away, n)
                    if row:
                        rows.append(row); f.write(json.dumps(row) + "\n"); f.flush()
                        pics += [(away, pic)] if n else []
    for away in sorted({w for w, _ in pics}):
        Image.fromarray(np.concatenate([x for w, x in pics if w == away])).save(os.path.join(a.out, f"looks-{away:.0f}s.png"))
    print("recalled  away  looks | on looking back: as before, people as before, people right | half a second later: the same | people right before")
    for n in sorted({r["recalled views"] for r in rows}, reverse=True):
        for away in sorted({r["away"] for r in rows}):
            g = [r for r in rows if (r["recalled views"], r["away"]) == (n, away)]
            m = lambda k, w: np.mean([r[w][k] for r in g])
            keys = ("same as before, dB", "people same as before, dB", "people right, dB")
            if g:
                print(f"{n:8} {away:5.0f}s {len(g):6} | " + " ".join(f"{m(k, 'back'):5.1f}" for k in keys) + " | " + " ".join(f"{m(k, 'later'):5.1f}" for k in keys) +
                      f" | {np.mean([r['before, people right, dB'] for r in g]):5.1f}")


if __name__ == "__main__":
    main()
