"""Feeds recorded clips through the play window's own code, one difference at a time, to find out where it goes wrong.

  python tools/replay.py --model runs/wm --ae runs/ae_c --data data_v2 --split val

  drives    as train.py --dream does it: 8 recorded pictures first, recorded inputs, no recorded CUDA graph
  graph     the same with the CUDA graph the window uses
  one       and with only 1 picture first and at most 1 new recalled view a picture, as in the window
  window    everything as in the window: its Network, pictures from the simulator, inputs worked out again from the game state
Prints dB against the recording for each second, and how far the window's inputs are from the recorded ones.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch                                # noqa: E402

from lastlocal import autoencoder as AE     # noqa: E402
from lastlocal import clips as CL           # noqa: E402
from lastlocal import play as P             # noqa: E402
from lastlocal import record as REC         # noqa: E402
from lastlocal import world as W            # noqa: E402
from lastlocal.dream import Dream           # noqa: E402
from lastlocal.train import video           # noqa: E402


class Replay(P.Coach):
    """The window's game state, set from a recording instead of from keys."""

    def __init__(self, scene, state, seed):
        self.scene, self.state, self.cuts, self.changed = scene, state, seed, False
        self.body, self.eye = P.D.Body(0.0), P.R.EYE

    def at(self, i):
        self.body.x, self.body.z, self.body.yaw, self.body.pitch, self.fan, self.t = map(float, self.state[i])


def main():
    p = argparse.ArgumentParser()
    for k in ("model", "ae", "data"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--clips", type=int, default=6)
    p.add_argument("--seconds", type=int, default=6)
    p.add_argument("--out", default="")
    a = p.parse_args()
    net = P.Network(a.model, a.ae)
    eager, n = Dream(net.dream.net), a.seconds * P.FPS
    ds = []
    for d in REC.folders(a.data, a.split):
        with open(os.path.join(d, "scene.json")) as f:
            s = json.load(f)
        if s["mix"] not in ("full", "facing", "uniform") and s["seated_view"] < 0:
            ds.append((d, s))
    ds = [ds[int(i)] for i in np.linspace(0, len(ds) - 1, min(a.clips, len(ds)))]
    score, wrong, vids = {k: [] for k in ("drives", "graph", "one", "window", "a still picture")}, {}, []
    for q, (d, s) in enumerate(ds):
        scene = W.Scene(**{**s, "people": [W.Person(**x) for x in s["people"]], "bags": [W.Bag(**x) for x in s["bags"]]})
        with np.load(os.path.join(d, "clip.npz")) as z:
            c = {k: z[k] for k in ("state", "tick", "move", "fan", "threat", "pose", "view_pose", "seed")}
        pics, views = REC.read_video(os.path.join(d, "frames.mkv")), REC.read_video(os.path.join(d, "views.mkv"))[:CL.REFS]
        sig = np.concatenate((c["move"], c["fan"], np.broadcast_to(np.array(s["doors"], "f4"), (len(pics), 2))), 1).astype("f4")
        at = int(np.random.default_rng([4, q]).integers(8, len(pics) - n))       # the first picture that is drawn
        lat, vlat, things = net.ae.encode(pics[at - 8:at]), net.ae.encode(views), CL.things(scene)
        real, got = pics[at:at + n], {}
        for name, dr, given, fresh in (("drives", eager, 8, 8), ("graph", net.dream, 8, 8), ("one", net.dream, 1, 1)):
            dr.reset(vlat, c["view_pose"][:CL.REFS], seed=q, things=things)
            for i in range(at - given, at):
                dr.show(lat[i - at + 8], sig[i], c["threat"][i].astype("f4"), c["pose"][i])
            z = [dr.draw(sig[i], c["threat"][i].astype("f4"), c["pose"][i], fresh=fresh).cpu() for i in range(at, at + n)]
            got[name] = net.ae.decode(torch.stack(z)).numpy()
        co, out = Replay(scene, c["state"][c["tick"]], int(c["seed"])), []
        for i in range(at - 1, at + n):
            co.at(i); co.changed = i == at - 1
            told, threat = co.told(c["move"][i])
            for k, u, v in (("signals", told, sig[i]), ("threat", threat, c["threat"][i]), ("pose", co.pose(), c["pose"][i])):
                wrong[k] = max(wrong.get(k, 0.0), float(np.abs(u - v).max()))
            out.append(net.frame(co, c["move"][i]).copy())
        wrong["first picture, dB"] = min(wrong.get("first picture, dB", 99.0), AE.db(out[0], pics[at - 1]))
        got["window"], got["a still picture"] = np.stack(out[1:]), np.repeat(pics[at - 1:at], n, 0)
        for k in score:
            score[k].append([AE.db(got[k][j:j + P.FPS], real[j:j + P.FPS]) for j in range(0, n, P.FPS)])
        vids.append([got["drives"], got["window"], real])
    print("largest differences between the window's inputs and the recording:", json.dumps({k: round(v, 4) for k, v in wrong.items()}))
    for k, v in score.items():
        print(f"{k:16}", " ".join(f"{x:5.1f}" for x in np.mean(v, 0)), f"  mean {np.mean(v):.2f}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        video(os.path.join(a.out, "replay.mp4"), [np.concatenate([v[k] for v in vids]) for k in range(3)], P.FPS)


if __name__ == "__main__":
    main()
