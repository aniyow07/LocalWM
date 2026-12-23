"""Playing the next-frame model: one coach, one frame at a time, with cached past and recalled frames.

  d = Dream(net); d.reset(reference latents, their poses); d.show(latent, ...) or d.draw(sig, threat, pose) every frame

With `d.record(decoder)` the work of `draw` becomes one recorded CUDA graph, about three times as fast on the laptop, and
`d.pic` holds the finished picture after each `draw`.
"""
import numpy as np
import torch

from . import clips as CL
from . import model as M

KEEP = 3                        # every third frame can be recalled later


class Dream:
    def __init__(self, net, steps=8, tau=0.0, recall=M.RECALL, own=True):
        """net: a NextFrame. steps: denoising passes a frame. tau: noise really mixed into every finished frame before it becomes the
        past, and the model is told so. It then leans less on its own mistakes: 0.2 played better than 0 (tested on drift_test).
        own: recall frames it drew itself too, not only the reference views, which are always right."""
        self.net, self.steps, self.n_recall, self.own = net, steps, recall, own
        w = net.inp.weight
        self.dev, self.dt = w.device, w.dtype
        R, S, dh = M.RECALL, M.RECALL + M.PAST, net.d // net.heads
        z = lambda *s, dt=self.dt: torch.zeros(s, device=self.dev, dtype=dt)
        self.K, self.V = z(net.depth, M.N, net.heads, S, dh), z(net.depth, M.N, net.heads, S, dh)
        self.raw = z(net.depth, M.N, net.heads, R, dh)                      # recalled keys before their rotation
        self.empty = z(net.depth, M.N, net.heads, 0, dh)
        self.mask = z(1, S + 1, dt=torch.bool)
        self.sig, self.threat = z(M.SIGNALS), z(net.maps, M.GH, M.GW)
        self.ts = torch.linspace(1, 0, steps + 1, device=self.dev)
        self.tau = torch.full((1,), tau, device=self.dev)
        self.zero = torch.zeros(1, device=self.dev)
        self.sid = [torch.full((1,), i, dtype=torch.long, device=self.dev) for i in range(3)]
        self.gen, self.grains = torch.Generator(device=self.dev), torch.Generator(device=self.dev)
        self.grain = z(net.c, M.GH, M.GW, dt=torch.float32)
        self.noise, self.pos, self.mpos = z(net.c, M.GH, M.GW, dt=torch.float32), z(1, dt=torch.float32), z(1, dt=torch.float32)
        self.graph = self.decoder = self.pic = None
        self.reset(None, None)

    @torch.inference_mode()
    def reset(self, ref_lat, ref_pose, seed=0, things=None):
        """Forgets everything. ref_lat [n, 16, 9, 16], ref_pose [n, 5]: the reference views of the new coach.
        things [n, THING]: who is where in it."""
        self.n, self.slots = 0, [None] * M.RECALL                           # slots: which view each recalled slot holds
        self.bank, self.poses = [], []
        self.refs = [] if ref_lat is None else list(torch.as_tensor(ref_lat).float())
        self.ref_pose = np.zeros((0, 5), "f4") if ref_pose is None else np.asarray(ref_pose)
        self.things = torch.zeros(1, M.THING) if things is None else torch.as_tensor(things).float()
        self.mask.zero_(); self.mask[0, -1] = True
        self.gen.manual_seed(seed); self.grains.manual_seed(seed + 1)

    def _maps(self, threat, pose):
        return M.told_maps(self.net.maps, torch.as_tensor(threat).float(), torch.as_tensor(np.asarray(pose, "f4")), self.things).to(self.dev, self.dt)

    def _recall(self, pose, fresh):
        """Puts the views nearest to this pose into the recalled slots; at most `fresh` new ones a frame."""
        old = max(0, (self.n - M.PAST + KEEP - 1) // KEEP) if self.own else 0                  # frames that have left the window
        poses = np.asarray(self.poses[:old], "f4").reshape(-1, 5)
        fr, vi = CL.choose(poses, self.ref_pose, pose, self.n_recall, gap=max(1, CL.GAP // KEEP))
        want = [("f", j) for j in fr] + [("v", j) for j in vi]
        new = [w for w in want if w not in self.slots][:fresh]
        free = [i for i, s in enumerate(self.slots[:self.n_recall]) if s is None] + [i for i, s in enumerate(self.slots) if s is not None and s not in want]
        for w, i in zip(new, free):
            z = (self.bank if w[0] == "f" else self.refs)[w[1]].to(self.dev, self.dt)
            seen_from = (self.poses if w[0] == "f" else self.ref_pose)[w[1]]
            _, k, v = self.net(z, self.zero, torch.zeros_like(self.sig), self._maps(torch.zeros(M.THREAT, M.GH, M.GW), seen_from), self.sid[2], self.zero, self.empty, self.empty)
            self.raw[:, :, :, i:i + 1], self.V[:, :, :, i:i + 1] = k, v
            self.slots[i], self.mask[0, i] = w, True
        # recalled frames always count as MEM_POS frames before the oldest one in the window
        self.pos.fill_(self.n); self.mpos.fill_(max(0, self.n - M.PAST) + M.MEM_POS)

    def _turn(self):
        """Rotates the recalled keys to where they count in time."""
        r = self.mpos * self.net.rf.float()
        self.K[:, :, :, :M.RECALL] = M._rot(self.raw, r.cos().to(self.dt), r.sin().to(self.dt))

    def _past(self, z):
        """The finished frame's keys and values, as later frames will see them."""
        z = (1 - self.tau) * z + self.tau * self.grain
        return self.net(z.to(self.dt), self.tau, self.sig, self.threat, self.sid[0], self.pos, self.K, self.V, self.mask)[1:]

    def _work(self):
        """Everything one drawn frame needs, on fixed buffers."""
        self._turn()
        x, last = self.noise, None
        for i in range(self.steps):
            v = self.net(x.to(self.dt), self.ts[i:i + 1], self.sig, self.threat, self.sid[1], self.pos, self.K, self.V, self.mask)[0].float()
            x = x + (self.ts[i + 1] - self.ts[i]) * (v if last is None else 1.5 * v - .5 * last)     # second order, as noclip plays
            last = v
        return x, *self._past(x), None if self.decoder is None else self.decoder(x)

    @torch.inference_mode()
    def record(self, decoder=None):
        """decoder: latent -> picture, on the GPU."""
        self.decoder = decoder
        for _ in range(3):
            self._work()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.res = self._work()

    def _store(self, z, k, v, pose):
        """Makes the finished frame part of the past."""
        i = M.RECALL + self.n % M.PAST
        self.K[:, :, :, i:i + 1], self.V[:, :, :, i:i + 1], self.mask[0, i] = k, v, True
        if self.n % KEEP == 0:
            self.bank.append(z.clone()); self.poses.append(np.asarray(pose, "f4"))
        self.n += 1

    def _inputs(self, sig, threat, pose, fresh):
        self.sig.copy_(torch.as_tensor(sig)); self.threat.copy_(self._maps(threat, pose))
        if self.tau:
            self.grain.normal_(generator=self.grains)
        self._recall(np.asarray(pose), fresh)

    @torch.inference_mode()
    def show(self, z, sig, threat, pose):
        """A frame that is already known: recorded, or drawn by the reset network."""
        self._inputs(sig, threat, pose, M.RECALL)
        z = torch.as_tensor(z).to(self.dev).float()
        self._turn()
        self._store(z, *self._past(z), pose)

    @torch.inference_mode()
    def draw(self, sig, threat, pose, noise=None, fresh=M.RECALL):
        """-> the next frame's latent, float [16, 9, 16]"""
        self._inputs(sig, threat, pose, fresh)
        if noise is None:
            self.noise.normal_(generator=self.gen)
        else:
            self.noise.copy_(noise)
        if self.graph:
            self.graph.replay()
        x, k, v, self.pic = self.res if self.graph else self._work()
        self._store(x, k, v, pose)
        return x.clone()
