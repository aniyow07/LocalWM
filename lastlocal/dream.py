"""Playing the next-frame network, one picture at a time.

What it knows of earlier pictures is cached, so that only the new one costs time.

  dream = Dream(network)
  dream.reset(reference latents, their poses)
  dream.show(latent, ...)               # a picture that is already known
  dream.draw(signals, threat, pose)     # one that the network draws

With `dream.record(decode)` the work of `draw` becomes one recorded CUDA graph, about three times as
fast on the laptop, and `dream.picture` holds the finished picture after each `draw`.
"""

import numpy as np
import torch

from . import clips, maps, model
from .model import PAST, RECALL

KEEP = 3  # every third picture can be recalled later


class Dream:
    def __init__(self, network, steps=8, tau=0.0, recall=RECALL, own=True):
        """network: a NextFrame. steps: passes for each picture.
        recall: how many pictures to recall.
        tau: noise really mixed into every finished picture before it becomes the past, and the
        network is told so. It then leans less on its own mistakes: 0.2 played better than 0.
        own: recall pictures it drew itself too, not only the reference views."""
        self.network, self.steps, self.recall, self.own = network, steps, recall, own
        weight = network.inp.weight
        self.device, self.dtype = weight.device, weight.dtype

        # The cache: a slot for each recalled picture, then one for each of the past, used in turn.
        head_width = network.d // network.heads
        layers = network.depth, model.CELLS, network.heads
        self.keys = self._zeros(*layers, RECALL + PAST, head_width)
        self.values = self._zeros(*layers, RECALL + PAST, head_width)
        self.recalled_keys = self._zeros(*layers, RECALL, head_width)  # before `rotate`
        self.no_slots = self._zeros(*layers, 0, head_width)
        # which slots are filled, and last the picture itself
        self.filled = self._zeros(1, RECALL + PAST + 1, dtype=torch.bool)

        # The inputs of the next picture. They stay in place: the recorded graph reads them there.
        cells = model.ROWS, model.COLUMNS
        self.signals = self._zeros(model.SIGNALS)
        self.told = self._zeros(network.maps, *cells)
        self.noise = self._zeros(network.c, *cells, dtype=torch.float32)
        self.grain = self._zeros(network.c, *cells, dtype=torch.float32)  # what tau mixes in
        self.position = self._zeros(1, dtype=torch.float32)
        self.recall_position = self._zeros(1, dtype=torch.float32)

        self.levels = torch.linspace(1, 0, steps + 1, device=self.device)  # of noise
        self.tau = torch.full((1,), tau, device=self.device)
        self.clean = torch.zeros(1, device=self.device)
        self.streams = [
            torch.full((1,), i, dtype=torch.long, device=self.device) for i in model.STREAMS
        ]
        self.noise_source = torch.Generator(device=self.device)
        self.grain_source = torch.Generator(device=self.device)

        self.decode = None  # latent -> picture, if `draw` should also make the picture
        self.picture = None
        self.graph, self.graph_result = None, None
        self.reset(None, None)

    def _zeros(self, *shape, dtype=None):
        return torch.zeros(shape, device=self.device, dtype=dtype or self.dtype)

    # ---- what to call

    @torch.inference_mode()
    def reset(self, references, reference_poses, seed=0, things=None):
        """Forgets everything.
        references [n, c, 9, 16], reference_poses [n, 5]: views of the new coach.
        things [n, THING]: who is where in it."""
        self.count = 0  # pictures since then
        self.own_latents, self.own_poses = [], []  # those that can be recalled
        if references is None:
            self.references, self.reference_poses = [], np.zeros((0, 5), "f4")
        else:
            self.references = list(torch.as_tensor(references).float())
            self.reference_poses = np.asarray(reference_poses)
        if things is None:
            self.things = torch.zeros(1, maps.THING)
        else:
            self.things = torch.as_tensor(things).float()
        # what each recalled slot holds: ("own" or "reference", number), or None
        self.slots = [None] * RECALL
        self.filled.zero_()
        self.filled[0, -1] = True
        self.noise_source.manual_seed(seed)
        self.grain_source.manual_seed(seed + 1)

    @torch.inference_mode()
    def show(self, latent, signals, threat, pose):
        """A picture that is already known: recorded, or drawn by the simulator."""
        self._prepare(signals, threat, pose, RECALL)
        self._place_recalled()
        latent = torch.as_tensor(latent).to(self.device).float()
        self._store(latent, *self._as_past(latent), pose)

    @torch.inference_mode()
    def draw(self, signals, threat, pose, noise=None, fresh=RECALL):
        """fresh: how many pictures may be newly recalled, because each takes time.
        -> the next latent, float [c, 9, 16]"""
        self._prepare(signals, threat, pose, fresh)
        if noise is None:
            self.noise.normal_(generator=self.noise_source)
        else:
            self.noise.copy_(noise)
        if self.graph:
            self.graph.replay()
            latent, keys, values, self.picture = self.graph_result
        else:
            latent, keys, values, self.picture = self._work()
        self._store(latent, keys, values, pose)
        return latent.clone()

    @torch.inference_mode()
    def record(self, decode=None):
        """Records the work of `draw`. decode: latent -> picture, on the GPU"""
        self.decode = decode
        for _ in range(3):
            self._work()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_result = self._work()

    # ---- the work for one picture

    def _prepare(self, signals, threat, pose, fresh):
        """Puts everything in place that the network sees."""
        self.signals.copy_(torch.as_tensor(signals))
        self.told.copy_(self._told(threat, pose))
        if self.tau:
            self.grain.normal_(generator=self.grain_source)
        self._recall(np.asarray(pose), fresh)

    def _told(self, threat, pose):
        threat = torch.as_tensor(threat).float()
        pose = torch.as_tensor(np.asarray(pose, "f4"))
        return maps.told(self.network.maps, threat, pose, self.things).to(self.device, self.dtype)

    def _recall(self, pose, fresh):
        """Puts the views nearest to this pose into the recalled slots; at most `fresh` new ones."""
        # only pictures that have left the past
        old = max(0, (self.count - PAST + KEEP - 1) // KEEP) if self.own else 0
        own_poses = np.asarray(self.own_poses[:old], "f4").reshape(-1, 5)
        gap = max(1, clips.GAP // KEEP)
        own, references = clips.choose(own_poses, self.reference_poses, pose, self.recall, gap)
        wanted = [("own", i) for i in own] + [("reference", i) for i in references]
        new = [view for view in wanted if view not in self.slots][:fresh]
        empty = [i for i, view in enumerate(self.slots[: self.recall]) if view is None]
        unwanted = [
            i for i, view in enumerate(self.slots) if view is not None and view not in wanted
        ]
        for view, slot in zip(new, empty + unwanted):
            self._remember(view, slot)
        self.position.fill_(self.count)
        self.recall_position.fill_(max(0, self.count - PAST) + model.RECALL_POSITION)

    def _remember(self, view, slot):
        """Puts a view into a recalled slot."""
        kind, number = view
        if kind == "own":
            latent, pose = self.own_latents[number], self.own_poses[number]
        else:
            latent, pose = self.references[number], self.reference_poses[number]
        nobody = torch.zeros(maps.THREAT, model.ROWS, model.COLUMNS)
        _, keys, values = self.network(
            latent.to(self.device, self.dtype),
            self.clean,
            torch.zeros_like(self.signals),
            self._told(nobody, pose),
            self.streams[model.RECALL_STREAM],
            self.clean,  # position 0: `_place_recalled` rotates the keys later
            self.no_slots,
            self.no_slots,
        )
        self.recalled_keys[:, :, :, slot : slot + 1] = keys
        self.values[:, :, :, slot : slot + 1] = values
        self.slots[slot] = view
        self.filled[0, slot] = True

    def _place_recalled(self):
        """Rotates the recalled keys to where they count in time."""
        when = self.recall_position * self.network.time_waves.float()
        cos, sin = when.cos().to(self.dtype), when.sin().to(self.dtype)
        self.keys[:, :, :, :RECALL] = model.rotate(self.recalled_keys, cos, sin)

    def _run(self, latent, noise, stream):
        """One pass. -> direction, keys, values"""
        return self.network(
            latent.to(self.dtype),
            noise,
            self.signals,
            self.told,
            self.streams[stream],
            self.position,
            self.keys,
            self.values,
            self.filled,
        )

    def _as_past(self, latent):
        """The keys and values of a finished picture, as later pictures will see them."""
        latent = (1 - self.tau) * latent + self.tau * self.grain
        return self._run(latent, self.tau, model.PAST_STREAM)[1:]

    def _work(self):
        """All that one drawn picture needs, on fixed buffers. -> latent, keys, values, picture"""
        self._place_recalled()
        latent, last = self.noise, None
        for i in range(self.steps):
            level = self.levels[i : i + 1]
            direction = self._run(latent, level, model.TARGET_STREAM)[0].float()
            # second order: it also uses the direction of the step before
            better = direction if last is None else 1.5 * direction - 0.5 * last
            latent = latent + (self.levels[i + 1] - self.levels[i]) * better
            last = direction
        keys, values = self._as_past(latent)
        picture = self.decode(latent) if self.decode else None
        return latent, keys, values, picture

    def _store(self, latent, keys, values, pose):
        """Makes the finished picture part of the past."""
        slot = RECALL + self.count % PAST
        self.keys[:, :, :, slot : slot + 1] = keys
        self.values[:, :, :, slot : slot + 1] = values
        self.filled[0, slot] = True
        if self.count % KEEP == 0:
            self.own_latents.append(latent.clone())
            self.own_poses.append(np.asarray(pose, "f4"))
        self.count += 1
