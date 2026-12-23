"""Who draws the pictures while you play: the simulator, or the trained network.

Both have a `name` and `frame(coach, moved)`, which returns the picture of this moment,
uint8 [144, 256, 3].
"""

import copy
import os

import numpy as np
import torch

from . import clips, model, render
from .autoencoder import Autoencoder
from .dream import Dream
from .record import REFERENCE_VIEWS


def draw(renderer, coach):
    """What the player sees, drawn by the simulator. -> picture, kinds"""
    body = coach.body
    return renderer.draw(body.x, body.z, body.yaw, body.pitch, coach.fan, coach.time, coach.eye)


class Simulator:
    """Draws with the renderer that made the footage."""

    name = "3D coach"

    def __init__(self):
        self.renderer = render.Renderer()

    def frame(self, coach, moved):
        if coach.changed:
            self.renderer.set_scene(coach.scene, coach.cuts)
        return draw(self.renderer, coach)[0]


def trained_file(path, name):
    """path: the file itself, or the folder it is in."""
    return os.path.join(path, name) if os.path.isdir(path) else path


class Network:
    """Draws with the trained next-frame model. After each change of the coach it starts afresh from
    a picture and eight reference views that the simulator draws."""

    def __init__(self, model_path, autoencoder_path, steps=8, own=True, tau=0.2, fresh=1):
        """steps: passes a picture.
        own: recall the network's own pictures too, not only the reference views.
        tau: noise mixed into its own past, so that it leans less on its mistakes.
        fresh: how many views may be newly recalled for each picture. More take too long to play."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        network, checkpoint = model.load(trained_file(model_path, "model.pt"), device, dtype)
        self.name = f"AI, step {checkpoint['step']}"
        self.fresh = fresh
        self.renderer = render.Renderer()
        self.autoencoder = Autoencoder(trained_file(autoencoder_path, "ae.pt"), device)
        self.dream = Dream(network, steps, tau, own=own)

        poses = [(x, z, yaw, 0.0, render.EYE) for x, z, yaw in REFERENCE_VIEWS]
        self.reference_poses = np.array(poses, "f4")
        self.known = None  # the coach that the reference views show
        self.references = None  # their latents

        self.autoencoder.decoder.to(dtype)
        if device == "cuda":
            self.dream.record(self._decode)
        else:
            self.dream.decode = self._decode

    def _decode(self, latent):
        coder = self.autoencoder
        latent = (latent * coder.std + coder.mean)[None]
        dtype = next(coder.decoder.parameters()).dtype
        return model.to_picture(coder.decoder(latent.to(dtype))[0])

    def frame(self, coach, moved):
        signals, threat = coach.told(moved)
        if coach.changed:
            return self._start_afresh(coach, signals, threat)
        self.dream.draw(signals, threat, coach.pose(), fresh=self.fresh)
        return self.dream.picture.cpu().numpy()

    def _start_afresh(self, coach, signals, threat):
        """Shows the network the changed coach. -> the first picture, as the simulator draws it"""
        pictures = []
        # After a blink the reference views still hold, which saves most of the time.
        same = coach.scene == self.known
        if not same:
            self.renderer.set_scene(coach.scene, coach.cuts)
            for x, z, yaw in REFERENCE_VIEWS:
                view = x, z, yaw, 0.0, coach.fan, coach.time, render.EYE
                pictures.append(self.renderer.draw(*view)[0])
        first = draw(self.renderer, coach)[0]
        latents = self.autoencoder.encode(np.stack([*pictures, first]))
        if not same:
            self.known, self.references = copy.deepcopy(coach.scene), latents[:-1]

        things = clips.things(coach.scene)
        self.dream.reset(self.references, self.reference_poses, seed=coach.cuts, things=things)
        self.dream.show(latents[-1], signals, threat, coach.pose())
        return first
