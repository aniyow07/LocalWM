"""How the next-frame network learns from a window of pictures (after noclip).

The pictures of a window enter twice: as the past, with a little noise, and as targets mixed with
much noise. Target i sees the past pictures 0 to i-1, itself and the recalled pictures, and learns
the direction from noise to the picture. In half of the batches most of the past are the network's
own estimates, so that it learns to go on from its own mistakes.
"""

import torch
import torch.nn.functional as F

from . import maps, model
from .autoencoder import autocast
from .model import PAST, RECALL

WINDOW = PAST + 1  # pictures in a window
# Noise on the past: at most so much, on this share of the pictures
PAST_NOISE, PAST_NOISE_SHARE = 0.3, 0.8
# The network's own estimates as the past: on which share of the pictures, and from how much noise
# at least they are made
OWN_SHARE, OWN_NOISE = 0.75, 0.3
AFTER_CHANGE = 8  # pictures after a change of the coach that count twice


def layout(device):
    """The pictures of one long pass: recalled, past, targets.
    -> the stream of each, its position, and who may see whom if every recalled slot is filled"""
    number = torch.arange(WINDOW, device=device)
    counts = {model.RECALL_STREAM: RECALL, model.PAST_STREAM: WINDOW, model.TARGET_STREAM: WINDOW}
    stream = torch.cat([torch.full((n,), kind, device=device) for kind, n in counts.items()])
    recalled = torch.full((RECALL,), model.RECALL_POSITION, device=device)
    position = torch.cat((recalled, number, number))

    see = torch.zeros(len(stream), len(stream), dtype=torch.bool, device=device)
    past, targets = slice(RECALL, RECALL + WINDOW), slice(RECALL + WINDOW, None)
    see[:RECALL, :RECALL] = torch.eye(RECALL, dtype=torch.bool, device=device)
    see[past, past] = number[:, None] >= number[None]
    see[targets, past] = number[:, None] > number[None]
    see[targets, targets] = number[:, None] == number[None]
    return stream, position, see


def noise_levels(shape, device, source):
    """-> how much noise is on each target, and on each picture of the past"""

    def uniform():
        return torch.rand(shape, device=device, generator=source)

    # mostly middling, sometimes anything
    middling = uniform() < 0.9
    normal = torch.randn(shape, device=device, generator=source)
    target = torch.where(middling, torch.sigmoid(normal), uniform())
    past = PAST_NOISE * uniform() ** 1.5 * (uniform() < PAST_NOISE_SHARE)
    return target.clamp(1e-4, 1), past


def _cells(x):
    """[B, S] -> [B, S, 1, 1, 1], to multiply latents with"""
    return x[:, :, None, None, None]


def _mix(latent, noise, amount):
    return (1 - _cells(amount)) * latent + _cells(amount) * noise


class WindowLoss:
    def __init__(self, network, device, compiled=False, fade=0.0, black=None):
        """fade: share of windows whose past gets darker or brighter than it should.
        black [c, 9, 16]: the latent of a black picture, which fading needs"""
        self.network, self.device, self.fade, self.black = network, device, fade, black
        self.run = torch.compile(network.train_pass) if compiled else network.train_pass
        self.stream, self.position, self.see = layout(device)

    def __call__(self, window, source, own_past=False):
        """window: a batch from clips.Latents, on the device. source: a torch.Generator.
        own_past: replace most of the past with the network's own estimates"""
        noise, past_noise = noise_levels(window.latent.shape[:2], self.device, source)
        past = window.past
        if own_past:
            past = self._own_past(window, past_noise, source)
        if self.fade:
            past = self.fade_past(past, source)
        direction, _, pure = self.predict(window, noise, past_noise, source, past)
        weight = self._weight(window)
        error = (direction - (pure - window.latent)) ** 2 * weight
        return error.sum() / (weight.sum() * window.latent.shape[2])

    def predict(self, window, noise, past_noise, source, past):
        """One pass over a batch of windows. noise, past_noise [B, WINDOW]: how much, 0 to 1.
        -> the direction for each target, the noisy targets, and their noise"""

        def normal(like):
            return torch.randn(like.shape, device=self.device, generator=source)

        pure = normal(window.latent)
        shape = window.recalled.shape[:2]
        recall_noise = torch.rand(shape, device=self.device, generator=source)
        recall_noise = PAST_NOISE * recall_noise**1.5
        noisy = _mix(window.latent, pure, noise)
        recalled = _mix(window.recalled, normal(window.recalled), recall_noise)
        past = _mix(past, normal(window.latent), past_noise)

        # recalled pictures come without signals, and without him
        signals = window.signals
        no_signals = signals.new_zeros(len(signals), RECALL, model.SIGNALS)
        nobody = window.threat.new_zeros(len(signals), RECALL, *window.threat.shape[2:])
        things = window.things[:, None]
        told = maps.told(self.network.maps, window.threat, window.pose, things)
        recalled_told = maps.told(self.network.maps, nobody, window.recalled_pose, things)

        see = self.see.repeat(len(signals), 1, 1)
        see[:, RECALL:, :RECALL] = window.filled[:, None]
        with autocast(self.device):
            direction = self.run(
                torch.cat((recalled, past, noisy), 1),
                torch.cat((recall_noise, past_noise, noise), 1),
                torch.cat((no_signals, signals, signals), 1),
                torch.cat((recalled_told, told, told), 1),
                self.stream,
                self.position,
                see,
            )
        return direction[:, RECALL + WINDOW :].float(), noisy, pure

    @torch.no_grad()
    def _own_past(self, window, past_noise, source):
        """The past with most pictures replaced by the network's own estimates of them."""
        past, shape = window.past, past_noise.shape
        noise = torch.rand(shape, device=self.device, generator=source)
        noise = OWN_NOISE + (1 - OWN_NOISE) * noise
        direction, noisy, _ = self.predict(window, noise, past_noise, source, past)
        estimate = noisy - _cells(noise) * direction
        # not in a window whose past has lost its way already
        right = (past == window.latent).flatten(2).all(-1).all(-1, keepdim=True)
        own = right & (torch.rand(shape, device=self.device, generator=source) < OWN_SHARE)
        return torch.where(_cells(own), estimate, past)

    def fade_past(self, past, source):
        """The past [B, WINDOW, c, 9, 16] with a brightness that wanders off, as the network's own
        pictures do. The encoder is nearly linear in the square root of brightness, so darker means
        closer to black. Some colour and contrast wander too."""
        B, count, channels = past.shape[:3]

        def uniform(*shape):
            return torch.rand(shape, device=self.device, generator=source)

        def normal(*shape):
            return torch.randn(shape, device=self.device, generator=source)

        # 0 at first, then rising to 1: from some picture on, more or less quickly
        number = torch.arange(count, device=self.device)
        since = number + 1 - uniform(B, 1) * count * 0.6
        amount = _cells((since / (1 + uniform(B, 1) * count)).clamp(0, 1))
        level = 1 + amount * (uniform(B, 1, 1, 1, 1) * 1.1 - 0.65)
        tint = normal(B, 1, channels, 1, 1) * 0.08
        blotches = normal(B, channels, 2, 3) * 0.12
        blotches = F.interpolate(blotches, (model.ROWS, model.COLUMNS), mode="bilinear")
        faded = self.black + level * (past - self.black) + amount * (tint + blotches[:, None])
        return torch.where(uniform(B, 1, 1, 1, 1) < self.fade, faded, past)

    def _weight(self, window):
        """How much each cell of each picture counts."""
        if self.network.maps > maps.THREAT + maps.PLACE:
            weight = maps.importance(maps.crowd_map(window.pose, window.things[:, None]))
        else:
            weight = 1 + window.threat[:, :, :1]  # cells he covers count up to twice
        early = torch.arange(WINDOW, device=self.device) < AFTER_CHANGE
        return weight * _cells(1 + (window.at_start[:, None] & early))
