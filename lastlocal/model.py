"""The networks.

NextFrame  draws the next picture's latent from past pictures, recalled pictures and this picture's
           signals
Encoder    turns a picture [B, 3, 144, 256] into a latent [B, channels, 9, 16]. It prepares the
           training data and, in play, the views after a change of the coach
Decoder    turns a latent back into a picture

A latent has 9 x 16 cells, one for each 16 x 16 pixels. Pictures inside the networks are square
roots of brightness, from -1 to 1 (`to_net`, `to_picture`), so that errors in the dark coach count
about as much as they are seen. What NextFrame is told about each cell comes from maps.py.

Adapted from noclip (Apache License 2.0; see NOTICE): wm/model.py and wm/fast.py.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import maps

CHANNELS = 16  # of a latent, unless the autoencoder was trained with more
ROWS, COLUMNS = maps.ROWS, maps.COLUMNS
CELLS = ROWS * COLUMNS

SIGNALS = 8  # numbers with each picture: movement (4), fan (2), doors (2)
SIGNAL_SCALE = (16.0, 30.0, 5.0, 30.0, 1.0, 1.0, 1.0, 1.0)  # brings each to a size of about 1

PAST, RECALL = 23, 8  # pictures it sees: the last ones, and recalled older ones or reference views
RECALL_POSITION = -4  # in time, all recalled pictures count as just before the past
STREAMS = PAST_STREAM, TARGET_STREAM, RECALL_STREAM = 0, 1, 2  # what a picture is, for NextFrame


def to_net(picture):
    """uint8 [..., H, W, 3] -> float [..., 3, H, W] from -1 to 1"""
    return (picture.float() / 255).sqrt().movedim(-1, -3) * 2 - 1


def to_picture(x):
    """The other way round."""
    brightness = ((x.float().clamp(-1, 1) + 1) / 2) ** 2
    return (brightness * 255).round().to(torch.uint8).movedim(-3, -1)


def count_parameters(network):
    return sum(parameter.numel() for parameter in network.parameters())


# ---- the next picture


def _norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def rotate(x, cos, sin):
    """Rotary position embedding: turns each pair of numbers by an angle that stands for time."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    """Attention between the cells of a picture, then between the pictures at one cell, then two
    plain layers."""

    # The short names of the layers are in the trained models, so they stay.
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        self.ada = nn.Linear(width, 6 * width)  # scales and shifts from the condition
        self.sq = nn.Linear(width, 3 * width)  # attention between cells: into it
        self.so = nn.Linear(width, width)  # and out of it
        self.tq = nn.Linear(width, 3 * width)  # attention between pictures: into it
        self.tout = nn.Linear(width, width)  # and out of it
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )

    def train_pass(self, x, condition, cos, sin, mask):
        """All S pictures of B windows at once. x [B, S, cells, width], condition [B, S, width],
        cos and sin [S, head_width / 2], mask [B * cells, 1, S, S]"""
        B, S, _, width = x.shape
        shape = 3, self.heads, self.head_width
        changes = self.ada(condition)[:, :, None]
        scale1, shift1, scale2, shift2, scale3, shift3 = changes.chunk(6, -1)

        inner = self.sq(_norm(x) * (1 + scale1) + shift1)
        q, k, v = inner.view(B * S, CELLS, *shape).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.so(y.transpose(1, 2).reshape(B, S, CELLS, width))

        inner = self.tq(_norm(x) * (1 + scale2) + shift2).transpose(1, 2)
        q, k, v = inner.reshape(B * CELLS, S, *shape).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.tout(y.transpose(1, 2).reshape(B, CELLS, S, width)).transpose(1, 2)

        return x + self.mlp(_norm(x) * (1 + scale3) + shift3)

    def forward(self, x, condition, cos, sin, keys, values, mask=None):
        """One picture. x [cells, width].
        keys, values [cells, heads, slots, head_width]: earlier pictures at the same cell.
        mask [1, slots + 1]: which slots are filled, and this picture itself.
        -> x, and this picture's own key and value"""
        shape = 3, self.heads, self.head_width
        changes = self.ada(condition)
        scale1, shift1, scale2, shift2, scale3, shift3 = changes.chunk(6, -1)

        inner = self.sq(_norm(x) * (1 + scale1) + shift1)
        q, k, v = inner.view(1, CELLS, *shape).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.so(y.transpose(1, 2).reshape(CELLS, -1))

        inner = self.tq(_norm(x) * (1 + scale2) + shift2)
        q, k, v = inner.view(CELLS, 1, *shape).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        all_keys, all_values = torch.cat((keys, k), 2), torch.cat((values, v), 2)
        y = F.scaled_dot_product_attention(q, all_keys, all_values, attn_mask=mask)
        x = x + self.tout(y.transpose(1, 2).reshape(CELLS, -1))

        return x + self.mlp(_norm(x) * (1 + scale3) + shift3), k, v


class NextFrame(nn.Module):
    """Learns the direction from noise to the next picture. There are two ways through it, with the
    same result: `train_pass` for whole windows, and `forward`, as in play, for one picture with the
    earlier ones cached."""

    # The names of the arguments and layers are in the trained models, so they stay.
    def __init__(self, d=384, depth=8, heads=6, c=CHANNELS, maps=maps.THREAT):
        """d: width. c: channels of a latent. maps: channels of maps.told, which it sees too"""
        super().__init__()
        self.d, self.depth, self.heads, self.c, self.maps = d, depth, heads, c, maps
        self.inp = nn.Linear(c + maps, d)
        self.pos = nn.Parameter(torch.randn(CELLS, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.a_mlp = nn.Sequential(nn.Linear(SIGNALS, d), nn.SiLU(), nn.Linear(d, d))
        self.stream = nn.Embedding(len(STREAMS), d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.ada, self.out = nn.Linear(d, 2 * d), nn.Linear(d, c)

        head_width = d // heads
        noise_waves = torch.exp(-math.log(10000.0) * torch.arange(128) / 128)
        time_waves = 1.0 / (200.0 ** (torch.arange(0, head_width, 2) / head_width))
        self.register_buffer("noise_waves", noise_waves, persistent=False)
        self.register_buffer("time_waves", time_waves, persistent=False)
        self.register_buffer("scale", torch.tensor(SIGNAL_SCALE), persistent=False)

        # it starts out changing nothing
        for layer in [block.ada for block in self.blocks] + [self.ada, self.out]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def train_pass(self, latents, noise, signals, told, stream, position, mask):
        """All S pictures of B windows at once. latents [B, S, c, 9, 16], signals [B, S, 8],
        told [B, S, maps, 9, 16], stream [S], position [S], noise [B, S]: 0 clean, 1 only noise,
        mask [B, S, S]: row i says which pictures picture i may see.
        -> direction, shaped like the latents"""
        B, S = latents.shape[:2]
        angle = noise.float()[..., None] * 1000.0 * self.noise_waves.float()
        waves = torch.cat((angle.cos(), angle.sin()), -1)
        condition = self.t_mlp(waves) + self.a_mlp(signals * self.scale) + self.stream(stream)
        when = position.float()[:, None] * self.time_waves.float()
        cells = torch.cat((latents, told), 2).flatten(3).transpose(2, 3)
        x = self.inp(cells) + self.pos
        mask = mask[:, None, None].expand(B, CELLS, 1, S, S).reshape(B * CELLS, 1, S, S)
        cos, sin = when.cos().to(x.dtype), when.sin().to(x.dtype)
        for block in self.blocks:
            x = block.train_pass(x, condition, cos, sin, mask)
        scale, shift = self.ada(condition)[:, :, None].chunk(2, -1)
        return self.out(_norm(x) * (1 + scale) + shift).transpose(2, 3).reshape(latents.shape)

    def forward(self, latent, noise, signals, told, stream, position, keys, values, mask=None):
        """One picture. latent [c, 9, 16], noise [1], signals [8], told [maps, 9, 16], stream [1],
        position [1], keys and values [depth, cells, heads, slots, head_width], mask [1, slots + 1].
        -> direction [c, 9, 16], and this picture's keys and values, with one slot"""
        dtype = self.inp.weight.dtype
        angle = noise.float() * 1000.0 * self.noise_waves.float()
        waves = torch.cat((angle.cos(), angle.sin())).to(dtype)[None]
        signals = (signals * self.scale.to(dtype))[None]
        condition = self.t_mlp(waves) + self.a_mlp(signals) + self.stream(stream)
        when = position.float() * self.time_waves.float()
        cos, sin = when.cos().to(dtype), when.sin().to(dtype)
        x = self.inp(torch.cat((latent, told)).flatten(1).T) + self.pos
        new_keys, new_values = [], []
        for i, block in enumerate(self.blocks):
            x, key, value = block(x, condition, cos, sin, keys[i], values[i], mask)
            new_keys.append(key)
            new_values.append(value)
        scale, shift = self.ada(condition).chunk(2, -1)
        direction = self.out(_norm(x) * (1 + scale) + shift).T.view(self.c, ROWS, COLUMNS)
        return direction, torch.stack(new_keys), torch.stack(new_values)


def load(path, device, dtype=None):
    """-> a trained NextFrame, and all that its file holds"""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    network = NextFrame(**checkpoint["size"])
    network.load_state_dict(checkpoint["ema"])
    return network.to(device, dtype).eval(), checkpoint


# ---- the autoencoder. The names of its layers are in the trained models, so they stay


class Res(nn.Module):
    """Two convolutions that change the picture a little."""

    def __init__(self, channels):
        super().__init__()
        self.a = nn.Conv2d(channels, channels, 3, padding=1)
        self.b = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.silu(self.a(F.silu(x))))


def fold(x, channels):
    """The plain shortcut past a change of size: fewer channels by averaging, more by repeating."""
    have = x.shape[1]
    if have % channels == 0:
        return x.unflatten(1, (channels, have // channels)).mean(2)
    if have < channels:
        return x.repeat(1, math.ceil(channels / have), 1, 1)[:, :channels]
    cells = x.flatten(2).transpose(1, 2)
    cells = F.interpolate(cells, size=channels, mode="linear")
    return cells.transpose(1, 2).unflatten(2, x.shape[2:])


class Encoder(nn.Module):
    """short: with shortcuts (after DC-AE), which let fine detail and colour through. Nothing in
    them is learned."""

    def __init__(self, widths=(32, 64, 96, 128, 192), c=CHANNELS, short=False):
        super().__init__()
        self.short = short
        self.inp = nn.Conv2d(3, widths[0], 3, padding=1)
        self.lv = nn.ModuleList(Res(width) for width in widths)
        self.down = nn.ModuleList(
            nn.Conv2d(4 * before, after, 1) for before, after in zip(widths, widths[1:])
        )
        self.out = nn.Conv2d(widths[-1], c, 3, padding=1)

    def _change(self, layer, x, y):
        """layer(y), with a shortcut from x"""
        return layer(y) + (fold(x, layer.out_channels) if self.short else 0)

    def forward(self, x):
        x = self.inp(x)
        for i, level in enumerate(self.lv):
            x = level(x)
            if i < len(self.down):
                x = F.pixel_unshuffle(x, 2)  # half the size, four times the channels
                x = self._change(self.down[i], x, x)
        return self._change(self.out, x, F.silu(x))


class Decoder(nn.Module):
    def __init__(self, widths=(192, 128, 96, 64, 32), blocks=2, c=CHANNELS, short=False):
        super().__init__()
        self.short = short
        self.inp = nn.Conv2d(c, widths[0], 3, padding=1)
        self.lv = nn.ModuleList(
            nn.Sequential(*[Res(width) for _ in range(blocks)]) for width in widths
        )
        self.up = nn.ModuleList(
            nn.Conv2d(before, 4 * after, 1) for before, after in zip(widths, widths[1:])
        )
        self.out = nn.Conv2d(widths[-1], 3, 3, padding=1)

    _change = Encoder._change

    def forward(self, latent):
        x = self._change(self.inp, latent, latent)
        for i, level in enumerate(self.lv):
            x = level(x)
            if i < len(self.up):
                x = self._change(self.up[i], x, F.silu(x))
                x = F.pixel_shuffle(x, 2)  # twice the size, a quarter of the channels
        return self.out(F.silu(x))
