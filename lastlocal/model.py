"""The networks.

Encoder    turns a picture [B, 3, 144, 256] into a latent [B, 16, 9, 16]. Only used to prepare the training data
NextFrame  draws the next frame's latent from cached past frames, recalled frames, and this frame's signals
Reset      draws a latent straight from the game state (used in the dark)
Decoder    turns a latent [B, 16, 9, 16] into a picture [B, 3, 144, 256]

Pictures in the networks are square roots of brightness, from -1 to 1 (`to_net`, `to_pic`), so that errors in the dark
coach count about as much as they are seen.

Adapted from noclip (Apache License 2.0; see NOTICE): wm/model.py and wm/fast.py.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

C, GH, GW = 16, 9, 16
N = GH * GW
THREAT, SIGNALS = 3, 8          # channels of the map of where he appears; movement (4), fan (2), doors (2)
PAST, RECALL = 23, 8
MEM_POS = -4                    # recalled frames all count as this many frames before the window's first one
SIG_SCALE = (16.0, 30.0, 5.0, 30.0, 1.0, 1.0, 1.0, 1.0)     # brings each movement to a size of about 1


ROOM = (9.0, 2.6, 1.6)          # half the coach's length, its height, half its width, in metres (world.py)
WAVES = ((36.0, 12.0, 4.0, 1.5), (5.2, 2.0, 0.8), (6.4, 2.0, 0.8))      # metres, along, up and across the coach
PLACE = 2 * sum(map(len, WAVES)) + 9


def place_map(pose):
    """Which spot of the empty coach each cell of a picture looks at, from the camera alone. pose [..., 5]: x, z, yaw, pitch,
    eye height. -> [..., PLACE, 9, 16]: waves of the point where the ray meets the coach's shell, how near it is, the ray,
    and where the camera stands. It says nothing about people, bags or doors."""
    p = pose.float()
    w = 2 * math.pi
    tx = math.tan(math.radians(75.0) / 2)
    sx = ((torch.arange(GW, device=p.device) + .5) / GW * 2 - 1) * tx
    sy = (1 - (torch.arange(GH, device=p.device) + .5) / GH * 2) * tx * GH / GW
    sy, sx = torch.meshgrid(sy, sx, indexing="ij")
    x, z, yaw, tilt, eye = (p[..., i, None, None] for i in range(5))
    f, r = (yaw.cos() * tilt.cos(), tilt.sin(), yaw.sin() * tilt.cos()), (-yaw.sin(), torch.zeros_like(yaw), yaw.cos())
    u = (r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0])
    d = torch.stack([f[i] + sx * r[i] + sy * u[i] for i in range(3)], -3)
    d = d / d.norm(dim=-3, keepdim=True)
    at = torch.stack([v.expand(d[..., 0, :, :].shape) for v in (x, eye, z)], -3)
    hi, lo = (torch.tensor(v, device=p.device)[:, None, None] for v in (ROOM, (-ROOM[0], 0.0, -ROOM[2])))
    far = (torch.where(d > 0, hi - at, lo - at) / torch.where(d > 0, d.clamp(min=1e-6), d.clamp(max=-1e-6))).amin(-3, keepdim=True).clamp(.05, 30)
    hit = at + far * d
    out = [fn(hit[..., i, :, :] * w / l) for i, ls in enumerate(WAVES) for l in ls for fn in (torch.sin, torch.cos)]
    cam = [torch.sin(at[..., 0, :, :] * w / 36), torch.cos(at[..., 0, :, :] * w / 36), torch.sin(at[..., 0, :, :] * w / 6), torch.cos(at[..., 0, :, :] * w / 6), at[..., 2, :, :] / ROOM[2]]
    return torch.cat((torch.stack(out + cam, -3), d, 1 / (1 + far)), -3)


def to_net(pic):
    """uint8 [..., H, W, 3] -> float [..., 3, H, W] from -1 to 1"""
    return (pic.float() / 255).sqrt().movedim(-1, -3) * 2 - 1


def to_pic(x):
    """The other way round."""
    return (((x.float().clamp(-1, 1) + 1) / 2) ** 2 * 255).round().to(torch.uint8).movedim(-3, -1)


def _norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


def _rot(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ada = nn.Linear(d, 6 * d)
        self.sq, self.so = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.tq, self.tout = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))

    def train_pass(self, x, cond, cos, sin, mask):
        """x [B, S, N, d]: all frames of a window at once. cond [B, S, d]; cos, sin [S, dh/2]; mask [B, 1, 1, S, S]."""
        B, S, _, d = x.shape
        h, dh = self.h, self.dh
        s1, b1, s2, b2, s3, b3 = self.ada(cond)[:, :, None].chunk(6, -1)
        q, k, v = self.sq(_norm(x) * (1 + s1) + b1).view(B * S, N, 3, h, dh).permute(2, 0, 3, 1, 4)
        x = x + self.so(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, S, N, d))
        q, k, v = self.tq(_norm(x) * (1 + s2) + b2).transpose(1, 2).reshape(B * N, S, 3, h, dh).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(_rot(q, cos, sin), _rot(k, cos, sin), v, attn_mask=mask)
        x = x + self.tout(y.transpose(1, 2).reshape(B, N, S, d)).transpose(1, 2)
        return x + self.mlp(_norm(x) * (1 + s3) + b3)

    def forward(self, x, cond, cos, sin, K, V, mask=None):
        """x [N, d], one frame. K, V [N, heads, slots, dh]: earlier frames' keys and values at the same grid cell.
        mask [1, slots + 1]: which slots are filled, and this frame itself.
        Returns x and this frame's own temporal key and value."""
        h, dh = self.h, self.dh
        s1, b1, s2, b2, s3, b3 = self.ada(cond).chunk(6, -1)
        q, k, v = self.sq(_norm(x) * (1 + s1) + b1).view(1, N, 3, h, dh).permute(2, 0, 3, 1, 4)
        x = x + self.so(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(N, -1))
        q, k, v = self.tq(_norm(x) * (1 + s2) + b2).view(N, 1, 3, h, dh).permute(2, 0, 3, 1, 4)
        q, k = _rot(q, cos, sin), _rot(k, cos, sin)
        y = F.scaled_dot_product_attention(q, torch.cat((K, k), 2), torch.cat((V, v), 2), attn_mask=mask)
        x = x + self.tout(y.transpose(1, 2).reshape(N, -1))
        return x + self.mlp(_norm(x) * (1 + s3) + b3), k, v


class NextFrame(nn.Module):
    def __init__(self, d=384, depth=8, heads=6, c=C, maps=THREAT):
        """maps: channels that come with each picture: the map of where he appears, and with PLACE more also `place_map`."""
        super().__init__()
        self.d, self.depth, self.heads, self.c, self.maps = d, depth, heads, c, maps
        self.inp = nn.Linear(c + maps, d)
        self.pos = nn.Parameter(torch.randn(N, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.a_mlp = nn.Sequential(nn.Linear(SIGNALS, d), nn.SiLU(), nn.Linear(d, d))
        self.stream = nn.Embedding(3, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.ada, self.out = nn.Linear(d, 2 * d), nn.Linear(d, c)
        self.register_buffer("tf", torch.exp(-math.log(10000.0) * torch.arange(128) / 128), persistent=False)
        self.register_buffer("rf", 1.0 / (200.0 ** (torch.arange(0, d // heads, 2) / (d // heads))), persistent=False)
        self.register_buffer("scale", torch.tensor(SIG_SCALE), persistent=False)
        for m in [b.ada for b in self.blocks] + [self.ada, self.out]:
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def train_pass(self, z, t, sig, threat, stream, pos, mask):
        """All frames of B windows at once. z [B, S, C, 9, 16], t [B, S], sig [B, S, 8], threat [B, S, maps, 9, 16], stream [S],
        pos [S], mask [B, S, S]: row i says which frames frame i may see. -> velocity, shaped like z"""
        ang = t.float()[..., None] * 1000.0 * self.tf.float()
        cond = self.t_mlp(torch.cat((ang.cos(), ang.sin()), -1)) + self.a_mlp(sig * self.scale) + self.stream(stream)
        r = pos.float()[:, None] * self.rf.float()
        x = self.inp(torch.cat((z, threat), 2).flatten(3).transpose(2, 3)) + self.pos
        B, S = z.shape[:2]
        m = mask[:, None, None].expand(B, N, 1, S, S).reshape(B * N, 1, S, S)
        cos, sin = r.cos(), r.sin()
        for b in self.blocks:
            x = b.train_pass(x, cond, cos.to(x.dtype), sin.to(x.dtype), m)
        s, b = self.ada(cond)[:, :, None].chunk(2, -1)
        return self.out(_norm(x) * (1 + s) + b).transpose(2, 3).reshape(z.shape)

    def forward(self, z, t, sig, threat, stream, pos, K, V, mask=None):
        """One frame, one pass. z [C, 9, 16], t [1], sig [8], threat [maps, 9, 16], stream [1], pos [1], mask [1, slots + 1].
        K, V [depth, N, heads, slots, dh]. -> velocity [C, 9, 16], keys and values [depth, N, heads, 1, dh]"""
        dt = self.inp.weight.dtype
        ang = t.float() * 1000.0 * self.tf.float()
        cond = self.t_mlp(torch.cat((ang.cos(), ang.sin())).to(dt)[None]) + self.a_mlp((sig * self.scale.to(dt))[None]) + self.stream(stream)
        r = pos.float() * self.rf.float()
        cos, sin = r.cos().to(dt), r.sin().to(dt)
        x = self.inp(torch.cat((z, threat)).flatten(1).T) + self.pos
        ks, vs = [], []
        for i, b in enumerate(self.blocks):
            x, k, v = b(x, cond, cos, sin, K[i], V[i], mask)
            ks.append(k); vs.append(v)
        s, b = self.ada(cond).chunk(2, -1)
        return self.out(_norm(x) * (1 + s) + b).T.view(self.c, GH, GW), torch.stack(ks), torch.stack(vs)


class Reset(nn.Module):
    """State tokens and a camera ray for each grid cell in, latent out, in one pass."""

    def __init__(self, d=320, depth=6, heads=5, tokens=70, width=32):
        super().__init__()
        self.st, self.ray = nn.Linear(width, d), nn.Linear(6, d)
        self.kind = nn.Parameter(torch.randn(tokens, d) * 0.02)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerEncoder(lay, depth, enable_nested_tensor=False)
        self.out = nn.Linear(d, C)

    def forward(self, state, rays):
        x = torch.cat((self.ray(rays), self.st(state) + self.kind), 1)
        return self.out(self.net(x)[:, :N]).transpose(1, 2).reshape(-1, C, GH, GW)


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.b(F.silu(self.a(F.silu(x))))


def fold(x, c):
    """c channels made of more, by averaging, or of fewer, by repeating: the plain shortcuts past every change of size."""
    n = x.shape[1]
    if n % c == 0:
        return x.unflatten(1, (c, n // c)).mean(2)
    if n < c:
        return x.repeat(1, math.ceil(c / n), 1, 1)[:, :c]
    return F.interpolate(x.flatten(2).transpose(1, 2), size=c, mode="linear").transpose(1, 2).unflatten(2, x.shape[2:])


class Encoder(nn.Module):
    """short: with shortcuts (after DC-AE), which let fine detail and colour through. They have no parameters."""

    def __init__(self, ch=(32, 64, 96, 128, 192), c=C, short=False):
        super().__init__()
        self.short = short
        self.inp = nn.Conv2d(3, ch[0], 3, padding=1)
        self.lv = nn.ModuleList(Res(c) for c in ch)
        self.down = nn.ModuleList(nn.Conv2d(4 * a, b, 1) for a, b in zip(ch, ch[1:]))
        self.out = nn.Conv2d(ch[-1], c, 3, padding=1)

    def forward(self, x):
        x = self.inp(x)
        for i, lv in enumerate(self.lv):
            x = lv(x)
            if i < len(self.down):
                u = F.pixel_unshuffle(x, 2)
                x = self.down[i](u) + (fold(u, self.down[i].out_channels) if self.short else 0)
        return self.out(F.silu(x)) + (fold(x, self.out.out_channels) if self.short else 0)


class Decoder(nn.Module):
    def __init__(self, ch=(192, 128, 96, 64, 32), blocks=2, c=C, short=False):
        super().__init__()
        self.short = short
        self.inp = nn.Conv2d(c, ch[0], 3, padding=1)
        self.lv = nn.ModuleList(nn.Sequential(*[Res(c) for _ in range(blocks)]) for c in ch)
        self.up = nn.ModuleList(nn.Conv2d(a, 4 * b, 1) for a, b in zip(ch, ch[1:]))
        self.out = nn.Conv2d(ch[-1], 3, 3, padding=1)

    def forward(self, z):
        x = self.inp(z) + (fold(z, self.inp.out_channels) if self.short else 0)
        for i, lv in enumerate(self.lv):
            x = lv(x)
            if i < len(self.up):
                x = F.pixel_shuffle(self.up[i](F.silu(x)) + (fold(x, self.up[i].out_channels) if self.short else 0), 2)
        return self.out(F.silu(x))


def params(m):
    return sum(p.numel() for p in m.parameters())
