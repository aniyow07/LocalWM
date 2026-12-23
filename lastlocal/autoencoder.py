"""The autoencoder: pictures to latents and back.

  python -m lastlocal.autoencoder train  --data data_v2 --out runs/ae [--steps 30000]
  python -m lastlocal.autoencoder test   --data data_v2 --out runs/ae
  python -m lastlocal.autoencoder encode --data data_v2 --out runs/ae

`train` continues when it is started again. `test` prints the scores on coaches the network never
saw. `encode` packs every clip into runs/ae/<split>.npz.

With `--init runs/ae/ae.pt` it goes on from another autoencoder. Together with `--heads .5` that
makes sharper faces.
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
from PIL import Image

from . import clips, files, learning, model, record
from .render import KIND, KINDS
from .scores import HEAD, db, find_heads, sharpness

# How much the pixels of each kind of thing count in training; the others count 1.
WEIGHTS = {"passenger": 3, "man": 4, "lookalike": 4, "pole": 2, "door": 1.5, "bag": 2, "fan": 2}
PULL = 1e-3  # keeps the latents from outgrowing the noise added to them
TARGET = {"all": 30, "passenger": 26, "man": 26, "pole": 26, "door": 26}  # dB that `test` asks for


def autocast(device):
    return torch.autocast(device, torch.bfloat16, enabled=device == "cuda")


class Autoencoder:
    """A trained autoencoder. Its latents have mean 0 and size 1 in each channel."""

    def __init__(self, path, device):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        self.device, self.step = device, checkpoint["step"]
        size = {"c": len(checkpoint["mean"]), "short": checkpoint.get("short", False)}
        self.encoder = model.Encoder(**size).to(device).eval()
        self.decoder = model.Decoder(**size).to(device).eval()
        self.encoder.load_state_dict(checkpoint["ema_enc"])
        self.decoder.load_state_dict(checkpoint["ema_dec"])
        self.mean = torch.tensor(checkpoint["mean"], device=device).view(-1, 1, 1)
        self.std = torch.tensor(checkpoint["std"], device=device).view(-1, 1, 1)

    @torch.inference_mode()
    def encode(self, pictures, at_once=64):
        """uint8 [T, 144, 256, 3] -> float32 [T, c, 9, 16] on the CPU"""
        latents = []
        for i in range(0, len(pictures), at_once):
            batch = torch.tensor(pictures[i : i + at_once], device=self.device)
            with autocast(self.device):
                latent = self.encoder(model.to_net(batch))
            latents.append(((latent.float() - self.mean) / self.std).cpu())
        return torch.cat(latents)

    @torch.inference_mode()
    def decode(self, latents, at_once=64):
        """-> uint8 [T, 144, 256, 3] on the CPU"""
        pictures = []
        for i in range(0, len(latents), at_once):
            batch = latents[i : i + at_once].to(self.device).float()
            with autocast(self.device):
                picture = self.decoder(batch * self.std + self.mean)
            pictures.append(model.to_picture(picture).cpu())
        return torch.cat(pictures)


# ---- how good it is


def score(autoencoder, pictures, kinds):
    """-> dB over the whole picture and over each kind of thing, and the pictures that came back"""
    redrawn = autoencoder.decode(autoencoder.encode(pictures)).numpy()
    scores = {"all": db(redrawn, pictures)}
    for number, kind in enumerate(KINDS):
        if (kinds == number).any():
            scores[kind] = db(redrawn, pictures, kinds == number)
    heads = find_heads(kinds, np.random.default_rng(0))
    scores["head detail"] = sharpness(redrawn, pictures, heads)
    return {name: round(value, 2) for name, value in scores.items()}, redrawn


def use_of_new_channels(autoencoder, pictures, old=model.CHANNELS):
    """What the pictures lose, in dB, when the channels after the first `old` are blanked."""
    latents = autoencoder.encode(pictures)
    whole = db(autoencoder.decode(latents).numpy(), pictures)
    latents = latents.clone()
    latents[:, old:] = 0
    return whole - db(autoencoder.decode(latents).numpy(), pictures)


def known(pictures, kinds):
    """Only the pictures of which it is known what each pixel shows."""
    mask = kinds[:, 0, 0] < 255
    return pictures[mask], kinds[mask]


def spread(length, count):
    """So many numbers from 0 to length - 1, evenly spread."""
    return np.linspace(0, length - 1, count).astype(int)


def held_out(root, split, count):
    """So many pictures with their kinds, spread over the clips of a split."""
    folders = record.folders(root, split)
    folders = [folders[i] for i in spread(len(folders), min(30, len(folders)))]
    with ThreadPoolExecutor(4) as pool:
        stills = list(pool.map(clips.stills, folders))
    pictures, kinds = (np.concatenate(parts) for parts in zip(*(known(*clip) for clip in stills)))
    some = spread(len(pictures), min(count, len(pictures)))
    return pictures[some], kinds[some]


# ---- training


def edges(x):
    """Fine detail: each pixel against its four neighbours, for each colour by itself."""
    centre = 4 * x
    left = F.pad(x, (1, 0, 0, 0), mode="replicate")[:, :, :, :-1]
    right = F.pad(x, (0, 1, 0, 0), mode="replicate")[:, :, :, 1:]
    above = F.pad(x, (0, 0, 1, 0), mode="replicate")[:, :, :-1]
    below = F.pad(x, (0, 0, 0, 1), mode="replicate")[:, :, 1:]
    return centre - (left + right + above + below)


def wider(weights, network):
    """The weights of an autoencoder with fewer channels, made to fit this one. The new channels
    carry something from the start, but no picture changes until the decoder learns to use them."""
    fitted = {}
    for name, wanted in network.state_dict().items():
        old = weights[name]
        if old.shape != wanted.shape:
            new = torch.zeros_like(wanted)
            if name.startswith("out"):
                # as strong as the old ones: near zero, the noise would drown them
                new = torch.randn_like(wanted) * (old.std() if old.numel() > 99 else 0)
            new[tuple(slice(size) for size in old.shape)] = old
            old = new
        fitted[name] = old
    return fitted


class Trainer:
    def __init__(self, args, device):
        self.args, self.device, self.step = args, device, 0
        size = {"c": args.channels, "short": args.short}
        self.encoder = model.Encoder(**size).to(device)
        self.decoder = model.Decoder(**size).to(device)
        # which networks learn
        learning_ones = [self.decoder] if args.decoder_only else [self.encoder, self.decoder]
        self.parameters = [p for network in learning_ones for p in network.parameters()]
        self.optimizer = learning.make_optimizer(self.parameters, args.lr, device)
        self.average_encoder = copy.deepcopy(self.encoder)
        self.average_decoder = copy.deepcopy(self.decoder)
        self.path = os.path.join(args.out, "ae.pt")
        checkpoint = self._load()

        self.scale = None  # the mean and size of the latents, if they must stay as they are
        if args.decoder_only:
            if not checkpoint:
                raise SystemExit("--decoder_only needs --init")
            self.scale = {"mean": checkpoint["mean"], "std": checkpoint["std"]}
        self.perceptual = self._load_perceptual() if args.lpips else None
        self.rng = np.random.default_rng(self.step)
        self.weights = torch.ones(256, device=device)
        for kind, weight in WEIGHTS.items():
            self.weights[KIND[kind]] = weight

    def _load(self):
        """Goes on from an earlier run, or from --init. -> the checkpoint, if there is one"""
        if os.path.exists(self.path):
            checkpoint = torch.load(self.path, map_location=self.device, weights_only=True)
            self.encoder.load_state_dict(checkpoint["enc"])
            self.decoder.load_state_dict(checkpoint["dec"])
            self.average_encoder.load_state_dict(checkpoint["ema_enc"])
            self.average_decoder.load_state_dict(checkpoint["ema_dec"])
            self.optimizer.load_state_dict(checkpoint["opt"])
            self.step = checkpoint["step"]
            return checkpoint
        if self.args.init:
            checkpoint = torch.load(self.args.init, map_location=self.device, weights_only=True)
            for network, name in (
                (self.encoder, "ema_enc"),
                (self.decoder, "ema_dec"),
                (self.average_encoder, "ema_enc"),
                (self.average_decoder, "ema_dec"),
            ):
                network.load_state_dict(wider(checkpoint[name], network))
            return checkpoint
        return None

    def _load_perceptual(self):
        import lpips  # only training needs it

        return lpips.LPIPS(net="vgg", verbose=False).to(self.device).eval().requires_grad_(False)

    def save(self, source):
        """source: a clips.Pictures, to measure the latents on"""
        latents = []
        with torch.no_grad(), autocast(self.device):
            for _ in range(1 + 512 // self.args.batch):
                pictures = torch.as_tensor(source.get()[0], device=self.device)
                latents.append(self.average_encoder(model.to_net(pictures)).float())
        latents = torch.cat(latents)
        measured = {
            "mean": latents.mean((0, 2, 3)).tolist(),
            "std": latents.std((0, 2, 3)).tolist(),
        }
        checkpoint = {
            "enc": self.encoder.state_dict(),
            "dec": self.decoder.state_dict(),
            "ema_enc": self.average_encoder.state_dict(),
            "ema_dec": self.average_decoder.state_dict(),
            "opt": self.optimizer.state_dict(),
            "step": self.step,
            "short": self.args.short,
            **(self.scale or measured),
        }
        torch.save(checkpoint, self.path + ".tmp")
        files.finish(self.path + ".tmp", self.path)

    def _heads_loss(self, redrawn, real, kinds):
        """Heads once more, enlarged, so that a face is not just a few pixels."""
        squares = find_heads(kinds, self.rng) if self.args.heads else []
        if not squares:
            return redrawn.new_zeros(())

        def enlarge(x):
            heads = [x[i, :, top : top + HEAD, left : left + HEAD] for i, top, left in squares]
            return F.interpolate(torch.stack(heads), scale_factor=4, mode="bilinear")

        redrawn, real = enlarge(redrawn), enlarge(real)
        loss = (redrawn - real).abs().mean()
        return loss + (self.perceptual(redrawn, real).mean() if self.perceptual else 0)

    def learn(self, pictures, kinds):
        """One step. -> the parts of the loss that are logged"""
        args = self.args
        real = model.to_net(torch.as_tensor(pictures, device=self.device))
        weights = self.weights[torch.as_tensor(kinds, device=self.device).long()][:, None]
        with autocast(self.device):
            with torch.set_grad_enabled(not args.decoder_only):
                latent = self.encoder(real)
            redrawn = self.decoder(latent + args.noise * torch.randn_like(latent))
        redrawn, latent = redrawn.float(), latent.float()

        def weighted(error):
            return (error * weights).mean() / weights.mean()

        absolute = weighted((redrawn - real).abs())
        perceptual = redrawn.new_zeros(())
        if self.perceptual:
            perceptual = self.perceptual(redrawn, real).mean()
        heads = self._heads_loss(redrawn, real, kinds)
        fine = weighted((edges(redrawn) - edges(real)).abs()) if args.edges else 0
        square = weighted((redrawn - real) ** 2)
        loss = args.edges * fine + args.heads * heads + absolute + 4 * square
        loss = loss + args.lpips * perceptual + PULL * (latent**2).mean()

        rate = learning.learning_rate(self.step, args.steps, args.lr, 500, 0.05)
        learning.descend(self.optimizer, loss, self.parameters, rate)
        self.step += 1
        averages = [*self.average_decoder.parameters()]
        if not args.decoder_only:
            averages = [*self.average_encoder.parameters(), *averages]
        learning.follow(averages, self.parameters, self.step, 0.999)
        return torch.stack((absolute, perceptual, latent.std(), heads)).detach()


def train(args, device):
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    trainer = Trainer(args, device)
    folders = chosen_folders(args, "train")
    source = clips.Pictures(folders, args.batch, args.threads, args.pool, seed=trainer.step)
    if args.only:
        test_pictures, test_kinds = known(*clips.stills(folders[0]))
    else:
        test_pictures, test_kinds = held_out(args.data, "val", 120)
    millions = [model.count_parameters(n) / 1e6 for n in (trainer.encoder, trainer.decoder)]
    print(
        f"{millions[0]:.1f}M + {millions[1]:.1f}M parameters, {len(folders)} clips, "
        f"from step {trainer.step}",
        flush=True,
    )

    start, first, total = time.time(), trainer.step, 0
    while trainer.step < args.steps:
        total = total + trainer.learn(*source.get())
        step = trainer.step
        if step % args.every and step != args.steps:
            continue
        l1, perceptual, size, heads = (total / (step - first)).tolist()
        speed = (step - first) / (time.time() - start)
        if not all(map(math.isfinite, (l1, perceptual, size, heads))):
            raise SystemExit(f"step {step}: the loss is not a number")
        trainer.save(source)
        scores, _ = score(Autoencoder(trainer.path, device), test_pictures, test_kinds)
        if args.channels > model.CHANNELS:
            saved = Autoencoder(trainer.path, device)
            scores["new channels"] = round(use_of_new_channels(saved, test_pictures), 2)
        entry = {
            "step": step,
            "l1": round(l1, 4),
            "lpips": round(perceptual, 4),
            "size": round(size, 2),
            "heads": round(heads, 4),
            "steps_s": round(speed, 2),
            "db": scores,
        }
        print(json.dumps(entry), flush=True)
        with open(os.path.join(args.out, "log.jsonl"), "a") as file:
            file.write(json.dumps(entry) + "\n")
        start, first, total = time.time(), step, 0


# ---- the other commands


def chosen_folders(args, split):
    folders = record.folders(args.data, split)
    return [f for f in folders if not args.only or os.path.basename(f) == args.only]


def read_clip(folder):
    """-> its folder, scene, arrays, pictures and single views"""
    names = "move", "fan", "doors", "threat", "pose", "view_pose"
    with np.load(os.path.join(folder, "clip.npz")) as file:
        arrays = {name: file[name] for name in names}
    pictures = files.read_video(os.path.join(folder, "frames.mkv"))
    views = files.read_video(os.path.join(folder, "views.mkv"))
    return folder, clips.read_scene(folder), arrays, pictures, views


def encode(args, device):
    """Packs all clips of each split into one file."""
    autoencoder = Autoencoder(os.path.join(args.out, "ae.pt"), device)
    for split in args.splits.split(","):
        folders, start, rows = chosen_folders(args, split), time.time(), []
        if not folders:
            continue
        with ThreadPoolExecutor(4) as pool:
            for i in range(0, len(folders), 8):  # a few at a time: raw clips are large
                for clip in pool.map(read_clip, folders[i : i + 8]):
                    rows.append(pack(autoencoder, *clip))
        path = os.path.join(args.out, f"{split}.npz")
        packed = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
        files.save_npz(path, ae_step=autoencoder.step, **packed)
        latents = packed["lat"]
        print(
            f"{split}: {len(folders)} clips, latents {latents.shape}, "
            f"size {latents.astype('f4').std():.2f}, {time.time() - start:.0f} s, "
            f"{os.path.getsize(path) / 1e9:.2f} GB",
            flush=True,
        )


def pack(autoencoder, folder, scene, arrays, pictures, views):
    """One clip as clips.Latents reads it."""
    doors = np.broadcast_to(arrays["doors"], (len(pictures), 2))
    signals = np.concatenate((arrays["move"], arrays["fan"], doors), 1)
    return {
        "name": os.path.basename(folder),
        "mix": scene.mix,
        "lat": autoencoder.encode(pictures).numpy().astype("f2"),
        "sig": signals.astype("f4"),
        "threat": arrays["threat"].astype("f2"),
        "pose": arrays["pose"],
        "view_lat": autoencoder.encode(views).numpy().astype("f2"),
        "view_pose": arrays["view_pose"],
    }


def grid(pictures, columns):
    """One large picture: the first column takes every `columns`-th, and so on."""
    stacks = [np.concatenate(pictures[i::columns], 0) for i in range(columns)]
    return Image.fromarray(np.concatenate(stacks, 1))


def test(args, device):
    """Prints the scores, and saves pictures beside what became of them: heads.png and test.png."""
    pictures, kinds = held_out(args.data, args.split, 300)
    autoencoder = Autoencoder(os.path.join(args.out, "ae.pt"), device)
    scores, redrawn = score(autoencoder, pictures, kinds)
    low = {k: scores[k] for k, least in TARGET.items() if k in scores and scores[k] < least}
    entry = {"split": args.split, "step": autoencoder.step, "db": scores, "below target": low}
    print(json.dumps(entry))

    heads, pairs = find_heads(kinds, np.random.default_rng(1)), []
    for i in spread(len(heads), 24):
        number, top, left = heads[i]
        square = number, slice(top, top + HEAD), slice(left, left + HEAD)
        pair = np.concatenate((pictures[square], redrawn[square]), 1)
        pairs.append(pair.repeat(4, 0).repeat(4, 1))
    grid(pairs, 4).save(os.path.join(args.out, "heads.png"))
    pairs = [np.concatenate((pictures[i], redrawn[i]), 1) for i in spread(len(pictures), 12)]
    grid(pairs, 2).save(os.path.join(args.out, "test.png"))


def main():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add("what", choices=["train", "test", "encode"])
    add("--data", required=True, help="the recorded dataset")
    add("--out", required=True, help="the folder for ae.pt and the packed latents")
    add("--only", default="", help="a single clip, by the name of its folder")
    # train
    add("--steps", type=int, default=30000)
    add("--every", type=int, default=1000, help="steps between two scores")
    add("--batch", type=int, default=16)
    add("--lr", type=float, default=4e-4)
    add("--lpips", type=float, default=0.1, help="weight of the perceptual loss; 0 leaves it out")
    add("--heads", type=float, default=0.0, help="extra weight on people's heads")
    add("--edges", type=float, default=0.0, help="weight of fine detail")
    add("--channels", type=int, default=model.CHANNELS, help="numbers for each cell of a latent")
    add("--short", action="store_true", help="with shortcuts: keeps more detail and colour")
    add("--noise", type=float, default=0.1, help="added to latents; with less they hold more")
    add("--decoder_only", action="store_true", help="leave the encoder and its latents as they are")
    add("--init", default="", help="weights to start from")
    add("--threads", type=int, default=4)
    add("--pool", type=int, default=4000, help="pictures kept in memory (0.15 MB each)")
    # test, encode
    add("--split", default="test", help="for test")
    add("--splits", default="train,val,test", help="for encode")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    {"train": train, "test": test, "encode": encode}[args.what](args, device)


if __name__ == "__main__":
    main()
