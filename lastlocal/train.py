"""Trains the next-frame network on packed latents, and lets it dream.

  # the long run
  python -m lastlocal.train --data runs/ae --out runs/wm --steps 30000 --mb 12 --compile
  # only dream
  python -m lastlocal.train --data runs/ae --out runs/wm --dream 12 --split val
  # one clip, as a test
  python -m lastlocal.train --data runs/ae --out runs/one --only 00000-0 --length 64 --mb 3

Started again, it continues. RUN/log.jsonl holds the losses, RUN/model.pt the network. How it learns
is in loss.py, and what a dream shows in evaluate.py.
"""

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch

from . import clips, evaluate, files, learning, maps, model, render
from .autoencoder import Autoencoder
from .loss import WINDOW, WindowLoss

OWN_PAST = 0.5  # share of batches in which the past is the network's own


def open_latents(args, split):
    path = os.path.join(args.data, f"{split}.npz")
    return clips.Latents(path, args.skip, WINDOW, args.only, args.first, args.length)


def to_device(window, device):
    """A batch of windows as tensors."""
    tensors = (torch.from_numpy(np.asarray(value)) for value in window)
    return clips.Window(*(tensor.to(device, non_blocking=True) for tensor in tensors))


class Trainer:
    """The network, its running average, which is what plays, and the optimizer."""

    def __init__(self, args, channels, device):
        """channels: of a latent"""
        told = maps.THREAT
        if args.place or args.people:
            told += maps.PLACE
        if args.people:
            told += maps.CROWD
        if args.light:
            told += maps.LIGHT
        self.size = {"d": args.d, "depth": args.depth, "heads": args.heads, "c": channels}
        self.size["maps"] = told
        self.network = model.NextFrame(**self.size).to(device)
        if args.init:
            self._start_from(args.init, device)
        self.average = copy.deepcopy(self.network).requires_grad_(False).eval()
        self.parameters = list(self.network.parameters())
        self.averages = list(self.average.parameters())
        self.optimizer = learning.make_optimizer(self.parameters, args.lr, device)
        self.args, self.step = args, 0
        self.path = os.path.join(args.out, "model.pt")
        if os.path.exists(self.path):
            self._continue(device)

    def _start_from(self, path, device):
        """From a trained network that may have been told less."""
        weights = torch.load(path, map_location=device, weights_only=True)["ema"]
        old, new = weights["inp.weight"], torch.zeros_like(self.network.inp.weight)
        new[:, : old.shape[1]] = old  # what it is newly told starts out changing nothing
        self.network.load_state_dict({**weights, "inp.weight": new})

    def _continue(self, device):
        checkpoint = torch.load(self.path, map_location=device, weights_only=True)
        self.network.load_state_dict(checkpoint["net"])
        self.average.load_state_dict(checkpoint["ema"])
        self.optimizer.load_state_dict(checkpoint["opt"])
        self.step = checkpoint["step"]

    def save(self):
        checkpoint = {
            "size": self.size,
            "net": self.network.state_dict(),
            "ema": self.average.state_dict(),
            "opt": self.optimizer.state_dict(),
            "step": self.step,
        }
        torch.save(checkpoint, self.path + ".tmp")
        files.finish(self.path + ".tmp", self.path)

    def learn(self, loss):
        """One step."""
        args = self.args
        rate = learning.learning_rate(self.step, args.steps, args.lr, args.warmup, 0.1)
        learning.descend(self.optimizer, loss, self.parameters, rate)
        self.step += 1
        learning.follow(self.averages, self.parameters, self.step, args.ema)

    def own_past_share(self):
        """The share of batches in which it goes on from its own pictures. For a new network that
        begins after a tenth of the steps."""
        if self.args.init:
            return OWN_PAST
        return OWN_PAST * min(1, max(0, self.step / self.args.steps - 0.1) / 0.05)


class Validation:
    """The loss of the running average on the same few batches each time."""

    def __init__(self, network, latents, count, device):
        self.loss, self.device = WindowLoss(network, device), device
        self.batches = [latents.batch(2, np.random.default_rng([99, i])) for i in range(count)]

    @torch.no_grad()
    def __call__(self):
        source = torch.Generator(device=self.device).manual_seed(4)
        batches = (to_device(batch, self.device) for batch in self.batches)
        return float(np.mean([self.loss(batch, source).item() for batch in batches]))


def black_latent(args, device):
    autoencoder = Autoencoder(os.path.join(args.data, "ae.pt"), device)
    black = np.zeros((1, *render.RESOLUTION, 3), np.uint8)
    return autoencoder.encode(black)[0].to(device)


def train(args, device):
    if args.light and not args.people:
        raise SystemExit("--light goes with --people")
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    latents = open_latents(args, "train")
    if args.only:
        held_out = latents
    else:
        held_out = clips.Latents(os.path.join(args.data, "val.npz"), args.skip)
    if args.people and (latents.things is None or held_out.things is None):
        raise SystemExit("--people needs `python -m lastlocal.clips` first")
    trainer = Trainer(args, latents.latent.shape[2], device)
    latents.drift = args.drift
    if args.people:
        latents.seek_him()
        print(f"{len(latents.near)} windows with him close", flush=True)

    first = trainer.step
    black = black_latent(args, device) if args.fade else None
    loss_of = WindowLoss(trainer.network, device, args.compile, args.fade, black)
    validate = Validation(trainer.average, held_out, args.val_batches, device)
    source = torch.Generator(device=device).manual_seed(1000 + first)
    feeder, rng = clips.Feeder(latents, args.mb, 1 + first), np.random.default_rng(7 + first)
    millions = model.count_parameters(trainer.network) / 1e6
    print(
        f"{millions:.1f}M parameters, {latents.clips} clips of {latents.length} frames, "
        f"from step {first}",
        flush=True,
    )

    start = saved = time.time()
    total = 0
    while trainer.step < args.steps:
        own_past = rng.random() < trainer.own_past_share()
        loss = loss_of(to_device(feeder.get(), device), source, own_past)
        trainer.learn(loss)
        total = total + loss.detach()
        step, last = trainer.step, trainer.step == args.steps
        if step % args.log_every and not last:
            continue

        mean, frames = total.item() / (step - first), (step - first) * args.mb * WINDOW
        if not math.isfinite(mean):
            raise SystemExit(f"step {step}: the loss is not a number")
        entry = {"step": step, "loss": round(mean, 4)}
        entry["frames_s"] = round(frames / (time.time() - start), 1)
        if device == "cuda":
            entry["gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        if step % args.eval_every == 0 or last:
            entry["val"] = round(validate(), 4)
        print(json.dumps(entry), flush=True)
        with open(os.path.join(args.out, "log.jsonl"), "a") as file:
            file.write(json.dumps(entry) + "\n")
        if time.time() - saved > args.save_s or last:
            trainer.save()
            saved = time.time()
        start, first, total = time.time(), step, 0


def parse_arguments():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add("--data", required=True, help="the folder with ae.pt and the packed latents")
    add("--out", required=True)
    add("--skip", default="full,facing,uniform", help="kinds of coach that the game does not need")
    add("--only", default="", help="learn a single clip")
    add("--first", type=int, default=0, help="use each clip from this picture on")
    add("--length", type=int, default=0, help="and only so many pictures; 0: all")

    training = parser.add_argument_group("training")
    add = training.add_argument
    add("--steps", type=int, default=30000)
    add("--mb", type=int, default=12, help="windows a step")
    add("--lr", type=float, default=2e-4)
    add("--warmup", type=int, default=500, help="steps until the full learning rate")
    add("--ema", type=float, default=0.999, help="how much of the running average stays each step")
    add("--init", default="", help="a trained network to go on from")
    add("--compile", action="store_true", help="slower to start, then faster")
    add("--log_every", type=int, default=50)
    add("--eval_every", type=int, default=1000)
    add("--val_batches", type=int, default=16)
    add("--save_s", type=float, default=600, help="seconds between two saves")

    size = parser.add_argument_group("the network")
    add = size.add_argument
    add("--d", type=int, default=384, help="width")
    add("--depth", type=int, default=8)
    add("--heads", type=int, default=6)
    add("--place", action="store_true", help="tell it where each picture is seen from")
    add("--people", action="store_true", help="and where people and bags are, and their looks")
    add("--light", action="store_true", help="and how brightly each lamp shines")

    harder = parser.add_argument_group("windows with a past that has gone wrong")
    add = harder.add_argument
    add("--fade", type=float, default=0.0, help="share of them that is too dark or too bright")
    add("--drift", type=float, default=0.0, help="share of them that has lost its way")

    dreaming = parser.add_argument_group("dreaming")
    add = dreaming.add_argument
    add("--dream", type=int, default=0, help="do not train; let it dream this many times")
    add("--near", action="store_true", help="where he is close and in view, instead of anywhere")
    add("--split", default="val")
    add("--seconds", type=float, default=10)
    add("--denoise", type=int, default=8, help="passes a picture")
    add("--recall", type=int, default=model.RECALL, help="recalled pictures, 0 to 8")
    add("--refs", action="store_true", help="recall only the reference views, not its own pictures")
    add("--tau", type=float, default=0.0, help="noise mixed into its own past")
    return parser.parse_args()


def main():
    args = parse_arguments()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.dream:
        train(args, device)
        return
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    network, checkpoint = model.load(os.path.join(args.out, "model.pt"), device, dtype)
    print(f"model at step {checkpoint['step']}")
    latents = open_latents(args, args.split)
    if not args.only:
        response = evaluate.response(copy.deepcopy(network), latents, device)
        print(json.dumps({"response": response}), flush=True)
    autoencoder = Autoencoder(os.path.join(args.data, "ae.pt"), device)
    evaluate.dreams(args, network, autoencoder, latents)


if __name__ == "__main__":
    main()
