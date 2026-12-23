"""Lets a trained network dream, and measures how far it strays.

  python -m lastlocal.train ... --dream 12

A dream starts from 8 recorded pictures. From then on the network draws, and is told only what it
would be told in play: the movements and where everybody is. Each picture is compared with the
recorded one after a trip through the autoencoder, which is the best it could do.
"""

import json
import os

import numpy as np
import torch

from . import clips, files, maps, model, render
from .coach import FPS
from .dream import Dream
from .loss import WindowLoss
from .record import REFERENCE_VIEWS
from .scores import db, sharpness

GIVEN = 8  # recorded pictures before a dream
FACE = 32  # pixels: the side of the square around his head


def print_json(entry):
    print(json.dumps(entry), flush=True)


def by_second(count):
    """The pictures of each second."""
    return [slice(i, i + FPS) for i in range(0, count, FPS)]


def dream(network, autoencoder, latents, clip, start, count, **settings):
    """Shows the recorded pictures of a clip from `start`, then lets the network draw `count` more.
    settings: for Dream
    -> its pictures, and the recorded ones as the autoencoder gives them back"""
    dreamer = Dream(network, **settings)
    references = latents.view_latent[clip, : len(REFERENCE_VIEWS)]
    poses = latents.view_pose[clip, : len(REFERENCE_VIEWS)]
    things = None if latents.things is None else latents.things[clip]
    dreamer.reset(references, poses, seed=clip, things=things)

    first, end = start + GIVEN, start + GIVEN + count
    drawn, real = [], latents.latent[clip, start:end].astype("f4")
    for i in range(start, end):
        told = latents.signals[clip, i], latents.threat[clip, i], latents.pose[clip, i]
        if i < first:
            dreamer.show(real[i - start], *told)
        else:
            drawn.append(dreamer.draw(*told).cpu())
    drawn = autoencoder.decode(torch.stack(drawn)).numpy()
    return drawn, autoencoder.decode(torch.from_numpy(real[GIVEN:])).numpy()


# ---- does it listen?

# What the network is told: the field of clips.Window, and which of its numbers
TOLD = {
    "forward, sideways": ("signals", slice(0, 2)),
    "turn": ("signals", slice(2, 3)),
    "tilt": ("signals", slice(3, 4)),
    "fan": ("signals", slice(4, 6)),
    "doors": ("signals", slice(6, 8)),
    "him": ("threat", slice(None)),
    "place": ("pose", slice(None)),
    "people": ("things", slice(None)),
}


def response(network, latents, device, batches=8):
    """How much the drawn picture depends on each thing the network is told: the change when that
    thing is swapped with another window's, as a share of the picture. Near 0: it is ignored."""
    loss, noise = WindowLoss(network.float(), device), 0.8
    told = dict(TOLD)
    if network.maps == maps.THREAT:
        del told["place"]
    if network.maps <= maps.THREAT + maps.PLACE:
        del told["people"]

    def drawn(window, seed):
        level = torch.full(window.latent.shape[:2], noise, device=device)
        source = torch.Generator(device=device).manual_seed(seed)
        direction, noisy, _ = loss.predict(window, level, level * 0, source, window.latent)
        return noisy - noise * direction

    changes = {name: [] for name in told}
    for i in range(batches):
        batch = latents.batch(4, np.random.default_rng([3, i]), no_memory=0)
        window = clips.Window(*(torch.from_numpy(np.asarray(x)).to(device) for x in batch))
        with torch.no_grad():
            usual = drawn(window, i)
            for name, (field, part) in told.items():
                values = getattr(window, field).clone()
                values[:, :, part] = values.roll(1, 0)[:, :, part]
                other = drawn(window._replace(**{field: values}), i)
                change = (other - usual)[:, 8:].std() / usual[:, 8:].std()
                changes[name].append(change.item())
    return {name: round(float(np.mean(values)), 3) for name, values in changes.items()}


# ---- where he is


def his_head(latents, clip, number):
    """Where his head is in a picture: (top, left) of a square around it, or None if it is out of
    view or far away. Benches and people in front of him are ignored."""
    things, pose = latents.things[clip], latents.pose[clip, number]
    x, z, yaw, pitch, eye = pose
    is_person = (things[:, maps.PRESENT] == 1) & (things[:, maps.KIND] == maps.PERSON)
    him = things[is_person & (things[:, maps.LOOKS_START] == 1)]
    if not len(him):
        return None
    him = him[0]
    if np.hypot(him[maps.X] - x, him[maps.Z] - z) > 3.5:
        return None
    camera = render.projection() @ render.view_matrix(x, eye, z, yaw, pitch)
    across, upward, _, ahead = camera @ np.array(
        [him[maps.X], him[maps.HIGH] - 0.13, him[maps.Z], 1]
    )
    if ahead < 0.3:
        return None
    height, width = render.RESOLUTION
    row, column = (1 - upward / ahead) * (height / 2), (1 + across / ahead) * (width / 2)
    half = FACE // 2
    if half <= row <= height - half and half <= column <= width - half:
        return int(row) - half, int(column) - half
    return None


def where_he_is_near(latents, dreams, count):
    """For each clip the start of a dream that shows his head most; the best clips first.
    -> [(clip, start)]"""
    shown = [
        [his_head(latents, clip, i) is not None for i in range(latents.length)]
        for clip in range(latents.clips)
    ]
    shown = np.cumsum(shown, 1)
    in_dream = shown[:, GIVEN + count - 1 :] - shown[:, GIVEN - 1 : latents.length - count]
    best = np.argsort(-in_dream.max(1), kind="stable")[:dreams]
    return [(int(clip), int(in_dream[clip].argmax())) for clip in best]


# ---- the dreams


def dreams(args, network, autoencoder, latents):
    """Several dreams, their scores for each second, and a video: left drawn, right recorded."""
    count = min(int(args.seconds * FPS), latents.length - GIVEN)
    if args.near:
        starts = where_he_is_near(latents, args.dream, count)
    else:
        rng, last = np.random.default_rng(5), latents.length - GIVEN - count
        starts = [
            (i * latents.clips // args.dream, int(rng.integers(last + 1)))
            for i in range(args.dream)
        ]

    settings = {"steps": args.denoise, "recall": args.recall, "own": not args.refs, "tau": args.tau}
    pairs, scores, on_people, faces = [], [], [], []
    for clip, start in starts:
        drawn, real = dream(network, autoencoder, latents, clip, start, count, **settings)
        pairs.append((drawn, real))
        scores.append([db(drawn[second], real[second]) for second in by_second(count)])
        still = np.repeat(real[:1], len(real), 0)
        entry = {
            "clip": str(latents.names[clip]),
            "from": start,
            "dB, all": round(db(drawn, real), 2),
            "dB, each second": [round(value, 1) for value in scores[-1]],
            "a still picture": round(db(still, real), 2),
        }
        print_json(entry)
        if latents.things is not None:
            shown = slice(start + GIVEN, start + GIVEN + count)
            on_people.append(score_on_people(latents, clip, shown, drawn, real))
            faces += cut_faces(latents, clip, shown, drawn, real)

    report_brightness(pairs, count)
    if on_people:
        means = [round(float(value), 2) for value in np.nanmean(on_people, 0)]
        print_json({"where people are, mean dB, each second": means})
    if faces:
        report_faces(faces, count // FPS)
    columns = [np.concatenate(column) for column in zip(*pairs)]
    files.save_video(os.path.join(args.out, f"dream-{name_of(args)}.mp4"), columns)
    means = [round(float(value), 2) for value in np.mean(scores, 0)]
    print_json({"dreams": len(scores), "seconds": count / FPS, "mean dB, each second": means})


def name_of(args):
    """What the video is called after."""
    name = f"{args.split}-{args.denoise}-{args.recall}"
    name += "-near" if args.near else ""
    name += "-refs" if args.refs else ""
    return name + (f"-tau{args.tau}" if args.tau else "")


def score_on_people(latents, clip, shown, drawn, real):
    """dB for each second, only where people are, hidden or not."""
    pose = torch.from_numpy(latents.pose[clip, shown])
    things = torch.from_numpy(latents.things[clip])[None]
    covered = maps.crowd_map(pose, things)[:, 0].numpy() > 0.5
    size = render.RESOLUTION[0] // model.ROWS  # pixels: the side of a cell
    covered = covered.repeat(size, 1).repeat(size, 2)
    return [db(drawn[s], real[s], covered[s]) for s in by_second(len(drawn))]


def cut_faces(latents, clip, shown, drawn, real):
    """-> [(second, his head as drawn, his head as recorded)]"""
    faces = []
    for i, number in enumerate(range(shown.start, shown.stop)):
        corner = his_head(latents, clip, number)
        if corner:
            top, left = corner
            square = i, slice(top, top + FACE), slice(left, left + FACE)
            faces.append((i // FPS, drawn[square], real[square]))
    return faces


def report_brightness(pairs, count):
    levels = [
        [[pictures[second].mean() for second in by_second(count)] for pictures in pair]
        for pair in pairs
    ]
    drawn, real = np.array(levels).swapaxes(0, 1)
    off = np.abs(drawn - real).mean(0).round(1).tolist()
    print_json({"mean brightness off by, each second": off, "of": round(float(real.mean()), 1)})


def contrast(pictures):
    """The mean difference between neighbouring pixels."""
    brightened = np.sqrt(pictures / 255.0).mean(-1)
    return np.abs(np.diff(brightened, axis=-1)).mean()


def report_faces(faces, seconds):
    drawn, real = np.stack([face[1] for face in faces]), np.stack([face[2] for face in faces])
    whole = [(i, 0, 0) for i in range(len(faces))]
    each_second = []
    for second in range(seconds):
        scores = [db(face[1], face[2]) for face in faces if face[0] == second]
        each_second.append(round(float(np.mean(scores)), 1) if scores else None)
    entry = {
        "his head": len(faces),
        "dB": round(db(drawn, real), 2),
        "detail in the right place": round(sharpness(drawn, real, whole, FACE), 3),
        "contrast against the recording": round(float(contrast(drawn) / contrast(real)), 3),
        "dB, each second": each_second,
    }
    print_json(entry)
