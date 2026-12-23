"""Checks a recorded dataset and makes what a person needs to judge it.

  python -m lastlocal.review --data data --out review

review/report.txt      what was recorded, against what was planned, and any problem found
review/ride-*.mp4      whole rides with a caption: what the player does, where the man is, what
                       changed in the dark
review/sheet-*.png     many coaches at a glance
"""

import argparse
import collections
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from . import clips, files, record, render, world

DOING = {  # what the scripted player does, by the names in driver.py
    "walk": "walking",
    "away": "looks at someone, away, and back",
    "look": "looking at a passenger",
    "window": "looking out of a window",
    "idle": "standing still",
    "spin": "turning round",
    "push": "pushing against something",
    "side": "stepping sideways",
    "stare": "watching him",
    "back": "backing away from him",
    "pass": "walking past him",
}
SCALE, CAPTION = 3, 44  # of the pictures in a ride video, and the height of the caption in pixels


def load(folder):
    """-> the arrays of a clip, and its scene"""
    with np.load(os.path.join(folder, "clip.npz")) as file:
        return {name: file[name] for name in file.files}, clips.read_scene(folder)


def read_pictures(folder):
    return files.read_video(os.path.join(folder, "frames.mkv"))


def folders(root, split):
    """The clips of a split, none if it was not recorded."""
    return record.folders(root, split) if os.path.isdir(os.path.join(root, split)) else []


# ---- the videos and sheets


def count_passengers(scene):
    return sum(person.kind == "passenger" for person in scene.people)


def changes(before, after):
    """What a cut changed, in words."""
    words, man, moved = [], before.man(), after.man()
    if man and moved and (man.x, man.z, man.seat) != (moved.x, moved.z, moved.seat):
        words.append(f"he moved to bay {world.bay_of(moved.x) + 1}")
    gone = count_passengers(before) - count_passengers(after)
    if gone:
        words.append(f"{gone} passenger{'s' * (gone > 1)} gone")
    if before.doors != after.doors:
        words.append("a door changed")
    return ", ".join(words) or "nothing"


def with_caption(picture, above, below):
    height, width = picture.shape[0] * SCALE, picture.shape[1] * SCALE
    image = Image.new("RGB", (width, height + CAPTION), (0, 0, 0))
    image.paste(Image.fromarray(picture).resize((width, height), Image.BICUBIC), (0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((10, height + 5), above, fill=(230, 230, 230))
    draw.text((10, height + 23), below, fill=(150, 170, 200))
    return np.asarray(image)


def where_is_he(clip, scene, number):
    """In words, for one picture."""
    man = scene.man()
    if not man:
        return "he is not in this coach"
    x, z = clip["pose"][number, :2]
    distance = math.hypot(man.x - x, man.z - z)
    in_view = clip["threat"][number, 0].sum() > 0
    return f"he is {distance:.1f} m away, {'in' if in_view else 'out of'} view"


def ride_video(ride, path):
    """ride: the folders of its clips"""
    video, before = None, None
    for folder in ride:
        clip, scene = load(folder)
        fps = int(clip["fps"])
        below = f"coach: {scene.mix}"
        if before:
            below += f"   |   changed in the dark: {changes(before, scene)}"
        for number, picture in enumerate(read_pictures(folder)):
            doing = DOING.get(str(clip["doing"][clip["tick"][number]]), "")
            where = where_is_he(clip, scene, number)
            above = f"{os.path.basename(folder)}   {doing}   |   {where}"
            image = with_caption(picture, above, below)
            video = video or files.Video(path, image.shape[:2], fps)
            video.add(image)
        for _ in range(int(fps * 0.8)):  # the cut, about as the game shows it
            video.add(np.zeros_like(image))
        before = scene
    video.close()


def sheet(some, path, columns=6):
    """One picture from the middle of each clip."""
    pictures = []
    for folder in some:
        clip = read_pictures(folder)
        pictures.append(clip[len(clip) // 2])
    full_rows = len(pictures) // columns
    rows = [
        np.concatenate(pictures[row * columns : (row + 1) * columns], 1) for row in range(full_rows)
    ]
    Image.fromarray(np.concatenate(rows, 0)).save(path)


# ---- the report


class Totals:
    """Counts of pictures, unless it says otherwise, over the clips of one split."""

    def __init__(self):
        self.clips = 0
        self.pictures = 0
        self.lookalike_clips = 0
        self.rides = collections.Counter()  # of each kind of coach
        self.doing = collections.Counter()
        self.moving = 0
        self.largest_moves = []  # of each clip
        self.with_him = 0  # in the coach
        self.standing = 0
        self.close = 0  # within 3 m
        self.visible = 0
        self.plain = 0  # visible, and standing or within 2 m

    def add(self, folder, clip, scene):
        count = len(clip["pose"])
        self.clips += 1
        self.pictures += count
        self.rides[scene.mix] += folder.endswith("-0")  # once for each ride
        self.doing.update(clip["doing"][clip["tick"]].tolist())
        moves = np.abs(clip["move"])
        self.moving += int((moves[:, :2].sum(1) > 1e-3).sum())
        self.largest_moves.append(moves.max(0))
        self.lookalike_clips += any(person.kind == "lookalike" for person in scene.people)
        man = scene.man()
        if man:
            distance = np.hypot(clip["pose"][:, 0] - man.x, clip["pose"][:, 1] - man.z)
            visible = clip["pixels"][:, render.KIND["man"]] > 60
            self.with_him += count
            self.standing += count * man.standing
            self.close += int((distance < 3).sum())
            self.visible += int(visible.sum())
            self.plain += int((visible & ((distance < 2) | man.standing)).sum())

    def lines(self, split, fps):
        rides, pictures = sum(self.rides.values()), self.pictures
        with_him = max(self.with_him, 1)
        mixes = [
            f"{mix} {count / rides:.0%} (planned {world.MIX[mix]:.0%})"
            for mix, count in self.rides.most_common()
        ]
        doing = [f"{name} {count / pictures:.0%}" for name, count in self.doing.most_common()]
        forward, sideways, turn, tilt = np.max(self.largest_moves, 0)
        return [
            f"{split}: {self.clips} clips from {rides} rides, {pictures:,} pictures "
            f"at {fps} a second = {pictures / fps / 3600:.2f} hours",
            "  kind of coach, by ride: " + ", ".join(mixes),
            f"  he is in the coach in {self.with_him / pictures:.0%} of pictures (planned 80%), "
            f"standing in {self.standing / with_him:.0%} of those (planned 40%), "
            f"within 3 m in {self.close / with_him:.0%} (planned 30%)",
            f"  he is really visible in {self.visible / pictures:.0%} of all pictures; "
            f"standing or within 2 m and visible in {self.plain / pictures:.0%} (planned 10%)",
            f"  clips with a lookalike: {self.lookalike_clips / self.clips:.0%} (planned 25%)   "
            f"pictures with the player moving: {self.moving / pictures:.0%}",
            "  what the player does: " + ", ".join(doing),
            f"  largest movement between two pictures: forward {forward:.3f} m, "
            f"sideways {sideways:.3f} m, turn {turn:.2f} rad, tilt {tilt:.2f} rad",
            "",
        ]


def read_back(folder):
    """Reads the videos of a clip in full.
    -> folder, whether they are complete, brightness, share of black pictures"""
    pictures = read_pictures(folder)
    views = files.read_video(os.path.join(folder, "views.mkv"))
    clip, _ = load(folder)
    complete = len(pictures) == len(clip["pose"]) and len(views) == len(clip["view_pose"])
    black = pictures.reshape(len(pictures), -1)[::5].mean(1) < 8
    return folder, complete, pictures[::15].mean(), float(black.mean())


def report(root):
    lines, problems = [], []
    for split in record.SPLITS:
        totals = Totals()
        for folder in folders(root, split):
            clip, scene = load(folder)
            for name in ("move", "threat", "fan", "pixels"):
                if len(clip[name]) != len(clip["pose"]) or not np.isfinite(clip[name]).all():
                    problems.append(f"{folder}: {name}")
            totals.add(folder, clip, scene)
        if totals.clips:
            lines += totals.lines(split, int(clip["fps"]))

    everything = [folder for split in record.SPLITS for folder in folders(root, split)]
    some = np.random.default_rng(0).permutation(len(everything))[:60]
    with ThreadPoolExecutor(4) as pool:
        checked = list(pool.map(read_back, [everything[i] for i in some]))
    problems += [f"{folder}: video length" for folder, complete, _, _ in checked if not complete]
    problems += [f"{folder}: black pictures" for folder, _, _, black in checked if black > 0]
    bright = [brightness for _, _, brightness, _ in checked]
    lines += [
        f"{len(checked)} clips read back in full: average brightness {np.mean(bright):.0f} of 255 "
        f"(from {min(bright):.0f} to {max(bright):.0f})",
        f"problems: {len(problems)}",
        *problems[:20],
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="review")
    parser.add_argument("--rides", type=int, default=6, help="how many to make videos of")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    text = report(args.data)
    print(text)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as file:
        file.write(text + "\n")

    training = folders(args.data, "train")
    rides = collections.defaultdict(list)
    for folder in training:
        rides[os.path.basename(folder)[:-2]].append(folder)
    # one ride of each kind of coach, with him in it
    examples = {}
    for ride, ride_folders in rides.items():
        scene = clips.read_scene(ride_folders[0])
        if scene.man() and scene.seated_view < 0:
            examples.setdefault(scene.mix, ride)
    with ThreadPoolExecutor(3) as pool:
        videos = [
            pool.submit(ride_video, rides[ride], os.path.join(args.out, f"ride-{ride}-{mix}.mp4"))
            for mix, ride in list(examples.items())[: args.rides]
        ]
    for video in videos:
        video.result()  # raises what went wrong
    for i in range(2):
        some = np.random.default_rng(i).permutation(len(training))[:36]
        sheet([training[j] for j in some], os.path.join(args.out, f"sheet-{i}.png"))


if __name__ == "__main__":
    main()
