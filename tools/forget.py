"""The forgetting test: look at somebody, look away, look back, and log what changed.

  python tools/forget.py --model runs/wm3 --ae runs/ae_c --out runs/forget

The looks away last 1, 3 and 5 seconds. The player stands still and the lights stay on, so nothing
in the coach really changes. Each look is made with and without recalled views. OUT/log.jsonl has
every look. OUT/looks-1s.png and so on show each: before, on looking back, half a second later, the
truth. "On looking back" is the first picture after the turn, before the network has had time to
settle.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lastlocal import render  # noqa: E402
from lastlocal.artists import Network, draw  # noqa: E402
from lastlocal.coach import FPS, Coach  # noqa: E402
from lastlocal.model import RECALL  # noqa: E402
from lastlocal.scores import db  # noqa: E402

PEOPLE = [render.KIND[kind] for kind in ("man", "passenger", "lookalike")]
AWAY_BY = 2.4  # radians: far enough that nothing of the first view stays in sight
SWING = 8  # pictures that a turn takes


def find_somebody(number):
    """A coach with the player near somebody, him for every even number. -> coach, that person"""
    for seed in range(number * 1000, number * 1000 + 1000):
        coach = Coach(seed)
        body = coach.body
        near = [
            person
            for person in coach.scene.people
            if 1.5 < math.hypot(person.x - body.x, person.z - body.z) < 3.5
        ]
        if number % 2 == 0:
            near = [person for person in near if person.kind == "man"]
        if near:
            return coach, near[0]
    raise SystemExit("nobody to look at")


def turns(number, away):
    """How far to turn in each picture. -> that, and the numbers of the pictures to compare"""

    def stand(seconds):
        return [0.0] * int(seconds * FPS)

    swing = [(-1) ** number * AWAY_BY / SWING] * SWING
    swing_back = [-turn for turn in swing]
    moves = stand(2) + swing + stand(away - SWING / FPS) + swing_back + stand(1)
    end = len(moves) - 1
    return moves, {"before": 2 * FPS - 1, "back": end - FPS, "later": end - FPS // 2}


def look_away(network, renderer, number, away, recall):
    """One look.
    -> its scores and its pictures side by side, or None if too little of anybody is in view"""
    coach, person = find_somebody(number)
    coach.fails_at = 1e9  # the lights stay on
    body = coach.body
    body.yaw, body.pitch = math.atan2(person.z - body.z, person.x - body.x), -0.05
    network.dream.recall = recall
    renderer.set_scene(coach.scene, coach.cuts)

    moves, compared = turns(number, away)
    drawn, real, kinds = {}, {}, None
    for i, turn in enumerate(moves):
        moved = coach.step(0, 0, turn, 0.0)
        picture = network.frame(coach, moved)
        for moment, when in compared.items():
            if i == when:
                drawn[moment] = np.array(picture)
                real[moment], kinds = draw(renderer, coach)

    people = np.isin(kinds, PEOPLE)
    if people.sum() < 60:
        return None
    entry = {
        "seed": number,
        "looks at": "him" if person.kind == "man" else "a passenger",
        "away": away,
        "recalled views": recall,
        "people's share of the picture": round(float(people.mean()), 3),
    }
    before = drawn["before"]
    for moment in ("back", "later"):
        entry[moment] = compare(drawn[moment], before, real[moment], people)
    entry["before, right, dB"] = round(db(before, real["before"]), 1)
    entry["before, people right, dB"] = round(db(before, real["before"], people), 1)
    entry["what really changed (fans, rain), dB"] = round(db(real["back"], real["before"]), 1)
    pictures = before, drawn["back"], drawn["later"], real["later"]
    return entry, np.concatenate(pictures, 1)


def compare(now, before, real, people):
    """people: the pixels that show people"""

    def colour(picture):
        return np.sqrt(picture[people] / 255.0).mean(0)

    return {
        "same as before, dB": round(db(now, before), 1),
        "people same as before, dB": round(db(now, before, people), 1),
        "right, dB": round(db(now, real), 1),
        "people right, dB": round(db(now, real, people), 1),
        "people's colour moved by": round(float(np.abs(colour(now) - colour(before)).max()), 3),
    }


def print_table(entries):
    """The means over all looks with the same time and the same number of recalled views."""
    print(
        "recalled  away  looks | on looking back: as before, people as before, people right | "
        "half a second later: the same | people right before"
    )
    columns = "same as before, dB", "people same as before, dB", "people right, dB"
    for recall in sorted({entry["recalled views"] for entry in entries}, reverse=True):
        for away in sorted({entry["away"] for entry in entries}):
            same = [e for e in entries if (e["recalled views"], e["away"]) == (recall, away)]
            if not same:
                continue
            cells = []
            for moment in ("back", "later"):
                means = (np.mean([entry[moment][column] for entry in same]) for column in columns)
                cells.append(" ".join(f"{mean:5.1f}" for mean in means))
            before = np.mean([entry["before, people right, dB"] for entry in same])
            print(
                f"{recall:8} {away:5.0f}s {len(same):6} | {cells[0]} | {cells[1]} | {before:5.1f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ae", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--looks", type=int, default=10, help="coaches")
    parser.add_argument("--away", default="1,3,5", help="seconds")
    parser.add_argument("--recall", default=f"{RECALL},0", help="numbers of recalled views")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    network, renderer = Network(args.model, args.ae), render.Renderer()
    entries, sheets = [], {}  # sheets: for each time away the pictures of its looks
    with open(os.path.join(args.out, "log.jsonl"), "w") as log:
        for recall in map(int, args.recall.split(",")):
            for away in map(float, args.away.split(",")):
                for number in range(1, args.looks + 1):
                    result = look_away(network, renderer, number, away, recall)
                    if result is None:
                        continue
                    entry, pictures = result
                    entries.append(entry)
                    log.write(json.dumps(entry) + "\n")
                    log.flush()
                    if recall:
                        sheets.setdefault(away, []).append(pictures)
    for away, looks in sheets.items():
        image = Image.fromarray(np.concatenate(looks))
        image.save(os.path.join(args.out, f"looks-{away:.0f}s.png"))
    print_table(entries)


if __name__ == "__main__":
    main()
