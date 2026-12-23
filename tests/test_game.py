"""The rules, tried by scripted players over whole rounds."""

import collections
import math

import film
import numpy as np
import torch

from lastlocal import game, world
from lastlocal.artists import Network
from lastlocal.coach import FPS
from lastlocal.sound import Director

# ---- the players. Each returns the keys forward and right, and how far to turn


def turn_to(coach, x, z):
    body = coach.body
    turn = world.wrap(math.atan2(z - body.z, x - body.x) - body.yaw)
    return max(-0.2, min(0.2, turn))


def keys(coach, x, z):
    """Which keys walk towards a place, whichever way the head points."""
    body = coach.body
    dx = max(-1, min(1, x - body.x))
    dz = max(-1, min(1, 6 * (z - body.z)))
    forward = math.cos(body.yaw) * dx + math.sin(body.yaw) * dz
    right = -math.sin(body.yaw) * dx + math.cos(body.yaw) * dz
    length = math.hypot(forward, right) + 0.1

    def key(part):
        return int(math.copysign(abs(part) / length > 0.38, part))

    return key(forward), key(right)


def careless(coach):
    """Never looks at him: turns away whenever he is in view."""
    return 0, 0, 0.2 if coach.seen() else 0.0


def stares(coach):
    man = coach.scene.man()
    return 0, 0, turn_to(coach, man.x, man.z) if man else 0.0


def runs(coach):
    """Always walks away from him, without looking."""
    man, x = coach.scene.man(), coach.body.x
    away = -1 if man and man.x > x else 1
    return 1, 0, turn_to(coach, x + away, 0)


def plays(coach):
    """Knows the rules: watches him, stands in the doorway, backs off, walks past him at the end."""
    man, body = coach.scene.man(), coach.body
    if man is None:
        return 0, 0, 0.0
    door, look = game.door_x(coach.door), turn_to(coach, man.x, man.z)
    if coach.stage == 3:
        if abs(body.x - door) > 0.25:  # straight on: the way past him opens by itself
            return *keys(coach, door, body.z), turn_to(coach, door, 0)
        return *keys(coach, body.x, 2.0), 0.0
    if coach.stage == 1 and coach.clock > game.DOORWAY and not coach.in_doorway():
        return *keys(coach, door, body.z), look
    if coach.stage == 2 and coach.bays_apart() <= 1 and abs(body.x) < 8:
        return *keys(coach, body.x - math.copysign(1, man.x - body.x), 0), look
    return 0, 0, look


def ride(seed, player, again=False, seconds=260, each=None):
    """Plays a round to its end. each(coach, moved) is called after every picture."""
    coach = game.Round(seed, again)
    for _ in range(seconds * FPS):
        forward, right, turn = player(coach)
        moved = coach.step(forward, right, turn, 0.0)
        if each:
            each(coach, moved)
        if coach.over:
            break
    return coach


# ---- how rounds end


def test_a_careless_player_loses_in_stage_two():
    for seed in range(1, 21):
        coach = ride(seed, careless)
        assert (coach.over, coach.why) == ("lost", "missed"), seed
        assert 100 < coach.clock < 150, seed


def test_only_staring_loses_too():
    for seed in range(1, 21):
        coach = ride(seed, stares)
        assert (coach.over, coach.why) == ("lost", "waited"), seed
        assert coach.clock > 100, seed


def test_running_away_without_looking_does_not_save_you():
    ends = [ride(seed, runs).over for seed in range(1, 21)]
    assert ends.count("lost") >= 18, ends


def test_who_knows_the_rules_gets_out():
    for seed in range(1, 31):
        coach = ride(seed, plays)
        assert coach.over == "won", seed
        assert coach.clock < 180, seed


def test_the_films_end_as_they_should():
    assert film.ride(2, "win").over == "won"
    assert film.ride(2, "lose").over == "lost"


# ---- what happens on the way


class Fairness:
    """Watches a round: he moves only in the dark, and takes you only after he stood beside you in
    the light."""

    def __init__(self):
        self.place = None  # where he was, if the lights were on
        self.beside = 0  # for how many lit pictures he has been within reach

    def __call__(self, coach, moved):
        man, body = coach.scene.man(), coach.body
        if coach.light() > 0 and not coach.over:
            assert self.place in (None, (man.x, man.z)), "he moved in the light"
        self.place = (man.x, man.z) if coach.light() > 0 else None
        if coach.light() == 1 and not coach.over:
            near = math.hypot(man.x - body.x, man.z - body.z) < game.REACH
            self.beside = self.beside + 1 if near else 0
        if coach.over == "lost":
            assert self.beside >= game.NOTICE * FPS - 1
            assert coach.stage > 1
        if not coach.over:
            assert not world.blocked(coach.scene, body.x, body.z)
        assert coach.warning() == 0 or coach.kind in game.HIS_CUTS


def test_he_is_fair():
    for seed in range(1, 13):
        for player in (careless, stares, plays):
            ride(seed, player, each=Fairness())


def test_the_running_order_happens():
    kinds, doors = [], []

    def each(coach, moved):
        if not kinds or kinds[-1] != coach.kind:
            kinds.append(coach.kind)
        doors.append(tuple(coach.scene.doors))

    coach = ride(3, plays, each=each)
    order = [kind for kind in kinds if kind in ("stop", "go", "alone", "exit")]
    assert order == ["stop", "go", "alone", "exit"]
    assert 1.0 not in doors[0]
    assert any(1.0 in pair for pair in doors)
    assert coach.over == "won"
    assert all(person.kind == "man" for person in coach.scene.people)


def test_after_a_loss_his_face_is_shown_and_the_round_starts_again():
    coach, shown = ride(1, careless), []
    for _ in range(10 * FPS):
        coach.step(1, 0, 0.1, 0.0)
        shown.append((coach.light(), coach.display()))
    assert sum(light > 0 for light, _ in shown) in range(6, 10)
    assert shown[-1][1].startswith("THANK YOU")
    assert coach.ready() == (True, True)
    man, body = coach.scene.man(), coach.body
    assert abs(math.hypot(man.x - body.x, man.z - body.z) - game.FACE) < 0.02
    assert coach.seen()

    again = ride(2, careless, again=True)
    assert again.over == "lost"
    assert again.clock > 100


def test_after_winning_you_sit_in_his_seat():
    for seed in range(1, 13):
        coach = ride(seed, plays)
        for _ in range(16 * FPS):
            coach.step(1, 0, 0.0, 0.0)
        assert coach.scene.seated_view >= 0
        assert coach.scene.man() is None
        assert coach.eye < 1.3
        assert coach.ready() == (True, False)


# ---- what goes with it


class Listener:
    """Asks the director of the sounds for every picture, and counts what starts."""

    def __init__(self):
        self.director, self.count, self.log = Director(), collections.Counter(), []
        self.failures, self.failing = 0, False  # of the lights, in cuts

    def __call__(self, coach, moved):
        volumes, starts = self.director.picture(coach, moved, 1 / FPS)
        assert all(0 <= volume <= 1 for volume in volumes.values())
        failing = coach.kind in game.HIS_CUTS and coach.phase >= coach.fails_at
        self.failures += failing and not self.failing
        self.failing = failing
        for name, left, right in starts:
            assert 0 <= left <= 1
            assert 0 <= right <= 1
            self.count[name] += 1
            self.log.append((coach.clock + coach.since_end, name))


def listen(player):
    """A round and 12 seconds more. -> the finished round, the Listener"""
    listener = Listener()
    coach = ride(4, player, each=listener)
    for _ in range(12 * FPS):
        listener(coach, coach.step(0, 0, 0.0, 0.0))
    return coach, listener


def test_the_sounds_follow_a_lost_round():
    coach, listener = listen(careless)
    assert coach.over == "lost"
    assert listener.count["boom"] == listener.failures + 1  # once more when he takes you
    assert listener.count["sting"]
    assert listener.log[-1][1] in ("drip", "breath", "heart", "groan")


def test_the_sounds_follow_a_won_round():
    coach, listener = listen(plays)
    assert coach.over == "won"
    assert listener.count["boom"] == listener.failures
    # with him gone, the dripping comes from you
    late = [name for when, name in listener.log if when > coach.clock + 6]
    assert late.count("drip") > 2


class Pretend:
    """Stands in for the renderer, the autoencoder and the dream, and counts the pictures drawn."""

    def __init__(self):
        self.drawn, self.picture = 0, torch.zeros(144, 256, 3, dtype=torch.uint8)

    def set_scene(self, scene, seed):
        pass

    def draw(self, *args, **options):
        self.drawn += 1
        return np.zeros((144, 256, 3), np.uint8), None

    def encode(self, pictures):
        return torch.zeros(len(pictures), 32, 9, 16)

    def reset(self, references, poses, **options):
        assert len(references) == len(poses) == 8

    def show(self, latent, signals, threat, pose):
        pass


def test_a_blink_keeps_the_reference_views():
    """Drawing them again would take longer than a blink is dark."""
    network = Network.__new__(Network)
    network.renderer, network.autoencoder, network.dream = Pretend(), Pretend(), Pretend()
    network.known = network.references = None
    network.reference_poses, network.fresh = np.zeros((8, 5)), 1
    coach, drawn = game.Round(3), collections.defaultdict(list)
    for _ in range(40 * FPS):
        moved, before = coach.step(0, 0, 0.0, 0.0), network.renderer.drawn
        network.frame(coach, moved)
        if coach.changed:
            kind = coach.kind if coach.cuts else "start"
            drawn[kind].append(network.renderer.drawn - before)
    assert drawn["start"] == [9]
    assert drawn["blink"] == [1, 1]
    assert set(drawn["cut"]) <= {1, 9}  # a cut may leave everything as it was
