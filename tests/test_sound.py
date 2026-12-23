"""The sounds, and when they are heard."""

import collections
import math

import numpy as np

from lastlocal import sound, synth
from lastlocal.coach import FPS, Coach
from lastlocal.sound import Director


def loudest(samples):
    return np.abs(samples.astype(int)).max()


def test_loops_have_no_seam_and_nothing_clips():
    loops, single = synth.make()
    for name, loop in loops.items():
        # going round is no bigger a step than those inside
        largest_step = np.abs(np.diff(loop.astype(int), axis=0)).max()
        assert np.abs(loop[0].astype(int) - loop[-1]).max() <= largest_step, name
        assert loop.dtype == np.int16, name
        assert loudest(loop) < 32767, name
        assert loop.std() > 500, name
    for name, versions in single.items():
        for samples in versions:
            assert loudest(samples[0]) < 3000, name
            assert loudest(samples[-1]) < 1500, name


def test_what_is_heard_follows_the_game():
    coach, director = Coach(3), Director()
    coach.fails_at = 6.0
    count, metres = collections.Counter(), 0.0
    for _ in range(12 * FPS):
        moved = coach.step(1, 0, 0, 0)
        metres += math.hypot(moved[0], moved[1])
        volumes, starts = director.picture(coach, moved, 1 / FPS)
        for name, left, right in starts:
            count[name] += 1
            assert 0 <= left <= 1
            assert 0 <= right <= 1
        if coach.light() == 0:
            assert volumes["lamps"] == 0
            assert volumes["rain"] < sound.LOUDNESS["rain"]  # the train goes far away in the dark
    assert count["fail"] == count["back"] == count["boom"] == count["swell"] == 1
    assert abs(count["step"] - metres / sound.STEP) < 1.01
    assert 5 < count["drip"] < 18


def test_he_is_heard_where_he_is():
    coach = Coach(3)
    coach.body.x, coach.body.z, coach.body.yaw = 0.0, 0.0, 0.0
    left, right = sound.heard(coach, 1.0, 1.0)  # +z is to the right when looking along +x
    assert right > 1.5 * left
    assert np.allclose(sound.heard(coach, 1.0, -1.0), (right, left))
    assert sum(sound.heard(coach, 6.0, 0.0)) < 0.2 * sum(sound.heard(coach, 1.0, 0.0))


def stay_near_him(coach, metres, seconds):
    """Keeps him so far from you while the time passes. -> what is heard in every picture"""
    director, man = Director(), coach.scene.man()
    for _ in range(seconds * FPS):
        coach.phase += 1 / FPS
        man.x, man.z = coach.body.x + metres, coach.body.z
        yield director.picture(coach, np.zeros(4), 1 / FPS)


def test_the_score_follows_him():
    def after(metres):
        coach, names = Coach(3), set()
        coach.fails_at = 1e9
        pictures = list(stay_near_him(coach, metres, 6))
        for _, starts in pictures:
            names |= {name for name, *_ in starts}
        last_volumes, _ = pictures[-1]
        return last_volumes, names

    (close, heard_close), (away, heard_away) = after(1.3), after(9.0)
    assert close["strings"] > 0.4
    assert away["strings"] == 0
    assert close["drone"] > away["drone"] > 0
    assert {"heart", "breath"} <= heard_close
    assert not {"heart", "breath", "sting"} & heard_away


def test_the_strings_hit_only_if_he_is_close_when_the_light_returns():
    for metres, hits in ((1.5, 1), (8.0, 0)):
        coach = Coach(3)
        coach.fails_at = 1.0
        heard = stay_near_him(coach, metres, 5)
        names = [name for _, starts in heard for name, *_ in starts]
        assert names.count("sting") == hits


def test_kept_sounds_are_the_same(tmp_path):
    (loops, single), (loops_again, single_again) = synth.load(tmp_path), synth.load(tmp_path)
    assert len(list(tmp_path.iterdir())) == 1
    assert loops.keys() == loops_again.keys()
    assert single.keys() == single_again.keys()
    assert all((loops[name] == loops_again[name]).all() for name in loops)
    for name, versions in single.items():
        assert len(versions) == len(single_again[name])
        assert all((a == b).all() for a, b in zip(versions, single_again[name]))
