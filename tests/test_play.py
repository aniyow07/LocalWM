import numpy as np

from lastlocal import driver as D
from lastlocal import play as P
from lastlocal import world as W
from lastlocal.play import FPS, Coach


def test_things_change_only_in_the_dark_and_nobody_stands_in_the_player():
    for seed in range(1, 9):
        c, dark = Coach(seed), 0
        rng = np.random.default_rng(seed)
        for _ in range(60 * FPS):
            before = c.scene
            c.step(int(rng.integers(-1, 2)), int(rng.integers(-1, 2)), float(rng.normal()) * .1, 0.0)
            if c.scene is not before:
                assert c.changed and c.light() == 0
                dark += 1
            assert not W.blocked(c.scene, c.body.x, c.body.z)
        assert c.cuts == dark and 3 <= dark <= 7


def test_the_network_is_told_what_really_moved():
    c = Coach(3)
    c.body.x, c.body.z, c.body.yaw = -W.END_X, 0.0, np.pi       # against the end wall: the key is down, nothing moves
    moved = [c.step(1, 0, 0.0, 0.0) for _ in range(5)]
    assert abs(moved[-1][0]) < 1e-6
    y = c.body.yaw
    m = c.step(0, 0, .1, 0.0)
    assert abs(m[2] - .1) < 1e-6 and abs(c.body.yaw - y - .1) < 1e-6 and D.TICKS % FPS == 0


def test_lights_fail_on_request():
    c = Coach(5)
    c.fail()
    seen = []
    for _ in range(3 * FPS):
        c.step(0, 0, 0.0, 0.0); seen.append(c.light())
    assert min(seen) == 0 and seen[-1] == 1 and c.cuts == 1


def test_the_head_follows_the_mouse_within_what_the_footage_shows():
    h, yaw, pitch, last = P.Head(), 0.0, 0.0, 0.0
    for i in range(60):                                                 # one quick flick of 0.5 radians and a pull upwards
        a, b = h.follow(.25 if i < 2 else 0.0, .3 if i < 4 else 0.0, pitch)
        yaw += a; pitch += b
        assert abs(a) <= P.TURN / P.FPS + 1e-9 and abs(b) <= P.TILT / P.FPS + 1e-9
    assert abs(yaw - .5) < 1e-3 and abs(pitch - P.UP) < 1e-3            # it gets there, and no further up than the footage
    for i in range(100):
        a, b = h.follow(5.0, -1.0, pitch); pitch += b
    assert abs(pitch - P.DOWN) < 1e-3
    left = sum(h.follow(0, 0, pitch)[0] for _ in range(100))
    assert left < 1.0                                                   # a wild swipe soon ends
