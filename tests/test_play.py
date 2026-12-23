"""The coach without rules, and how the mouse turns the head."""

import numpy as np

from lastlocal import driver, world
from lastlocal.coach import DOWN, FPS, MAX_TILT, MAX_TURN, UP, Coach, Head


def test_things_change_only_in_the_dark_and_nobody_stands_in_the_player():
    for seed in range(1, 9):
        coach, changes = Coach(seed), 0
        rng = np.random.default_rng(seed)
        for _ in range(60 * FPS):
            before = coach.scene
            forward, right = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
            coach.step(forward, right, float(rng.normal()) * 0.1, 0.0)
            if coach.scene is not before:
                assert coach.changed
                assert coach.light() == 0
                changes += 1
            assert not world.blocked(coach.scene, coach.body.x, coach.body.z)
        assert coach.cuts == changes
        assert 3 <= changes <= 7


def test_the_network_is_told_what_really_moved():
    coach = Coach(3)
    body = coach.body
    # against the end wall: the key is down, but nothing moves
    body.x, body.z, body.yaw = -world.END_X, 0.0, np.pi
    for _ in range(5):
        moved = coach.step(1, 0, 0.0, 0.0)
    assert abs(moved[0]) < 1e-6
    yaw = body.yaw
    moved = coach.step(0, 0, 0.1, 0.0)
    assert abs(moved[2] - 0.1) < 1e-6
    assert abs(body.yaw - yaw - 0.1) < 1e-6


def test_a_picture_takes_a_whole_number_of_ticks():
    assert driver.TICKS % FPS == 0


def test_lights_fail_on_request():
    coach, light = Coach(5), []
    coach.fail()
    for _ in range(3 * FPS):
        coach.step(0, 0, 0.0, 0.0)
        light.append(coach.light())
    assert min(light) == 0
    assert light[-1] == 1
    assert coach.cuts == 1


def test_the_head_follows_the_mouse_within_what_the_footage_shows():
    head, yaw, pitch = Head(), 0.0, 0.0
    # one quick flick of 0.5 radians, and a pull upwards
    for i in range(60):
        turned, tilted = head.follow(0.25 if i < 2 else 0.0, 0.3 if i < 4 else 0.0, pitch)
        yaw += turned
        pitch += tilted
        assert abs(turned) <= MAX_TURN / FPS + 1e-9
        assert abs(tilted) <= MAX_TILT / FPS + 1e-9
    # it gets there, and no further up than the footage
    assert abs(yaw - 0.5) < 1e-3
    assert abs(pitch - UP) < 1e-3

    for _ in range(100):
        pitch += head.follow(5.0, -1.0, pitch)[1]
    assert abs(pitch - DOWN) < 1e-3
    # a wild swipe soon ends
    assert sum(head.follow(0, 0, pitch)[0] for _ in range(100)) < 1.0
