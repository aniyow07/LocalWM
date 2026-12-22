import math

import numpy as np
import pytest

from lastlocal import driver as D
from lastlocal import record as REC
from lastlocal import render as R
from lastlocal import world as W


@pytest.fixture(scope="module")
def rides():
    return [REC.simulate(s) for s in range(40)]


@pytest.fixture(scope="module")
def rend():
    return R.Renderer()


def test_same_seed_same_ride():
    a, b = REC.simulate(3), REC.simulate(3)
    for x, y in zip(a, b):
        assert x["scene"] == y["scene"] and np.array_equal(x["log"]["state"], y["log"]["state"])


def test_same_state_same_picture(rend):
    sc = REC.simulate(5)[0]["scene"]
    rend.scene(sc, 5); a = rend.draw(1, 0, .3, 0, 2, 9)[0]
    rend.scene(REC.simulate(6)[0]["scene"], 6); rend.draw(0, 0, 0, 0, 0, 0)
    rend.scene(sc, 5); assert np.array_equal(a, rend.draw(1, 0, .3, 0, 2, 9)[0])


def test_player_stays_where_a_player_can_be(rides):
    for ride in rides:
        for c in ride:
            if c["scene"].seated_view < 0:
                for x, z in c["log"]["state"][::5, :2]:
                    assert W.walkable(x, z)
                    assert all(math.hypot(p.x - x, p.z - z) > .41 for p in c["scene"].people if p.standing)


def test_movement_adds_up_to_the_path(rides):
    for c in (r[0] for r in rides[:15]):
        s, m = c["log"]["state"], c["log"]["move"]
        x, z, yaw = s[0, 0], s[0, 1], s[0, 2]
        for f, r, t, _ in m[1:]:
            yaw += t; x += math.cos(yaw) * f - math.sin(yaw) * r; z += math.sin(yaw) * f + math.cos(yaw) * r
        assert abs(x - s[-1, 0]) < 1e-6 and abs(z - s[-1, 1]) < 1e-6


def test_pushing_a_bench_is_recorded_as_not_moving():
    sc, b = W.Scene(), D.Body(0.0, 0.0, math.pi / 2)
    for _ in range(60):
        mv = b.step(sc, 1, 0, 0, 0)
    assert abs(mv[0]) < 1e-9 and b.z <= W.AISLE_Z


def test_one_person_a_seat_and_no_bag_under_anyone(rides):
    for ride in rides:
        for c in ride:
            sc = c["scene"]
            seats = [p.seat for p in sc.people if p.seat >= 0]
            assert len(seats) == len(set(seats)) and sc.seated_view not in seats
            assert sum(p.kind == "man" for p in sc.people) <= 1
            for b in (b for b in sc.bags if b.y == .47):
                assert all(math.hypot(W.SEATS[s].x - b.x, W.SEATS[s].z - b.z) > .1 for s in seats)


def test_nobody_stands_inside_someone_else():
    for seed in (73, 146, 150, 165, 312, *range(40)):
        for c in REC.simulate(seed):
            st = [p for p in c["scene"].people if p.standing]
            assert all(math.hypot(a.x - b.x, a.z - b.z) > .45 for i, a in enumerate(st) for b in st[i + 1:])


def test_he_comes_at_most_one_bay_nearer(rides):
    for ride in rides:
        for a, b in zip(ride, ride[1:]):
            m, n = a["scene"].man(), b["scene"].man()
            if m:
                assert n and abs(W.bay_of(n.x) - W.bay_of(m.x)) <= 1


def test_threat_map_covers_where_he_is_drawn(rend):
    seen = hit = 0
    for s in range(60):
        rng = np.random.default_rng(s)
        x = float(rng.uniform(-7, 7))
        sc = W.new_scene(rng, x, "ordinary", True)
        m = sc.man()
        yaw = math.atan2(m.z, m.x - x) + float(rng.uniform(-.4, .4))
        rend.scene(sc, s)
        k = rend.draw(x, 0, yaw, 0, 0, 0)[1] == R.K["man"]
        cells = k.reshape(9, 16, 16, 16).mean((1, 3))
        t = R.threat_map(sc, x, 0, yaw, 0)[0]
        seen += cells.sum(); hit += cells[t > 0].sum()
    assert seen > 20 and hit / seen > .93


def test_threat_map_is_empty_when_he_is_behind_or_absent():
    sc = W.Scene(people=[W.Person("man", x=3.0, z=.36, yaw=math.pi, shirt="white")])
    assert R.threat_map(sc, 0, 0, 0, 0).sum() > 0 and R.threat_map(sc, 0, 0, math.pi, 0).sum() == 0
    assert R.threat_map(W.Scene(), 0, 0, 0, 0).sum() == 0


def test_a_clip_on_disk(tmp_path, rend):
    c = REC.simulate(1, 2)[0]
    n = REC.draw_clip(rend, c["scene"], c["log"], str(tmp_path), 10, 15, views=3)
    v, d = REC.read_video(str(tmp_path / "frames.mkv")), np.load(tmp_path / "clip.npz")
    assert n == 30 == len(v) == len(d["move"]) == len(d["threat"]) and d["threat"].shape[1:] == (3, 9, 16)
    x, z, yaw, pitch, fan, t = c["log"]["state"][d["tick"][7]]
    rend.scene(c["scene"], 10)
    assert np.array_equal(v[7], rend.draw(x, z, yaw, pitch, fan, t, R.EYE)[0])      # nothing lost
    assert np.allclose(d["move"].sum(0), c["log"]["move"][:d["tick"][-1] + 1].sum(0), atol=1e-4)
    assert len(REC.read_video(str(tmp_path / "views.mkv"))) == 11
