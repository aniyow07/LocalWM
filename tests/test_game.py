import math

import numpy as np

from lastlocal import game as G
from lastlocal import sound as S
from lastlocal import world as W
from lastlocal.play import FPS


def turn_to(c, x, z):
    b = c.body
    return max(-.2, min(.2, W.wrap(math.atan2(z - b.z, x - b.x) - b.yaw)))


def keys(c, x, z):
    """Which keys walk towards a place, whichever way the head points."""
    b = c.body
    dx, dz = max(-1, min(1, x - b.x)), max(-1, min(1, 6 * (z - b.z)))
    a, r = math.cos(b.yaw) * dx + math.sin(b.yaw) * dz, -math.sin(b.yaw) * dx + math.cos(b.yaw) * dz
    n = math.hypot(a, r) + .1
    return int(math.copysign(abs(a) / n > .38, a)), int(math.copysign(abs(r) / n > .38, r))


def careless(c):
    """Never looks at him: turns away whenever he is in view."""
    return 0, 0, .2 if c.seen() else 0.0


def stares(c):
    m = c.scene.man()
    return 0, 0, turn_to(c, m.x, m.z) if m else 0.0


def runs(c):
    """Always walks away from him, without looking."""
    m, b = c.scene.man(), c.body
    s = -1 if m and m.x > b.x else 1
    return 1, 0, turn_to(c, b.x + s, 0)


def door_of(c):
    x = W.BAY_X[W.DOOR_BAYS[c.door]]
    return x, c.body


def plays(c):
    """Knows the rules: watches him, stands in the doorway, backs off when he is near, walks past him at the end."""
    m, b = c.scene.man(), c.body
    if m is None:
        return 0, 0, 0.0
    x, look = W.BAY_X[W.DOOR_BAYS[c.door]], turn_to(c, m.x, m.z)
    if c.stage == 3:
        if abs(b.x - x) > .25:
            return *keys(c, x, b.z), turn_to(c, x, 0)                   # straight on: the way past him opens by itself
        return *keys(c, b.x, 2.0), 0.0
    if c.stage == 1 and c.clock > G.DOORWAY and not c.in_doorway():
        return *keys(c, x, b.z), look
    if c.stage == 2 and c.apart() <= 1 and abs(b.x) < 8:
        return *keys(c, b.x - math.copysign(1, m.x - b.x), 0), look
    return 0, 0, look


def ride(seed, player, again=False, seconds=260, each=None):
    c = G.Round(seed, again)
    for i in range(seconds * FPS):
        f, r, t = player(c)
        moved = c.step(f, r, t, 0.0)
        if each:
            each(c, moved)
        if c.over:
            break
    return c


def test_a_careless_player_loses_in_stage_two():
    for seed in range(1, 21):
        c = ride(seed, careless)
        assert c.over == "lost" and c.why == "missed" and 100 < c.clock < 150, (seed, c.over, c.clock)


def test_only_staring_loses_too():
    for seed in range(1, 21):
        c = ride(seed, stares)
        assert c.over == "lost" and c.why == "waited" and c.clock > 100, (seed, c.over, c.clock)


def test_running_away_without_looking_does_not_save_you():
    ends = [ride(seed, runs).over for seed in range(1, 21)]
    assert ends.count("lost") >= 18, ends


def test_who_knows_the_rules_gets_out():
    ends = [(c.over, round(c.clock)) for c in (ride(seed, plays) for seed in range(1, 31))]
    assert all(o == "won" and t < 180 for o, t in ends), ends


def test_he_is_fair():
    """He moves only in the dark, never past the limits, and takes nobody who had not seen him beside them in the light."""
    for seed in range(1, 13):
        for player in (careless, stares, plays):
            seen = {"at": None, "near": 0}

            def each(c, moved):
                m = c.scene.man()
                at = (m.x, m.z)
                if c.light() > 0 and not c.over:
                    assert seen["at"] in (None, at), "he moved in the light"
                seen["at"] = at if c.light() > 0 else None
                if c.light() == 1 and not c.over:
                    seen["near"] = seen["near"] + 1 if math.hypot(m.x - c.body.x, m.z - c.body.z) < G.REACH else 0
                if c.over == "lost":
                    assert seen["near"] >= G.NOTICE * FPS - 1 and c.stage > 1
                if not c.over:
                    assert not W.blocked(c.scene, c.body.x, c.body.z)
                assert c.tell() == 0 or c.kind in ("cut", "alone")
            ride(seed, player, each=each)


def test_the_running_order_happens():
    kinds, doors = [], []

    def each(c, moved):
        if not kinds or kinds[-1] != (c.kind, c.clock - c.phase > 0 and round(c.clock - c.phase)):
            kinds.append((c.kind, round(c.clock - c.phase)))
        doors.append(tuple(c.scene.doors))
    c = ride(3, plays, each=each)
    names = [k for i, (k, _) in enumerate(kinds) if i == 0 or kinds[i - 1][0] != k or abs(kinds[i - 1][1] - kinds[i][1]) > 2]
    assert [k for k in names if k in ("stop", "go", "alone", "exit")] == ["stop", "go", "alone", "exit"]
    assert (1.0 in doors[0]) is False and any(1.0 in d for d in doors) and c.over == "won"
    assert all(p.kind == "man" for p in c.scene.people)


def test_both_endings_and_the_retry():
    lost = ride(1, careless)
    shown = []
    for _ in range(10 * FPS):
        lost.step(1, 0, .1, 0.0)
        shown.append((lost.light(), lost.display()))
    assert sum(l > 0 for l, _ in shown) in range(6, 10) and shown[-1][1].startswith("THANK YOU") and lost.ready() == (True, True)
    m = lost.scene.man()
    assert abs(math.hypot(m.x - lost.body.x, m.z - lost.body.z) - G.FACE) < .02 and lost.seen()
    again = ride(2, careless, again=True)
    assert again.over == "lost" and again.clock > 100
    for seed in range(1, 13):
        won = ride(seed, plays)
        for _ in range(16 * FPS):
            won.step(1, 0, 0.0, 0.0)
        assert won.scene.seated_view >= 0 and won.scene.man() is None and won.eye < 1.3 and won.ready() == (True, False)


def test_the_sounds_follow_the_round():
    for player, over in ((careless, "lost"), (plays, "won")):
        d, n, log, cuts, last = S.Director(), {}, [], [0], [None]

        def each(c, moved):
            vol, play = d.picture(c, moved, 1 / FPS)
            real = c.kind in ("cut", "alone") and c.phase >= c.lit
            cuts[0] += real and not last[0]
            last[0] = real
            assert all(0 <= v <= 1 for v in vol.values()) and all(0 <= v <= 1 for _, *e in play for v in e)
            for k, *_ in play:
                n[k] = n.get(k, 0) + 1
                log.append((round(c.clock + c.end, 1), k))
        c = ride(4, player, each=each)
        for _ in range(12 * FPS):
            each(c, c.step(0, 0, 0.0, 0.0))
        assert c.over == over
        assert n["boom"] == cuts[0] + (over == "lost"), (n, cuts, [x for x in log if x[1] in ("boom", "fail", "back")])
        if over == "lost":
            assert log[-1][1] in ("drip", "breath", "heart", "groan") and ("sting" in n)
        else:
            assert [k for t, k in log if t > c.clock + 6].count("drip") > 2      # with him gone, it comes from you


def test_a_blink_keeps_the_reference_views():
    """Drawing them again would take longer than a blink is dark."""
    import torch

    from lastlocal.play import Network

    class Fake:
        def __init__(self):
            self.drawn, self.pic = 0, torch.zeros(144, 256, 3, dtype=torch.uint8)

        def scene(self, *a): pass
        def draw(self, *a, **k):
            self.drawn += 1
            return np.zeros((144, 256, 3), np.uint8), None
        def encode(self, pics): return torch.zeros(len(pics), 32, 9, 16)
        def reset(self, refs, poses, **k): assert len(refs) == len(poses) == 8
        def show(self, *a): pass

    n = Network.__new__(Network)
    n.rend, n.ae, n.dream, n.known, n.refs = Fake(), Fake(), Fake(), None, None
    c, count = G.Round(3), {}
    for _ in range(40 * FPS):
        moved, before = c.step(0, 0, 0.0, 0.0), n.rend.drawn
        n.frame(c, moved)
        if c.changed:
            count.setdefault(c.kind if c.cuts else "start", []).append(n.rend.drawn - before)
    assert count["start"] == [9] and count["blink"] == [1, 1] and set(count["cut"]) <= {1, 9}, count        # a cut may leave everything as it was


def test_the_films_end_as_they_should():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import film
    assert film.ride(2, "win").over == "won" and film.ride(2, "lose").over == "lost"
