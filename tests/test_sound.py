import math

import numpy as np

from lastlocal import play as P
from lastlocal import sound as S
from lastlocal import world as W


def test_loops_have_no_seam_and_nothing_clips():
    loops, single = S.make()
    for k, x in loops.items():
        jump = np.abs(np.diff(x.astype(int), axis=0)).max()
        assert np.abs(x[0].astype(int) - x[-1]).max() <= jump, k         # going round is no bigger a step than inside
        assert x.dtype == np.int16 and np.abs(x.astype(int)).max() < 32767 and x.std() > 500, k
    for k, v in single.items():
        assert all(np.abs(x[0].astype(int)).max() < 3000 and np.abs(x[-1].astype(int)).max() < 1500 for x in v), k


def test_what_is_heard_follows_the_game():
    c, d, n, metres = P.Coach(3), S.Director(), {}, 0.0
    c.lit = 6.0
    for i in range(12 * P.FPS):
        m = c.step(1, 0, 0, 0)
        metres += math.hypot(m[0], m[1])
        vol, play = d.picture(c, m, 1 / P.FPS)
        for k, l, r in play:
            n[k] = n.get(k, 0) + 1
            assert 0 <= l <= 1 and 0 <= r <= 1
        if c.light() == 0:
            assert vol["lamps"] == 0 and vol["rain"] < S.LOUD["rain"]          # the train goes far away in the dark
    assert n["fail"] == n["back"] == n["boom"] == n["swell"] == 1 and abs(n["step"] - metres / S.STEP) < 1.01 and 5 < n["drip"] < 18


def test_he_is_heard_where_he_is():
    c = P.Coach(3)
    c.body.x, c.body.z, c.body.yaw = 0.0, 0.0, 0.0
    l, r = S.heard(c, 1.0, 1.0)                                         # +z is to the right when looking along +x
    assert r > 1.5 * l and np.allclose(S.heard(c, 1.0, -1.0), (r, l))
    assert sum(S.heard(c, 6.0, 0.0)) < .2 * sum(S.heard(c, 1.0, 0.0))


def test_the_score_follows_him():
    def after(metres, seconds=6):
        c, d = P.Coach(3), S.Director()
        c.lit = 1e9
        man, kinds = c.scene.man(), set()
        for _ in range(seconds * P.FPS):
            c.phase += 1 / P.FPS
            man.x, man.z = c.body.x + metres, c.body.z
            vol, play = d.picture(c, np.zeros(4), 1 / P.FPS)
            kinds |= {k for k, *_ in play}
        return vol, kinds
    (close, a), (away, b) = after(1.3), after(9.0)
    assert close["strings"] > .4 and away["strings"] == 0 and close["drone"] > away["drone"] > 0
    assert {"heart", "breath"} <= a and not {"heart", "breath", "sting"} & b


def test_the_strings_hit_only_if_he_is_close_when_the_light_returns():
    for metres, hits in ((1.5, 1), (8.0, 0)):
        c, d, n = P.Coach(3), S.Director(), 0
        c.lit, man = 1.0, c.scene.man()
        for _ in range(5 * P.FPS):
            c.phase += 1 / P.FPS
            man.x, man.z = c.body.x + metres, c.body.z
            n += sum(k == "sting" for k, *_ in d.picture(c, np.zeros(4), 1 / P.FPS)[1])
        assert n == hits


def test_kept_sounds_are_the_same(tmp_path):
    (a, b), (c, d) = S.made(tmp_path), S.made(tmp_path)
    assert len(list(tmp_path.iterdir())) == 1 and a.keys() == c.keys() and b.keys() == d.keys()
    assert all((a[k] == c[k]).all() for k in a) and all(len(b[k]) == len(d[k]) and all((x == y).all() for x, y in zip(b[k], d[k])) for k in b)
