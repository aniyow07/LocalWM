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
            assert vol["lamps"] == 0 and vol["rain"] > S.LOUD["rain"]
    assert n["fail"] == n["back"] == 1 and abs(n["step"] - metres / S.STEP) < 1.01 and 5 < n["drip"] < 18


def test_he_is_heard_where_he_is():
    c = P.Coach(3)
    c.body.x, c.body.z, c.body.yaw = 0.0, 0.0, 0.0
    l, r = S.heard(c, 1.0, 1.0)                                         # +z is to the right when looking along +x
    assert r > 1.5 * l and np.allclose(S.heard(c, 1.0, -1.0), (r, l))
    assert sum(S.heard(c, 6.0, 0.0)) < .2 * sum(S.heard(c, 1.0, 0.0))
