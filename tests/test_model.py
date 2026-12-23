import math

import numpy as np
import pytest
import torch

from lastlocal import clips as CL
from lastlocal import model as M
from lastlocal import train as T
from lastlocal.dream import KEEP, Dream


def net(seed=0, maps=M.THREAT):
    torch.manual_seed(seed)
    n = M.NextFrame(64, 2, 2, maps=maps)
    for p in n.parameters():                                    # the zero-initialised parts would hide everything
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=.05)
    return n.eval()


def crowd(B, g, n=5):
    e = torch.rand(B, n, M.THING, generator=g)
    e[..., 0], e[..., 1] = 1, (e[..., 1] > .6).float()
    e[:, 0, 1] = 2
    e[..., 2:5] = (e[..., 2:5] - .5) * torch.tensor([6., 2., 6.])
    e[:, 0, 3] = .7
    e[..., 5], e[..., 6] = 0, 1 + e[..., 6]
    return e


def window(B=2, seed=0):
    g, F = torch.Generator().manual_seed(seed), T.F
    r = lambda *s: torch.randn(s, generator=g)
    return r(B, F, 16, 9, 16), r(B, F, 8) * .1, r(B, F, 3, 9, 16).abs(), r(B, 8, 16, 9, 16), torch.ones(B, 8, dtype=torch.bool), torch.zeros(B, dtype=torch.bool), r(B, F, 5) * .3, r(B, 8, 5) * .3, crowd(B, g)


def velocity(n, b, seed=1):
    F = T.F
    t = torch.linspace(.1, .9, F).repeat(len(b[0]), 1)
    with torch.no_grad():
        return T.Trainer(n, "cpu").run(b, t, torch.zeros_like(t), torch.Generator().manual_seed(seed))[0]


def test_pictures_survive_the_square_root():
    x = torch.arange(256, dtype=torch.uint8).view(1, 16, 16, 1).repeat(1, 1, 1, 3)
    assert (M.to_pic(M.to_net(x)) == x).all()


def test_no_frame_sees_the_future():
    n, a = net(), window()
    b = [x.clone() for x in a]
    b[0][:, 10] += 1; b[1][:, 10] += 1; b[2][:, 10] += 1
    d = (velocity(n, a) - velocity(n, b)).abs().amax((0, 2, 3, 4))
    assert d[:10].max() < 1e-5 and d[10:].min() > 1e-4


def test_empty_slots_are_ignored():
    n, a = net(), window()
    a[4][:, 3:] = False
    b = [x.clone() for x in a]
    b[3][:, 3:] += 5
    assert torch.allclose(velocity(n, a), velocity(n, b), atol=1e-5)
    b[3][:, 0] += 5
    assert not torch.allclose(velocity(n, a), velocity(n, b), atol=1e-3)


@pytest.mark.parametrize("maps", [M.THREAT, M.THREAT + M.PLACE, M.THREAT + M.PLACE + M.CROWD, M.THREAT + M.PLACE + M.CROWD + M.LIGHT])
def test_playing_gives_what_training_taught(maps):
    """The cached, frame-by-frame network and the long training pass are the same function."""
    n = net(maps=maps)
    b = window(1)
    lat, sig, threat, mem, _, _, pose, mem_pose, things = b
    F, t = T.F, torch.full((1, T.F), .6)
    tr = T.Trainer(n, "cpu")
    keep, T.TAU = T.TAU, 0.0                                    # no noise on the recalled frames
    with torch.no_grad():
        want, x, _ = tr.run(b, t, t * 0, torch.Generator().manual_seed(0))
    T.TAU = keep
    d = Dream(n)
    d.reset(mem[0], mem_pose[0].numpy(), things=things[0])
    for i in range(F):
        with torch.inference_mode():
            d._inputs(sig[0, i], threat[0, i], pose[0, i].numpy(), 8); d._turn()
            got = n(x[0, i], t[0, :1], d.sig, d.threat, d.sid[1], torch.tensor([i]), d.K, d.V, d.mask)[0]
        assert torch.allclose(got, want[0, i], atol=2e-4), i
        d.show(lat[0, i], sig[0, i], threat[0, i], pose[0, i].numpy())


def test_the_place_map_agrees_with_the_renderer():
    """A cell's point on the coach's shell, projected with the renderer's own camera, lands in that cell."""
    from lastlocal import render as R
    for pose in ([3.0, .2, .4, .1, 1.55], [-7.0, 0, 2.9, -.3, 1.55], [0, -1.0, -1.6, 0, 1.2]):
        m = M.place_map(torch.tensor(pose))
        assert m.shape == (M.PLACE, 9, 16) and torch.isfinite(m).all() and m.abs().max() <= 1.001
        far, d = 1 / m[-1] - 1, m[-4:-1]
        hit = torch.stack([d[0] * far + pose[0], d[1] * far + pose[4], d[2] * far + pose[1]], -1).numpy().reshape(-1, 3)
        c = np.c_[hit, np.ones(len(hit))] @ (R.projection() @ R.view_matrix(pose[0], pose[4], pose[1], pose[2], pose[3])).T
        s = c[:, :2] / c[:, 3:]
        col, row = np.meshgrid(np.arange(16), np.arange(9))
        assert np.allclose((s[:, 0] + 1) * 8 - .5, col.ravel(), atol=.01) and np.allclose((1 - s[:, 1]) * 4.5 - .5, row.ravel(), atol=.01)
        assert np.allclose(np.maximum.reduce([abs(hit[:, 0]) / 9, abs(hit[:, 2]) / 1.6, abs(hit[:, 1] / 1.3 - 1)]), 1, atol=1e-3)


def test_the_crowd_map_finds_people_where_the_renderer_does():
    from lastlocal import render as R
    from lastlocal import world as W
    man, girl = W.Person("man", -1, 2.0, 0.1, 1.0, "white"), W.Person("passenger", 3, -1.0, -1.2, 0.5, "blue", long_hair=True)
    for pose in ([0.0, 0, .1, 0, 1.55], [1.5, .1, .5, -.2, 1.55], [5, 0, 3.0, .1, 1.55], [5, 0, 0, 0, 1.55]):
        alone = W.Scene(people=[man], bags=[])
        m = M.crowd_map(torch.tensor(pose), torch.from_numpy(CL.things(alone))).numpy()
        want = R.threat_map(alone, *pose)
        assert m.shape == (M.CROWD, 9, 16) and np.allclose(m[0], want[0], atol=2e-3), pose
        assert np.allclose(m[4], m[0]) and np.allclose(m[5], want[2], atol=2e-3) and (m[M.CROWD // 2:] == 0).all()
    # the part of him a cell shows: his feet are 0, the top of his head 1, and the loss looks at his head most
    m = M.crowd_map(torch.tensor([-1.5, 0.1, -.048, 0, 1.55]), torch.from_numpy(CL.things(alone)))
    whole = m[0, :, 8] > .99
    up = m[5 + M.LOOKS, :, 8][whole]
    assert len(up) > 2 and (up.diff() < 0).all() and 0 <= up.min() < .3 and .6 < up.max() <= 1
    w = M.matters(m)[0]
    assert w.min() == 1 and w.max() > 6 and w[:, 8].argmax() == whole.nonzero()[0, 0]
    # the nearer of two people wins a cell, whatever their order; empty rows change nothing; many poses at once are the same
    pose = torch.tensor([[3.5, 0.1, math.pi, 0, 1.55], [0, 0, -2.2, 0, 1.55]])
    both = W.Scene(people=[girl, man], bags=[W.Bag(-1.0, 0.0, .2, 3, 0, True)])
    e = torch.from_numpy(CL.things(both, 15))
    a, b = M.crowd_map(pose, e[None]), torch.stack([M.crowd_map(p, e[[2, 1, 0]]) for p in pose])
    assert torch.allclose(a, b, atol=1e-5)
    mid = M.crowd_map(pose[0], e)[:, 4, 8]
    assert mid[4] > .5 and mid[12] == 1 and mid[19] == 0                          # he is in front of her
    assert a[1, 12 + 7].max() > .1 and a[:, M.CROWD // 2].max() > .1           # she is seen when turned to, and his bag is


def test_the_light_map_knows_the_dark_end_of_the_coach():
    from lastlocal import world as W
    sc = W.Scene(lamps=[1.0] * 5 + [0.0] * 4)
    e = torch.from_numpy(CL.things(sc))
    m = M.light_map(torch.tensor([[-4.0, 0, math.pi, 0, 1.55], [6.0, 0, 0, 0, 1.55]]), e[None])
    assert m.shape == (2, M.LIGHT, 9, 16) and torch.isfinite(m).all()
    assert (m[0].mean((1, 2)) > 3 * m[1].mean((1, 2))).all() and (m[0, 3] > .9).all() and (m[1, 3] < .05).all()
    r = .5 / (.35 + (.9 ** 2 + .57 ** 2) ** 1.5 * .5) * 2                 # straight below a lit pair of lamps, others add a little
    assert r ** .5 < m[0, 1, 0, 0] < 1.3 * r ** .5
    assert (M.crowd_map(torch.tensor([-4.0, 0, math.pi, 0, 1.55]), e) == 0).all()


def test_a_fading_past_moves_towards_black_and_starts_right():
    black = torch.full((16, 9, 16), -2.0)
    tr = T.Trainer(net(), "cpu", fade=1.0, black=black)
    z = torch.ones(200, T.F, 16, 9, 16)
    y = tr.faded(z, torch.Generator().manual_seed(0))
    level = (y.mean((2, 3, 4)) + 2) / 3                                 # 1: right, 0: black
    assert level[:, -1].min() < .5 and level[:, -1].max() > 1.3 and (level[:, 0] - 1).abs().max() < .7
    assert (level[:, 0] - 1).abs().mean() < .1 < (level[:, -1] - 1).abs().mean()
    tr.fade = 0.0
    assert (tr.faded(z, torch.Generator()) == z).all()
    tr.fade = .5
    assert torch.isfinite(tr.loss(window(), torch.Generator().manual_seed(0), True))


def test_a_past_that_lost_its_way_leaves_the_truth_alone(tmp_path):
    n, L = 60, np.arange(60, dtype="f4")
    lat = np.broadcast_to(L[None, :, None, None, None], (1, n, 16, 9, 16))
    np.savez(tmp_path / "a.npz", name=["a"], mix=["ordinary"], lat=lat, sig=np.zeros((1, n, 8), "f4"), threat=np.zeros((1, n, 3, 9, 16), "f2"),
             pose=np.c_[L, np.zeros((n, 4), "f4")][None], view_lat=np.zeros((1, 8, 16, 9, 16)), view_pose=np.zeros((1, 8, 5), "f4"))
    d, rng = CL.Latents(tmp_path.as_posix() + "/a.npz"), np.random.default_rng(0)
    assert all((w[0] == w[9]).all() for w in (d.window(rng) for _ in range(20)))
    d.drift = 1.0
    off = []
    for _ in range(200):
        w = d.window(rng)
        assert (w[0][:, 0, 0, 0] == w[6][:, 0]).all() and (np.diff(w[0][:, 0, 0, 0]) == 1).all()
        off.append(w[9][:, 0, 0, 0] - w[0][:, 0, 0, 0])
    off = np.array(off)
    assert abs(off).max() <= 12 and off.min() < -8 and off.max() > 8 and (abs(off[:, -1]) >= 1).mean() > .8
    b = [torch.from_numpy(np.asarray(x)) for x in d.batch(2, rng)]
    for hat in (False, True):
        assert torch.isfinite(T.Trainer(net(), "cpu").loss(b, torch.Generator().manual_seed(0), hat))


def test_noise_in_the_past_is_told_and_leaves_the_drawn_frame_clean():
    n, b = net(), window(1)
    lat, sig, threat, mem, _, _, pose, mem_pose, things = b[:9]
    def play(tau):
        d = Dream(n, 2, tau)
        d.reset(mem[0], mem_pose[0].numpy(), things=things[0])
        d.show(lat[0, 0], sig[0, 0], threat[0, 0], pose[0, 0].numpy())
        return d, d.draw(sig[0, 1], threat[0, 1], pose[0, 1].numpy())
    (a, x), (d, y), (_, y2) = play(0.0), play(.2), play(.2)
    assert (y == y2).all() and not torch.allclose(x, y)                 # the same again, but not as without noise
    assert (a.grain == 0).all() and abs(d.grain.std() - 1) < .1 and (d.bank[0] == lat[0, 0]).all()


def test_a_long_dream_keeps_the_right_frames():
    n = net()
    d = Dream(n, steps=2)
    d.reset(torch.randn(8, 16, 9, 16), np.zeros((8, 5), "f4") + [9, 0, 0, 0, 1.5])
    for i in range(60):
        z = d.draw(np.zeros(8, "f4"), np.zeros((3, 9, 16), "f4"), [i * .02, 0, 0, 0, 1.5])
        fr = [w[1] * KEEP for w in d.slots if w and w[0] == "f"]
        assert all(f < i - M.PAST + 1 for f in fr), (i, fr)     # recalled frames have left the window
        assert d.mask.sum() == 1 + min(i + 1, M.PAST) + 8
    assert fr and torch.isfinite(z).all()


def test_recall_prefers_the_same_view():
    poses = np.array([[0, 0, a, 0, 1.5] for a in np.linspace(0, 3, 40)], "f4")
    refs = np.array([[x, 0, y, 0, 1.5] for x in (-6, -2, 2, 6) for y in (0, np.pi)], "f4")
    fr, vi = CL.choose(poses, refs, poses[20])
    assert fr[0] == 20 and len(fr) + len(vi) == 8 and all(abs(a - b) >= CL.GAP for a in fr for b in fr if a != b)
    assert CL.choose(poses[:0], refs, [2, 0, 0, 0, 1.5])[1][0] == 4


def test_heads_are_found_at_the_top_of_people():
    from lastlocal import autoencoder as AE
    from lastlocal import render as R
    k = np.zeros((2, 144, 256), np.uint8)
    k[1, 40:130, 100:130] = R.K["man"]
    (i, y, x), = AE.heads(k, np.random.default_rng(0))
    assert i == 1 and y <= 40 <= y + 24 and x + 24 in range(92, 138)
    pic = np.random.default_rng(0).integers(0, 255, (2, 144, 256, 3), np.uint8)
    assert abs(AE.sharpness(pic, pic, [(i, y, x)]) - 1) < 1e-5 and AE.sharpness(pic * 0, pic, [(i, y, x)]) == 0


def test_a_wider_autoencoder_starts_as_the_narrow_one():
    from lastlocal import autoencoder as AE
    torch.manual_seed(0)
    ch = (8, 8, 8, 8, 8)
    e, d, e2, d2 = M.Encoder(ch), M.Decoder(ch), M.Encoder(ch, c=32), M.Decoder(ch, c=32)
    e2.load_state_dict(AE.wider(e.state_dict(), e2)); d2.load_state_dict(AE.wider(d.state_dict(), d2))
    x = torch.randn(1, 3, 144, 256)
    assert e2(x).shape == (1, 32, 9, 16) and torch.allclose(d(e(x)), d2(e2(x)), atol=1e-4)
    n = M.NextFrame(64, 2, 2, c=32)
    d = Dream(n, 1); d.reset(torch.randn(8, 32, 9, 16), np.zeros((8, 5), "f4"))
    assert d.draw(np.zeros(8, "f4"), np.zeros((3, 9, 16), "f4"), np.zeros(5)).shape == (32, 9, 16)


def test_shortcuts_carry_a_picture_through_an_untrained_autoencoder():
    from lastlocal import autoencoder as AE
    x = torch.randn(1, 3, 144, 256)
    e, d = M.Encoder(c=32, short=True), M.Decoder(c=32, short=True)
    assert e(x).shape == (1, 32, 9, 16) and d(e(x)).shape == x.shape
    assert [k for k in e.state_dict()] == [k for k in M.Encoder(c=32).state_dict()]
    assert AE.edges(torch.ones(1, 3, 8, 8)).abs().max() < 1e-6
    p = torch.zeros(1, 1, 8, 8); p[0, 0, 4, 4] = 1
    g = AE.edges(p)[0, 0]
    assert g[4, 4] == 4 and g[3, 4] == g[4, 3] == g[5, 4] == g[4, 5] == -1 and g[3, 3] == 0
