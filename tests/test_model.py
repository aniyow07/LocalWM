import numpy as np
import torch

from lastlocal import clips as CL
from lastlocal import model as M
from lastlocal import train as T
from lastlocal.dream import KEEP, Dream


def net(seed=0):
    torch.manual_seed(seed)
    n = M.NextFrame(64, 2, 2)
    for p in n.parameters():                                    # the zero-initialised parts would hide everything
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=.05)
    return n.eval()


def window(B=2, seed=0):
    g, F = torch.Generator().manual_seed(seed), T.F
    r = lambda *s: torch.randn(s, generator=g)
    return r(B, F, 16, 9, 16), r(B, F, 8) * .1, r(B, F, 3, 9, 16).abs(), r(B, 8, 16, 9, 16), torch.ones(B, 8, dtype=torch.bool), torch.zeros(B, dtype=torch.bool)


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


def test_playing_gives_what_training_taught():
    """The cached, frame-by-frame network and the long training pass are the same function."""
    n = net()
    lat, sig, threat, mem, ok, _ = window(1)
    R, F = M.RECALL, T.F
    stream, pos, see = T.layout("cpu")
    x, t = torch.randn(1, F, 16, 9, 16), torch.full((1, F), .6)
    see = see[None].clone(); see[:, R:, :R] = True
    with torch.no_grad():
        want = n.train_pass(torch.cat((mem, lat, x), 1), torch.cat((torch.zeros(1, R + F), t), 1), torch.cat((torch.zeros(1, R, 8), sig, sig), 1),
                            torch.cat((torch.zeros(1, R, 3, 9, 16), threat, threat), 1), stream, pos, see)[0, R + F:]
    d, pose = Dream(n), np.zeros(5, "f4")
    d.reset(mem[0], np.zeros((8, 5), "f4"))
    for i in range(F):
        with torch.inference_mode():
            d._inputs(sig[0, i], threat[0, i], pose, 8); d._turn()
            got = n(x[0, i], t[0, :1], d.sig, d.threat, d.sid[1], torch.tensor([i]), d.K, d.V, d.mask)[0]
        assert torch.allclose(got, want[i], atol=2e-4), i
        d.show(lat[0, i], sig[0, i], threat[0, i], pose)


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
