"""The networks, what they are told, and how they learn: on the CPU, small and untrained."""

import math

import numpy as np
import pytest
import torch

from lastlocal import autoencoder, clips, loss, maps, model, render, scores, world
from lastlocal.dream import KEEP, Dream
from lastlocal.maps import CROWD, LIGHT, PLACE, THREAT
from lastlocal.model import PAST, RECALL, SIGNALS

WINDOW = loss.WINDOW
CELLS = maps.ROWS, maps.COLUMNS
EYE = render.EYE


def seeded(seed=0):
    return torch.Generator().manual_seed(seed)


def small_network(channels=THREAT):
    torch.manual_seed(0)
    network = model.NextFrame(64, 2, 2, maps=channels)
    for parameter in network.parameters():
        if parameter.abs().sum() == 0:  # those that start at zero would hide everything
            torch.nn.init.normal_(parameter, std=0.05)
    return network.eval()


def random_things(batch, source, count=5):
    """A lamp, then people and bags at random places."""
    things = torch.rand(batch, count, maps.THING, generator=source)
    things[..., maps.PRESENT] = 1
    things[..., maps.KIND] = (things[..., maps.KIND] > 0.6).float()
    things[:, 0, maps.KIND] = maps.LAMP
    place = slice(maps.X, maps.YAW + 1)
    things[..., place] = (things[..., place] - 0.5) * torch.tensor([6.0, 2.0, 6.0])
    things[:, 0, maps.LAMP_LEVEL] = 0.7
    things[..., maps.LOW] = 0
    things[..., maps.HIGH] = 1 + things[..., maps.HIGH]
    return things


def random_window(batch=2):
    source = seeded()

    def normal(*shape):
        return torch.randn(batch, *shape, generator=source)

    latent = normal(WINDOW, 16, *CELLS)
    return clips.Window(
        latent=latent,
        signals=normal(WINDOW, SIGNALS) * 0.1,
        threat=normal(WINDOW, THREAT, *CELLS).abs(),
        recalled=normal(RECALL, 16, *CELLS),
        filled=torch.ones(batch, RECALL, dtype=torch.bool),
        at_start=torch.zeros(batch, dtype=torch.bool),
        pose=normal(WINDOW, 5) * 0.3,
        recalled_pose=normal(RECALL, 5) * 0.3,
        things=random_things(batch, source),
        past=latent,
    )


def directions(network, window):
    """What the network answers for a window with fixed noise."""
    noise = torch.linspace(0.1, 0.9, WINDOW).repeat(len(window.latent), 1)
    predict = loss.WindowLoss(network, "cpu").predict
    with torch.no_grad():
        return predict(window, noise, torch.zeros_like(noise), seeded(1), window.past)[0]


# ---- the next-frame network


def test_pictures_survive_the_square_root():
    picture = torch.arange(256, dtype=torch.uint8).view(1, 16, 16, 1).repeat(1, 1, 1, 3)
    assert (model.to_picture(model.to_net(picture)) == picture).all()


def test_no_picture_sees_the_future():
    network, window = small_network(), random_window()
    latent, signals, threat = window.latent.clone(), window.signals.clone(), window.threat.clone()
    for changed in (latent, signals, threat):
        changed[:, 10] += 1
    other = window._replace(latent=latent, signals=signals, threat=threat, past=latent)
    difference = (directions(network, window) - directions(network, other)).abs()
    difference = difference.amax((0, 2, 3, 4))  # for each picture
    assert difference[:10].max() < 1e-5
    assert difference[10:].min() > 1e-4


def test_empty_slots_are_ignored():
    network, window = small_network(), random_window()
    window.filled[:, 3:] = False
    before = directions(network, window)
    recalled = window.recalled.clone()
    recalled[:, 3:] += 5
    assert torch.allclose(
        before, directions(network, window._replace(recalled=recalled)), atol=1e-5
    )
    recalled[:, 0] += 5
    assert not torch.allclose(
        before, directions(network, window._replace(recalled=recalled)), atol=1e-3
    )


@pytest.mark.parametrize(
    "channels",
    [THREAT, THREAT + PLACE, THREAT + PLACE + CROWD, THREAT + PLACE + CROWD + LIGHT],
)
def test_playing_gives_what_training_taught(channels, monkeypatch):
    """Picture by picture with a cached past, or a whole window at once: the same result."""
    monkeypatch.setattr(loss, "PAST_NOISE", 0.0)  # no noise on the recalled pictures
    network, window = small_network(channels), random_window(1)
    noise = torch.full((1, WINDOW), 0.6)
    predict = loss.WindowLoss(network, "cpu").predict
    with torch.no_grad():
        wanted, noisy, _ = predict(window, noise, noise * 0, seeded(), window.past)

    dream = Dream(network)
    dream.reset(window.recalled[0], window.recalled_pose[0].numpy(), things=window.things[0])
    for i in range(WINDOW):
        told = window.signals[0, i], window.threat[0, i], window.pose[0, i].numpy()
        with torch.inference_mode():
            dream._prepare(*told, fresh=RECALL)
            dream._place_recalled()
            direction, _, _ = dream._run(noisy[0, i], noise[0, :1], model.TARGET_STREAM)
        assert torch.allclose(direction, wanted[0, i], atol=2e-4), i
        dream.show(window.latent[0, i], *told)


# ---- what it is told


def test_the_place_map_agrees_with_the_renderer():
    """A cell's point on the coach's shell, seen by the renderer's own camera, is in that cell."""
    for pose in ([3.0, 0.2, 0.4, 0.1, EYE], [-7.0, 0, 2.9, -0.3, EYE], [0, -1.0, -1.6, 0, 1.2]):
        place = maps.place_map(torch.tensor(pose))
        assert place.shape == (PLACE, *CELLS)
        assert torch.isfinite(place).all()
        assert place.abs().max() <= 1.001

        x, z, yaw, pitch, eye = pose
        ray, near = place[-4:-1], place[-1]
        distance = 1 / near - 1
        points = [ray[0] * distance + x, ray[1] * distance + eye, ray[2] * distance + z]
        points = torch.stack(points, -1).numpy().reshape(-1, 3)
        camera = render.projection() @ render.view_matrix(x, eye, z, yaw, pitch)
        projected = np.c_[points, np.ones(len(points))] @ camera.T
        projected = projected[:, :2] / projected[:, 3:]
        column, row = np.meshgrid(np.arange(16), np.arange(9))
        assert np.allclose((projected[:, 0] + 1) * 8 - 0.5, column.ravel(), atol=0.01)
        assert np.allclose((1 - projected[:, 1]) * 4.5 - 0.5, row.ravel(), atol=0.01)

        # and it is on the shell: at the end of the coach, or on a wall, or on the floor or ceiling
        x, y, z = np.abs(points - [0, 1.3, 0]).T
        assert np.allclose(np.maximum.reduce([x / 9, z / 1.6, y / 1.3]), 1, atol=1e-3)


HIM = world.Person("man", -1, 2.0, 0.1, 1.0, "white")
GIRL = world.Person("passenger", 3, -1.0, -1.2, 0.5, "blue", long_hair=True)

# the channels of one half of a crowd map: the people, or the bags
COVER, IS_HIM, STANDS, BODY, UPWARD = 0, 4, 5, 12, 5 + maps.LOOKS
BAGS = CROWD // 2


def crowd_map(scene, pose):
    return maps.crowd_map(torch.tensor(pose), torch.from_numpy(clips.things(scene)))


@pytest.mark.parametrize(
    "pose",
    [[0.0, 0, 0.1, 0, EYE], [1.5, 0.1, 0.5, -0.2, EYE], [5, 0, 3.0, 0.1, EYE], [5, 0, 0, 0, EYE]],
)
def test_the_crowd_map_finds_him_where_the_renderer_does(pose):
    alone = world.Scene(people=[HIM], bags=[])
    crowd = crowd_map(alone, pose).numpy()
    outline, _, standing = render.threat_map(alone, *pose)
    assert crowd.shape == (CROWD, *CELLS)
    assert np.allclose(crowd[COVER], outline, atol=2e-3)
    assert np.allclose(crowd[IS_HIM], crowd[COVER])
    assert np.allclose(crowd[STANDS], standing, atol=2e-3)
    assert (crowd[BAGS:] == 0).all()


def test_the_crowd_map_tells_his_head_from_his_feet():
    """His feet are 0, the top of his head is 1, and the loss looks at his head most."""
    crowd = crowd_map(world.Scene(people=[HIM], bags=[]), [-1.5, 0.1, -0.048, 0, EYE])
    middle = 8  # the column in which he stands
    covered = crowd[COVER, :, middle] > 0.99
    upward = crowd[UPWARD, :, middle][covered]
    assert len(upward) > 2
    assert (upward.diff() < 0).all()
    assert 0 <= upward.min() < 0.3
    assert 0.6 < upward.max() <= 1
    importance = maps.importance(crowd)[0]
    assert importance.min() == 1
    assert importance.max() > 6
    assert importance[:, middle].argmax() == covered.nonzero()[0, 0]


def test_the_nearer_of_two_people_wins_a_cell():
    his_bag = world.Bag(-1.0, 0.0, 0.2, world.PLASTIC_BAG, 0, True)
    scene = world.Scene(people=[GIRL, HIM], bags=[his_bag])
    poses = torch.tensor([[3.5, 0.1, math.pi, 0, EYE], [0, 0, -2.2, 0, EYE]])
    things = torch.from_numpy(clips.things(scene, 15))
    crowds = maps.crowd_map(poses, things[None])
    # whatever their order. Empty rows change nothing, and many poses at once are the same
    one_by_one = [maps.crowd_map(pose, things[[2, 1, 0]]) for pose in poses]
    assert torch.allclose(crowds, torch.stack(one_by_one), atol=1e-5)

    centre = crowds[0, :, 4, 8]
    assert centre[IS_HIM] > 0.5  # he is in front of her
    assert centre[BODY + clips.BODIES.index("man")] == 1
    assert centre[BODY + clips.BODIES.index(render.body_of(GIRL))] == 0
    # she is seen when turned to, and so is his bag
    assert crowds[1, BODY + clips.BODIES.index(render.body_of(GIRL))].max() > 0.1
    assert crowds[:, BAGS].max() > 0.1


def test_the_light_map_knows_the_dark_end_of_the_coach():
    scene = world.Scene(lamps=[1.0] * 5 + [0.0] * 4)
    things = torch.from_numpy(clips.things(scene))
    bright_end, dark_end = [-4.0, 0, math.pi, 0, EYE], [6.0, 0, 0, 0, EYE]
    light = maps.light_map(torch.tensor([bright_end, dark_end]), things[None])
    assert light.shape == (2, LIGHT, *CELLS)
    assert torch.isfinite(light).all()
    assert (light[0].mean((1, 2)) > 3 * light[1].mean((1, 2))).all()
    lamps_there = light[:, 3]
    assert (lamps_there[0] > 0.9).all()
    assert (lamps_there[1] < 0.05).all()

    # straight below a lit pair of lamps; the others add a little
    square = (maps.LAMP_HEIGHT - EYE) ** 2 + maps.LAMP_SIDE**2
    pair = (2 * 0.5 / (0.35 + square**1.5 * 0.5)) ** 0.5
    assert pair < light[0, 1, 0, 0] < 1.3 * pair
    # lamps are neither people nor bags
    assert (maps.crowd_map(torch.tensor(bright_end), things) == 0).all()


# ---- learning from mistakes


def test_a_fading_past_moves_towards_black_and_starts_right():
    black = torch.full((16, *CELLS), -2.0)
    window_loss = loss.WindowLoss(small_network(), "cpu", fade=1.0, black=black)
    past = torch.ones(200, WINDOW, 16, *CELLS)
    faded = window_loss.fade_past(past, seeded())
    brightness = (faded.mean((2, 3, 4)) + 2) / 3  # 1: right, 0: black
    first, last = brightness[:, 0], brightness[:, -1]
    assert last.min() < 0.5
    assert last.max() > 1.3
    assert (first - 1).abs().max() < 0.7
    assert (first - 1).abs().mean() < 0.1 < (last - 1).abs().mean()

    window_loss.fade = 0.0
    assert (window_loss.fade_past(past, torch.Generator()) == past).all()
    window_loss.fade = 0.5
    assert torch.isfinite(window_loss(random_window(), seeded(), own_past=True))


def test_a_past_that_lost_its_way_leaves_the_truth_alone(tmp_path):
    # one clip in which every number of a latent is the number of the picture
    count, numbers = 60, np.arange(60, dtype="f4")
    path = (tmp_path / "a.npz").as_posix()
    np.savez(
        path,
        name=["a"],
        mix=["ordinary"],
        lat=np.broadcast_to(numbers[None, :, None, None, None], (1, count, 16, *CELLS)),
        sig=np.zeros((1, count, SIGNALS), "f4"),
        threat=np.zeros((1, count, THREAT, *CELLS), "f2"),
        pose=np.c_[numbers, np.zeros((count, 4), "f4")][None],
        view_lat=np.zeros((1, 8, 16, *CELLS)),
        view_pose=np.zeros((1, 8, 5), "f4"),
    )
    latents, rng = clips.Latents(path), np.random.default_rng(0)
    for _ in range(20):
        window = latents.pick_window(rng)
        assert (window.latent == window.past).all()

    latents.drift, ahead = 1.0, []
    for _ in range(200):
        window = latents.pick_window(rng)
        true, shown = window.latent[:, 0, 0, 0], window.past[:, 0, 0, 0]
        assert (true == window.pose[:, 0]).all()
        assert (np.diff(true) == 1).all()
        ahead.append(shown - true)
    ahead = np.array(ahead)
    assert abs(ahead).max() <= 12
    assert ahead.min() < -8
    assert ahead.max() > 8
    assert (abs(ahead[:, -1]) >= 1).mean() > 0.8

    batch = clips.Window(*map(torch.from_numpy, latents.batch(2, rng)))
    for own_past in (False, True):
        window_loss = loss.WindowLoss(small_network(), "cpu")
        assert torch.isfinite(window_loss(batch, seeded(), own_past))


# ---- dreaming


def test_noise_in_the_past_is_told_and_leaves_the_drawn_picture_clean():
    network, window = small_network(), random_window(1)

    def told(i):
        return window.signals[0, i], window.threat[0, i], window.pose[0, i].numpy()

    def play(tau):
        dream = Dream(network, 2, tau)
        dream.reset(window.recalled[0], window.recalled_pose[0].numpy(), things=window.things[0])
        dream.show(window.latent[0, 0], *told(0))
        return dream, dream.draw(*told(1))

    (plain, without_noise), (noisy, picture), (_, again) = play(0.0), play(0.2), play(0.2)
    assert (picture == again).all()
    assert not torch.allclose(without_noise, picture)
    assert (plain.grain == 0).all()
    assert abs(noisy.grain.std() - 1) < 0.1
    assert (noisy.own_latents[0] == window.latent[0, 0]).all()


NOTHING = np.zeros(SIGNALS, "f4"), np.zeros((THREAT, *CELLS), "f4")  # signals and threat


def test_a_long_dream_keeps_the_right_pictures():
    dream = Dream(small_network(), steps=2)
    references = torch.randn(8, 16, *CELLS)
    far_away = np.zeros((8, 5), "f4") + [9, 0, 0, 0, 1.5]
    dream.reset(references, far_away)
    for i in range(60):
        latent = dream.draw(*NOTHING, [i * 0.02, 0, 0, 0, 1.5])
        slots = [slot for slot in dream.slots if slot]
        recalled = [number * KEEP for kind, number in slots if kind == "own"]
        assert all(number < i - PAST + 1 for number in recalled), i  # they have left the past
        assert dream.filled.sum() == 1 + min(i + 1, PAST) + RECALL
    assert recalled
    assert torch.isfinite(latent).all()


def test_recall_prefers_the_same_view():
    poses = np.array([[0, 0, yaw, 0, 1.5] for yaw in np.linspace(0, 3, 40)], "f4")
    references = [[x, 0, yaw, 0, 1.5] for x in (-6, -2, 2, 6) for yaw in (0, np.pi)]
    references = np.array(references, "f4")
    pictures, views = clips.choose(poses, references, poses[20])
    assert pictures[0] == 20
    assert len(pictures) + len(views) == RECALL
    assert all(abs(a - b) >= clips.GAP for a in pictures for b in pictures if a != b)
    # without pictures: the reference view from the same place in the same direction
    _, views = clips.choose(poses[:0], references, [2, 0, 0, 0, 1.5])
    assert views[0] == 4


# ---- the autoencoder


def test_heads_are_found_at_the_top_of_people():
    kinds = np.zeros((2, 144, 256), np.uint8)
    kinds[1, 40:130, 100:130] = render.KIND["man"]
    [(number, top, left)] = scores.find_heads(kinds, np.random.default_rng(0))
    assert number == 1
    assert top <= 40 <= top + 24
    assert left + 24 in range(92, 138)

    pictures = np.random.default_rng(0).integers(0, 255, (2, 144, 256, 3), np.uint8)
    square = [(number, top, left)]
    assert abs(scores.sharpness(pictures, pictures, square) - 1) < 1e-5
    assert scores.sharpness(pictures * 0, pictures, square) == 0


def test_a_wider_autoencoder_starts_as_the_narrow_one():
    torch.manual_seed(0)
    widths = (8, 8, 8, 8, 8)
    encoder, decoder = model.Encoder(widths), model.Decoder(widths)
    wide_encoder, wide_decoder = model.Encoder(widths, c=32), model.Decoder(widths, c=32)
    wide_encoder.load_state_dict(autoencoder.wider(encoder.state_dict(), wide_encoder))
    wide_decoder.load_state_dict(autoencoder.wider(decoder.state_dict(), wide_decoder))
    picture = torch.randn(1, 3, 144, 256)
    latent = wide_encoder(picture)
    assert latent.shape == (1, 32, *CELLS)
    assert torch.allclose(decoder(encoder(picture)), wide_decoder(latent), atol=1e-4)


def test_a_dream_takes_wider_latents():
    dream = Dream(model.NextFrame(64, 2, 2, c=32), steps=1)
    dream.reset(torch.randn(8, 32, *CELLS), np.zeros((8, 5), "f4"))
    assert dream.draw(*NOTHING, np.zeros(5)).shape == (32, *CELLS)


def test_shortcuts_carry_a_picture_through_an_untrained_autoencoder():
    picture = torch.randn(1, 3, 144, 256)
    encoder, decoder = model.Encoder(c=32, short=True), model.Decoder(c=32, short=True)
    latent = encoder(picture)
    assert latent.shape == (1, 32, *CELLS)
    assert decoder(latent).shape == picture.shape
    assert list(encoder.state_dict()) == list(model.Encoder(c=32).state_dict())


def test_edges_are_what_differs_from_the_neighbours():
    assert autoencoder.edges(torch.ones(1, 3, 8, 8)).abs().max() < 1e-6
    dot = torch.zeros(1, 1, 8, 8)
    dot[0, 0, 4, 4] = 1
    found = autoencoder.edges(dot)[0, 0]
    assert found[4, 4] == 4
    assert found[3, 4] == found[4, 3] == found[5, 4] == found[4, 5] == -1
    assert found[3, 3] == 0
