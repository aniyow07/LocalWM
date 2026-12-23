"""The scripted rides, the renderer and the recorded files."""

import math

import numpy as np
import pytest

from lastlocal import driver, files, record, render, world


@pytest.fixture(scope="module")
def rides():
    return [record.simulate(seed) for seed in range(40)]


@pytest.fixture(scope="module")
def renderer():
    return render.Renderer()


def test_same_seed_same_ride():
    for a, b in zip(record.simulate(3), record.simulate(3)):
        assert a["scene"] == b["scene"]
        assert np.array_equal(a["log"]["state"], b["log"]["state"])


def test_same_state_same_picture(renderer):
    scene, other = (record.simulate(seed)[0]["scene"] for seed in (5, 6))
    view = 1, 0, 0.3, 0, 2, 9
    renderer.set_scene(scene, 5)
    picture, _ = renderer.draw(*view)
    renderer.set_scene(other, 6)
    renderer.draw(0, 0, 0, 0, 0, 0)
    renderer.set_scene(scene, 5)
    assert np.array_equal(picture, renderer.draw(*view)[0])


def test_player_stays_where_a_player_can_be(rides):
    for clip in (clip for ride in rides for clip in ride):
        scene = clip["scene"]
        if scene.seated_view >= 0:
            continue
        standing = [person for person in scene.people if person.standing]
        for x, z in clip["log"]["state"][::5, :2]:
            assert world.walkable(x, z)
            assert all(math.hypot(p.x - x, p.z - z) > 0.41 for p in standing)


def test_movement_adds_up_to_the_path(rides):
    for ride in rides[:15]:
        log = ride[0]["log"]
        x, z, yaw = log["state"][0, :3]
        for forward, right, turn, _ in log["move"][1:]:
            yaw += turn
            x += math.cos(yaw) * forward - math.sin(yaw) * right
            z += math.sin(yaw) * forward + math.cos(yaw) * right
        assert abs(x - log["state"][-1, 0]) < 1e-6
        assert abs(z - log["state"][-1, 1]) < 1e-6


def test_pushing_a_bench_is_recorded_as_not_moving():
    scene, body = world.Scene(), driver.Body(0.0, 0.0, math.pi / 2)
    for _ in range(60):
        moved = body.step(scene, 1, 0, 0, 0)
    assert abs(moved[0]) < 1e-9
    assert body.z <= world.AISLE_Z


def test_one_person_a_seat_and_no_bag_under_anyone(rides):
    for clip in (clip for ride in rides for clip in ride):
        scene = clip["scene"]
        taken = [person.seat for person in scene.people if person.seat >= 0]
        assert len(taken) == len(set(taken))
        assert scene.seated_view not in taken
        assert sum(person.kind == "man" for person in scene.people) <= 1
        for bag in scene.bags:
            if bag.y == world.SEAT_TOP:
                seats = [world.SEATS[number] for number in taken]
                assert all(math.hypot(s.x - bag.x, s.z - bag.z) > 0.1 for s in seats)


def test_nobody_stands_inside_someone_else():
    for seed in (73, 146, 150, 165, 312, *range(40)):
        for clip in record.simulate(seed):
            standing = [person for person in clip["scene"].people if person.standing]
            for i, a in enumerate(standing):
                assert all(math.hypot(a.x - b.x, a.z - b.z) > 0.45 for b in standing[i + 1 :])


def test_he_comes_at_most_one_bay_nearer(rides):
    for ride in rides:
        for clip, after in zip(ride, ride[1:]):
            man, later = clip["scene"].man(), after["scene"].man()
            if man:
                assert later
                assert abs(world.bay_of(later.x) - world.bay_of(man.x)) <= 1


def test_threat_map_covers_where_he_is_drawn(renderer):
    shown = covered = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        x = float(rng.uniform(-7, 7))
        scene = world.new_scene(rng, x, "ordinary", True)
        man = scene.man()
        yaw = math.atan2(man.z, man.x - x) + float(rng.uniform(-0.4, 0.4))
        renderer.set_scene(scene, seed)
        _, kinds = renderer.draw(x, 0, yaw, 0, 0, 0)
        his = kinds == render.KIND["man"]
        cells = his.reshape(9, 16, 16, 16).mean((1, 3))  # his share of each cell
        threat = render.threat_map(scene, x, 0, yaw, 0)[0]
        shown += cells.sum()
        covered += cells[threat > 0].sum()
    assert shown > 20
    assert covered / shown > 0.93


def test_threat_map_is_empty_when_he_is_behind_or_absent():
    man = world.Person("man", x=3.0, z=0.36, yaw=math.pi, shirt="white")
    scene = world.Scene(people=[man])
    assert render.threat_map(scene, 0, 0, 0, 0).sum() > 0
    assert render.threat_map(scene, 0, 0, math.pi, 0).sum() == 0
    assert render.threat_map(world.Scene(), 0, 0, 0, 0).sum() == 0


def test_a_clip_on_disk(tmp_path, renderer):
    clip = record.simulate(1, 2)[0]
    scene, log = clip["scene"], clip["log"]
    count = record.draw_clip(renderer, scene, log, str(tmp_path), 10, 15, random_views=3)
    pictures = files.read_video(str(tmp_path / "frames.mkv"))
    views = files.read_video(str(tmp_path / "views.mkv"))
    saved = np.load(tmp_path / "clip.npz")
    assert count == 30 == len(pictures) == len(saved["move"]) == len(saved["threat"])
    assert saved["threat"].shape[1:] == (3, 9, 16)
    assert len(views) == 11

    # nothing is lost in the video
    x, z, yaw, pitch, fan, time = log["state"][saved["tick"][7]]
    renderer.set_scene(scene, 10)
    assert np.array_equal(pictures[7], renderer.draw(x, z, yaw, pitch, fan, time, render.EYE)[0])
    # nor any movement between the pictures
    ticks = saved["tick"][-1] + 1
    assert np.allclose(saved["move"].sum(0), log["move"][:ticks].sum(0), atol=1e-4)
