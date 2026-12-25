import warnings

warnings.filterwarnings("ignore")
import kiwi  # noqa: F401
import mujoco
import numpy as np

from kiwi import rollout
from kiwi.env import PARK, SIDES, wrap

env, expert = rollout.world()


def test_same_seed_gives_same_episode():
    def run():
        env.reset(7, 5, error=0.3)
        expert.reset()
        return np.array([env.step(expert.act())[0] for _ in range(40)])

    np.testing.assert_array_equal(run(), run())


def test_expert_picks_from_every_side():
    seen = {}
    for seed in range(12):
        env.reset(seed, 0)
        done = False
        while not done:
            _, done, ok = env.step(expert.act_parked())
        seen.setdefault(env.side, []).append(ok)
    assert set(seen) == set(SIDES) and all(all(v) for v in seen.values())


def test_wrong_side_is_a_failure():
    env.reset(3, 0)
    env.approach += np.pi / 2  # the command now asks for a different side
    done = False
    while not done:
        _, done, ok = env.step(expert.act_parked())
    assert not ok and not env.side_ok


def test_doing_nothing_fails():
    env.reset(0)
    done = False
    while not done:
        _, done, ok = env.step(np.zeros(9))
    assert not ok


def test_hitting_a_wall_ends_the_episode():
    env.reset(0, 0, start=(1.0, 0, 0))
    done = False
    while not done:
        _, done, ok = env.step(np.array([1, 0, 0, 0, 0, 0, 0, 0, 1.0]))
    assert env.collided and not ok


def test_room_fixes_the_layout_and_seed_the_rest():
    env.reset(1, room=9)
    first, mug = env.obstacles, env.mug_xy
    env.reset(2, room=9)
    np.testing.assert_array_equal(first, env.obstacles)
    assert not np.allclose(mug, env.mug_xy)
    env.reset(1, room=10)
    assert first.shape != env.obstacles.shape or not np.allclose(first, env.obstacles)


def test_start_error_is_the_distance_from_the_parking_spot():
    for seed in range(20):
        env.reset(seed, 5, error=0.15)
        assert np.isclose(np.linalg.norm(env.base[:2] - env.parking_pose(PARK)[:2]), 0.15)


def test_spots_match_the_simulator():
    """Method B works from the observation alone; its geometry must agree with the true pose."""
    obs = env.reset(4, 0, error=0.2)
    local = rollout.spots(obs, np.array([PARK]), np.array([0.0]))[0]
    x, y, yaw = env.base
    world = [x + np.cos(yaw) * local[0] - np.sin(yaw) * local[1], y + np.sin(yaw) * local[0] + np.cos(yaw) * local[1]]
    truth = env.parking_pose(PARK)
    np.testing.assert_allclose(world, truth[:2], atol=1e-3)
    assert abs(wrap(yaw + local[2] - truth[2])) < 1e-2


def test_takeover_on_an_empty_grasp():
    env.reset(0, 0, error=0.05)
    watcher, reasons = rollout.Watcher(env), []
    for _ in range(20):
        env.step(np.array([0, 0, 0, 0, 0, 0, 0, 0, -1.0]))
        reasons.append(watcher.reason())
    assert "empty grasp" in reasons


def test_takeover_when_nothing_happens():
    env.reset(0, 0, error=0.05)
    watcher, reasons = rollout.Watcher(env), []
    for _ in range(40):
        reasons.append(watcher.reason())
        env.step(np.array([0, 0, 0, 0, 0, 0, 0, 0, 1.0]))
    assert reasons.index("stuck") >= 29


def test_takeover_when_the_mug_is_knocked():
    env.reset(0, 0, error=0.05)
    watcher = rollout.Watcher(env)
    assert watcher.reason() is None
    env.d.qpos[env.mug_q + 3:env.mug_q + 7] = [np.cos(0.05), np.sin(0.05), 0, 0]  # tilted by 0.1 rad
    mujoco.mj_forward(env.m, env.d)
    assert watcher.reason() == "knock"


def test_chunks_repeat_the_last_action():
    np.testing.assert_array_equal(rollout.chunks(np.array([[1], [2], [3]]), 2), [[1, 2], [2, 3], [3, 3]])


def test_expert_plan_is_what_the_expert_does_and_changes_nothing():
    def run(plan):
        env.reset(7, 5, error=0.3)
        expert.reset()
        actions, plans, states = [], [], []
        for _ in range(45):
            if plan:
                plans.append(rollout.expert_plan(env, expert, 4))
            actions.append(np.clip(expert.act(), -1, 1))
            states.append(env.step(actions[-1])[0])
        return np.array(actions), np.array(plans), np.array(states)

    actions, plans, states = run(True)
    np.testing.assert_array_equal(states, run(False)[2])
    np.testing.assert_array_equal(plans[:40], rollout.chunks(actions, 4)[:40])


def test_player_plays_every_predicted_action_before_looking_again():
    looks = []
    act = rollout.player(lambda obs: looks.append(obs) or np.arange(18) / 18, "combined")
    np.testing.assert_allclose([act(0), act(1)], np.arange(18).reshape(2, 9) / 18)
    act(2)
    assert looks == [0, 2]


def test_the_policy_can_see_the_handle():
    """The expert turns its jaws to avoid the handle, so the observation has to show where it is."""
    seen = []
    for yaw in (0.0, np.pi / 2, np.pi):
        env.reset(5, 0, error=0.05)
        env.d.qpos[env.mug_q + 3:env.mug_q + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(env.m, env.d)
        seen.append(env.obs())
    assert min(np.abs(seen[i] - seen[j]).max() for i, j in [(0, 1), (0, 2), (1, 2)]) > 0.5
