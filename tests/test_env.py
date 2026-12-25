import warnings

warnings.filterwarnings("ignore")
import kiwi  # noqa: F401
import numpy as np

from kiwi.env import SIDES, Env
from kiwi.expert import PARK, Expert

env = Env()
expert = Expert(env)


def test_same_seed_gives_same_episode():
    def run():
        env.reset(7, 5)
        expert.reset()
        return np.array([env.step(expert.act())[0] for _ in range(40)])

    np.testing.assert_array_equal(run(), run())


def test_expert_picks_from_every_side():
    seen = {}
    for seed in range(12):
        env.reset(seed)
        env.reset(seed, start=env.parking_pose(PARK))
        done = False
        while not done:
            _, done, ok = env.step(expert.act_parked())
        seen.setdefault(env.side, []).append(ok)
    assert set(seen) == set(SIDES) and all(all(v) for v in seen.values())


def test_wrong_side_is_a_failure():
    env.reset(3)
    env.reset(3, start=env.parking_pose(PARK))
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
    env.reset(0, start=(1.0, 0, 0))
    done = False
    while not done:
        _, done, ok = env.step(np.array([1, 0, 0, 0, 0, 0, 0, 0, 1.0]))
    assert env.collided and not ok
