# When does a combined base-and-arm policy beat parking first?

A small controlled study in MuJoCo. A LeKiwi-style robot is asked to pick up a mug **from a named
side** (front, left or right). Three methods are compared:

- **A.** pick from there, without moving the base
- **B.** move to the spot with the best predicted success, then pick (its picking policy learns only from
  starts near the parking spot; A's learns from starts up to 20 cm off)
- **C.** one policy that moves the base and arm together

Every attempt starts where a navigation stack might leave the robot: near the mug, but 5, 15 or 30 cm
off the ideal parking spot. No method is given a map.

Part 1 varies how many different rooms the demonstrations cover (5 or 500, same total time). Part 2
gives the 500-room policies either 100 more demonstrations or 100 corrections of their own mistakes.

Two published claims are also checked in this setup. This is a test of the claims, not a replication
of the papers' systems: [Mobi-π](https://arxiv.org/abs/2505.23692) (small parking errors halve a
fixed-base policy's success, and re-parking wins most of it back) and
[I3L](https://arxiv.org/abs/2610.17748) (100 corrections beat 100 extra demonstrations).

**Status:** all code is in place. No results yet.

## Run

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    ./run_all.sh runs/tiny 1 --tiny      # every stage with very little data; at most 1 hour
    ./run_all.sh runs/full 12            # the whole study, unattended; at most 12 hours

`run_all.sh` runs the tests, checks the expert, runs the study and writes `results.md` and
`results.png`. Running it again carries on from the last finished piece.

    PYTHONPATH= .venv/bin/python -m pytest -q tests      # PYTHONPATH= hides ROS packages, if installed
    .venv/bin/python -m scripts.render 0 5 demo.mp4      # expert video: seed, obstacles, output

## How it works

| File | What it does |
|---|---|
| `kiwi/env.py` | simulator: room, robot, 50 observations, 9 actions |
| `kiwi/expert.py`, `kiwi/ik.py` | scripted expert that records demonstrations and corrections |
| `kiwi/learn.py` | behaviour cloning with a small network |
| `kiwi/rollout.py` | one episode of each kind, including the automatic takeover rule |
| `scripts/experiment.py` | the stages, in order |

## Simplifications to know about

- The base is a disc with velocity control in any direction. LeKiwi's three omni wheels are drawn but
  their rollers are not simulated, so wheel slip is not modelled.
- The robot sees exact object positions and simulated range readings, not camera images.
- The mug has one size and weight. Its handle is a small solid block.
- Method B gets 3,000 practice picks with no expert, which A and C do not. It drives in a straight line.
- The scripted expert uses a map to drive but keeps no memory between steps. FetchMan
  (arXiv 2608.17027) traces its imitation ceiling to an expert with hidden stages.

## Sources

- Arm: SO-101 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Apache-2.0
  (licence in `assets/robotstudio_so101/LICENSE`).
- Base dimensions: official [LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi) URDF, Apache-2.0.
