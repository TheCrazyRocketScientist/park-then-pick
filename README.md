# When does a combined base-and-arm policy beat parking first?

A small controlled study in MuJoCo. A LeKiwi-style robot is asked to pick up a mug **from a named
side** (front, left or right). Three methods are compared:

- **A.** park nearby, then pick
- **B.** park at a good spot, then pick
- **C.** one policy that moves the base and arm together

Part 1 varies how many different rooms the demonstrations cover. Part 2 compares extra demonstrations
with corrections of the policy's own mistakes.

**Status:** environment, scripted expert and pre-training checks. No policies have been trained yet.

## Run

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    PYTHONPATH= .venv/bin/python -m pytest -q tests      # PYTHONPATH= hides ROS packages, if installed
    .venv/bin/python -m scripts.check_gates 300 6        # episodes per condition, processes
    .venv/bin/python -m scripts.render 0 5 demo.mp4      # seed, obstacles, output

## Simplifications to know about

- The base is a disc with velocity control in any direction. LeKiwi's three omni wheels are drawn but
  their rollers are not simulated, so wheel slip is not modelled.
- The robot sees exact object positions and simulated range readings, not camera images.
- The mug has one size and weight. Its handle is a small solid block.
- The scripted expert uses a map to drive but keeps no memory between steps. FetchMan
  (arXiv 2608.17027) traces its imitation ceiling to an expert with hidden stages.

## Sources

- Arm: SO-101 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), Apache-2.0
  (licence in `assets/robotstudio_so101/LICENSE`).
- Base dimensions: official [LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi) URDF, Apache-2.0.
