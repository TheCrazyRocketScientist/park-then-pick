"""Save a video of the expert: python -m scripts.render SEED OBSTACLES out.mp4 (or a .png strip)."""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio
import mujoco
import numpy as np

from kiwi.env import Env
from kiwi.expert import Expert

seed, obstacles, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
env = Env()
expert = Expert(env)
env.reset(seed, obstacles, error=0.3)
expert.reset()
renderer = mujoco.Renderer(env.m, 360, 480)
cam = mujoco.MjvCamera()
cam.distance, cam.elevation, cam.azimuth = 1.7, -40, np.rad2deg(env.approach) + 120
cam.lookat[:] = [*env.mug_xy, 0.1]
frames, done, ok = [], False, False
while not done:
    _, done, ok = env.step(expert.act())
    renderer.update_scene(env.d, cam)
    frames.append(renderer.render().copy())
print(f"side={env.side} success={ok} steps={env.t}")
if out.endswith(".png"):
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
    imageio.imwrite(out, np.vstack([np.hstack(picks[:3]), np.hstack(picks[3:])]))
else:
    imageio.mimsave(out, frames, fps=10)
