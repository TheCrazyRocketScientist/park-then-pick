"""Inverse kinematics for the 5-joint arm: tip position + downward pitch, jaws opening sideways."""
import mujoco
import numpy as np

from .env import SHOULDER_FORWARD

SEED = np.array([0.0, -1.6, 1.5, 0.9, 0.0])  # elbow-up start, picks one of the arm's solutions


class IK:
    def __init__(self, env):
        self.e, self.d = env, mujoco.MjData(env.m)

    def tip(self, q):
        """Tip position in the base frame for arm joints q."""
        self.d.qpos[:] = 0
        self.d.qpos[self.e.arm_q] = q
        mujoco.mj_kinematics(self.e.m, self.d)
        return self.d.site_xpos[self.e.site].copy()

    def solve(self, target, pitch, flip=False, q_now=None):
        """Solve from the standard start, and from q_now if that fails. See _solve."""
        best = self._solve(target, pitch, flip, SEED)
        if best[1] > 0.003 and q_now is not None:
            best = min(best, self._solve(target, pitch, flip, q_now), key=lambda r: r[1])
        return best

    def _solve(self, target, pitch, flip, start, iters=60):
        """target: tip position in the base frame; pitch: rad below horizontal; flip: turn the jaws over.
        Returns (q, position error, pitch error)."""
        e, d = self.e, self.d
        d.qpos[:] = 0
        q = start.copy()
        q[0] = -np.arctan2(target[1], target[0] - SHOULDER_FORWARD)
        q[4] = 1.62 if flip else -1.52
        jp, jr = np.zeros((3, e.m.nv)), np.zeros((3, e.m.nv))
        for _ in range(iters):
            d.qpos[e.arm_q] = q
            mujoco.mj_kinematics(e.m, d)
            mujoco.mj_comPos(e.m, d)
            R = d.site_xmat[e.site].reshape(3, 3)
            point, jaw = R[:, 0], R[:, 2]
            err = np.concatenate([target - d.site_xpos[e.site], [0.1 * (-np.sin(pitch) - point[2]), -0.1 * jaw[2]]])
            if np.abs(err).max() < 5e-4:
                break
            mujoco.mj_jacSite(e.m, d, jp, jr, e.site)
            w = jr[:, e.arm_v]
            J = np.vstack([jp[:, e.arm_v], 0.1 * np.cross(w.T, point)[:, 2], 0.1 * np.cross(w.T, jaw)[:, 2]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(5), err)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), *e.arm_range.T)
        return q, np.linalg.norm(err[:3]), abs(err[3]) * 10
