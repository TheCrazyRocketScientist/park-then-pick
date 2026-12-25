"""Scripted expert. It keeps no memory: every action depends only on the current state, so a policy
that sees the same state can in principle copy it (FetchMan traces its imitation ceiling to an
expert whose hidden stage counter the policy could not observe).
"""
import heapq

import numpy as np

from .env import DQMAX, HOME, PARK, ROOM, VMAX, wrap
from .ik import IK

OVERLAP = 0.12  # start reaching this far from the parking spot, while still driving
REACH = [(0.20, 1.2), (0.33, 0.75), (0.46, 0.68)]  # (base-to-mug distance, reach angle): steeper when close
GRASP_Z = 0.05
DEPTH = 0.012  # how far past the mug's centre the fingertips go
HELD = (0.2, 1.0)  # finger angle when closed on the mug or its handle
JAW_OFFSET = 0.008  # the tip frame sits this far off the centre of a mug held in the jaws
PREGRASP = 0.09
MIN_TIP_STEP, MAX_TIP_STEP = 0.012, 0.04  # m per control step
CELL = 0.05


def toward(q, q_now):
    """Joint step as an action, scaled as a whole so the direction is kept."""
    a = (q - q_now) / DQMAX
    return a / max(1, np.abs(a).max())


class Expert:
    def __init__(self, env):
        self.e, self.ik = env, IK(env)

    def reset(self):
        """Distance-to-goal map over the room, used to drive around obstacles."""
        self.park = self.e.parking_pose(PARK)
        self.axis = np.arange(-ROOM, ROOM + 1e-6, CELL)
        X, Y = np.meshgrid(self.axis, self.axis, indexing="ij")
        clear = self.e.clearance(np.stack([X, Y], -1))
        clear = np.minimum(clear, np.hypot(X - self.e.mug_xy[0], Y - self.e.mug_xy[1]) - 0.27)
        n = len(self.axis)
        cost = 1 + 4 * np.clip(0.12 - clear, 0, None) / 0.12
        self.field = np.full((n, n), np.inf)
        start = tuple(np.abs(self.axis[:, None] - self.park[:2]).argmin(0))
        self.field[start], heap = 0, [(0.0, start)]
        while heap:
            f, (i, j) = heapq.heappop(heap)
            if f > self.field[i, j]:
                continue
            for a, b in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                k, l = i + a, j + b
                if 0 <= k < n and 0 <= l < n and clear[k, l] > 0.02:
                    g = f + CELL * np.hypot(a, b) * cost[k, l]
                    if g < self.field[k, l]:
                        self.field[k, l] = g
                        heapq.heappush(heap, (g, (k, l)))
        self.reachable = np.isfinite(self.field)

    def _waypoint(self, xy):
        """Best cell within a short look-ahead, or the parking spot once it is close."""
        if np.linalg.norm(xy - self.park[:2]) < 0.12:
            return self.park[:2]
        X, Y = np.meshgrid(self.axis, self.axis, indexing="ij")
        dist = np.hypot(X - xy[0], Y - xy[1])
        score = np.where(dist < 0.13, self.field + dist, np.inf)
        if not np.isfinite(score).any():
            score = np.where(np.isfinite(self.field), dist, np.inf)
        i, j = np.unravel_index(score.argmin(), score.shape)
        return np.array([self.axis[i], self.axis[j]])

    def drive(self):
        base = self.e.base
        err = self._waypoint(base[:2]) - base[:2]
        c, s = np.cos(base[2]), np.sin(base[2])
        v = 2.5 * np.array([c * err[0] + s * err[1], -s * err[0] + c * err[1]])
        v *= min(1, VMAX[0] / (np.linalg.norm(v) + 1e-9))
        return np.array([*(v / VMAX[:2]), 2.5 * wrap(self.park[2] - base[2]) / VMAX[2]])

    def arm(self):
        """Arm and gripper command for the current base pose."""
        e = self.e
        x, y, yaw = e.base
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        mug, tip = R @ (e.mug - [x, y, 0]), R @ (e.tip - [x, y, 0])
        heading = np.arctan2(mug[1], mug[0] - 0.067)
        ahead = np.array([np.cos(heading), np.sin(heading), 0])
        across = np.array([-np.sin(heading), np.cos(heading), 0])
        pitch = np.interp(np.hypot(mug[0], mug[1]), *zip(*REACH))
        point = np.cos(pitch) * ahead - [0, 0, np.sin(pitch)]
        # Keep the fixed finger away from the handle by turning the jaws over when needed.
        handle = -(R @ e.d.xmat[e.mug_body].reshape(3, 3)[:, 0])
        flip = handle @ across > 0.3
        offset = -JAW_OFFSET if flip else JAW_OFFSET
        grasp = np.array([mug[0], mug[1], mug[2] - 0.045 + GRASP_Z]) + offset * across + DEPTH * point
        commanded = self.ik.tip(e.q_target)  # plan from here: the real arm lags behind it
        err = commanded - grasp
        roll_error = abs(e.d.qpos[e.arm_q[4]] - (1.62 if flip else -1.52))
        lag = np.linalg.norm(commanded - tip)
        off_line = np.linalg.norm(err - (err @ point) * point) + 0.05 * max(0, roll_error - 0.15) + 0.5 * lag
        closed = e.d.ctrl[e.act_grip] < 0
        if np.linalg.norm(tip - grasp) < (0.035 if closed else 0.008):
            held = closed and HELD[0] < e.d.qpos[e.grip_q] < HELD[1] and abs(e.d.qvel[e.grip_v]) < 0.3
            target = np.array([*grasp[:2], 0.2]) if held else commanded  # stay still while the fingers close
            open_ = -1.0
        else:
            # Funnel: the further the tip is off the approach line, the further back it aims.
            target = grasp - np.clip(5 * (off_line - 0.008), 0, PREGRASP) * point
            open_ = 1.0
        if mug[2] < 0.06 and np.linalg.norm(tip - grasp) > PREGRASP + 0.05:  # far away: swing the joints to just above the pre-grasp
            q, pos_err, _ = self.ik.solve(grasp - PREGRASP * point + [0, 0, 0.05], pitch, flip, e.q_target)
            return np.append(toward(q, e.q_target), 1.0), pos_err
        step = target - commanded
        speed = np.clip(0.4 * np.linalg.norm(tip - grasp), MIN_TIP_STEP, MAX_TIP_STEP)  # slow down near the mug
        target = commanded + step * min(1, speed / (np.linalg.norm(step) + 1e-9))  # keeps the path straight
        q, pos_err, _ = self.ik.solve(target, pitch, flip, e.q_target)
        return np.append(toward(q, e.q_target), open_), pos_err

    def act(self):
        """Drive and pick, starting to reach before the base has arrived."""
        base = self.e.base
        off, turn = np.linalg.norm(base[:2] - self.park[:2]), abs(wrap(base[2] - self.park[2]))
        if self.e.mug[2] > 0.06 or self.e.d.ctrl[self.e.act_grip] < 0:
            return self.act_parked()
        if off < OVERLAP and turn < 0.5:
            return np.concatenate([self.drive(), self.arm()[0]])
        return np.concatenate([self.drive(), np.append(toward(HOME, self.e.q_target), 1.0)])

    def act_parked(self):
        """Pick without moving the base, from wherever it stands."""
        return np.concatenate([np.zeros(3), self.arm()[0]])
