"""LeKiwi-style mobile manipulator in one random room: reach a mug from a requested side and lift it.

The base is a planar disc with x/y/yaw velocity control. Dimensions come from the official
LeKiwi URDF; the omni-wheel rollers are not simulated.
"""
from pathlib import Path

import mujoco
import numpy as np

ARM_XML = Path(__file__).parent.parent / "assets/robotstudio_so101/so101.xml"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIDES = ["front", "left", "right"]
SIDE_ANGLE = {"front": 0.0, "left": np.pi / 2, "right": -np.pi / 2}

BASE_RADIUS = 0.15
PARK = 0.34  # preferred base-to-mug distance
MIN_DISTANCE = 0.24  # closer than this the chassis is about to touch the mug
SHOULDER_FORWARD = 0.067  # shoulder pan axis, ahead of the base centre
SHOULDER_HEIGHT = 0.152
MUG_RADIUS, MUG_HEIGHT = 0.026, 0.09
ROOM = 1.2  # half-width
MAX_OBSTACLES = 6
DT = 0.1  # control period
MAX_STEPS = 120
LIFT = 0.10
SIDE_TOLERANCE = np.deg2rad(35)
N_RAYS = 24
RAY_RANGE = 1.5
HOME = np.array([0.0, -1.7, 1.03, -1.2, 0.0])  # tucked above the base for driving
GRIP_OPEN, GRIP_CLOSED = 1.2, -0.17
VMAX = np.array([0.25, 0.25, 1.2])
DQMAX = 0.15  # rad per control step


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def build_model():
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
    world, box = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX
    cyl = mujoco.mjtGeom.mjGEOM_CYLINDER
    world.add_light(pos=[0, 0, 3], dir=[0, 0, -1])
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.8, 0.8, 0.78, 1])
    for i, (x, y) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1)]):
        size = [0.02, ROOM, 0.1] if x else [ROOM, 0.02, 0.1]
        world.add_geom(name=f"wall{i}", type=box, pos=[x * ROOM, y * ROOM, 0.1], size=size, rgba=[0.6, 0.6, 0.65, 1])
    for i in range(MAX_OBSTACLES):
        b = world.add_body(name=f"obstacle{i}", mocap=True)
        b.add_geom(name=f"obstacle{i}", type=box, size=[0.08, 0.08, 0.15], rgba=[0.35, 0.45, 0.7, 1])

    mug = world.add_body(name="mug", pos=[0, 0, MUG_HEIGHT / 2])
    mug.add_freejoint(name="mug")
    grip = dict(condim=4, friction=[1, 0.01, 0.001], rgba=[0.85, 0.3, 0.2, 1])
    mug.add_geom(name="mug", type=cyl, size=[MUG_RADIUS, MUG_HEIGHT / 2, 0], mass=0.08, **grip)
    mug.add_geom(name="handle", type=box, pos=[-MUG_RADIUS - 0.012, 0, 0], size=[0.014, 0.004, 0.022], mass=0.01, **grip)

    base = world.add_body(name="base")
    for name, kind, axis in [("base_x", "SLIDE", [1, 0, 0]), ("base_y", "SLIDE", [0, 1, 0]), ("base_yaw", "HINGE", [0, 0, 1])]:
        base.add_joint(name=name, type=getattr(mujoco.mjtJoint, f"mjJNT_{kind}"), axis=axis)
    base.add_geom(name="chassis", type=cyl, pos=[0, 0, 0.055], size=[BASE_RADIUS, 0.03, 0], mass=2.0, rgba=[0.2, 0.2, 0.22, 1])
    for a in np.deg2rad([60, 180, 300]):
        base.add_geom(type=cyl, pos=[0.126 * np.cos(a), 0.126 * np.sin(a), 0.051], size=[0.05, 0.012, 0], mass=0.2,
                      quat=[np.cos(np.pi / 4), -np.sin(np.pi / 4) * np.sin(a), np.sin(np.pi / 4) * np.cos(a), 0],
                      contype=0, conaffinity=0, rgba=[0.1, 0.1, 0.1, 1])
    mount = base.add_frame(pos=[SHOULDER_FORWARD - 0.0388353, 0, SHOULDER_HEIGHT - 0.0624])
    arm = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.attach(arm, prefix="", suffix="_arm", frame=mount)
    for name, kv, force in [("base_x", 200, 60), ("base_y", 200, 60), ("base_yaw", 10, 6)]:
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_velocity(kv=kv)
        act.forcelimited, act.forcerange = True, [-force, force]
    return spec.compile()


class Env:
    def __init__(self):
        self.m = build_model()
        self.d = mujoco.MjData(self.m)
        m = self.m
        jid = lambda n: m.joint(n).id
        self.arm_q = np.array([m.jnt_qposadr[jid(n + "_arm")] for n in ARM_JOINTS])
        self.arm_v = np.array([m.jnt_dofadr[jid(n + "_arm")] for n in ARM_JOINTS])
        self.arm_range = np.array([m.jnt_range[jid(n + "_arm")] for n in ARM_JOINTS])
        self.grip_q = m.jnt_qposadr[jid("gripper_arm")]
        self.grip_v = m.jnt_dofadr[jid("gripper_arm")]
        self.base_q = np.array([m.jnt_qposadr[jid(n)] for n in ("base_x", "base_y", "base_yaw")])
        self.mug_q = m.jnt_qposadr[jid("mug")]
        self.act_arm = np.array([m.actuator(n + "_arm").id for n in ARM_JOINTS])
        self.act_grip = m.actuator("gripper_arm").id
        self.act_base = np.array([m.actuator(n).id for n in ("base_x", "base_y", "base_yaw")])
        self.site = m.site("gripperframe_arm").id
        self.mug_body = m.body("mug").id
        self.chassis = m.geom("chassis").id
        self.static = {g for g in range(m.ngeom) if m.geom(g).name.startswith(("wall", "obstacle"))}
        base_id = m.body("base").id
        self.robot = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == base_id}

    # --- scene -----------------------------------------------------------------
    def reset(self, seed, n_obstacles=None, room=None, start=None, error=0.0):
        """`room` fixes the obstacle layout and `seed` everything else (mug, side, start pose).

        n_obstacles None: the room decides (0 to 6). The base starts `error` metres off the parking
        spot, where a navigation stack might leave it, unless `start` = (x, y, yaw) is given."""
        room_rng = np.random.default_rng([1, seed if room is None else room])
        rng = np.random.default_rng([2, seed])
        n = room_rng.integers(MAX_OBSTACLES + 1) if n_obstacles is None else n_obstacles
        mujoco.mj_resetData(self.m, self.d)
        self.obstacles = np.zeros((0, 2))
        while len(self.obstacles) < n:
            p = room_rng.uniform(-0.85, 0.85, 2)
            if all(np.linalg.norm(p - o) > 0.25 for o in self.obstacles):
                self.obstacles = np.vstack([self.obstacles, p])
        self.side = SIDES[rng.integers(3)]
        while True:  # a mug with room to park on the requested side
            self.mug_xy, self.mug_yaw = rng.uniform(-0.5, 0.5, 2), rng.uniform(-np.pi, np.pi)
            self.approach = wrap(self.mug_yaw + SIDE_ANGLE[self.side])  # direction from mug to robot
            if self.clearance(self.mug_xy) + BASE_RADIUS > 0.08 and self.clearance(self.parking_pose(PARK)[:2]) > 0.04:
                break
        if start is None:
            start = self._start_near_parking(rng, error)
        n_obstacles = n
        for i in range(MAX_OBSTACLES):
            x, y = self.obstacles[i][:2] if i < n_obstacles else (10 + i, 10)
            self.d.mocap_pos[i] = [x, y, 0.15]
        q = self.d.qpos
        q[self.mug_q:self.mug_q + 7] = [*self.mug_xy, MUG_HEIGHT / 2, np.cos(self.mug_yaw / 2), 0, 0, np.sin(self.mug_yaw / 2)]
        q[self.base_q] = start
        q[self.arm_q] = HOME
        q[self.grip_q] = GRIP_OPEN
        self.d.ctrl[self.act_arm], self.d.ctrl[self.act_grip] = HOME, GRIP_OPEN
        self.q_target = HOME.copy()
        self.t, self.collided, self.side_ok, self.tipped = 0, False, False, False
        mujoco.mj_forward(self.m, self.d)
        return self.obs()

    def parking_pose(self, distance, lateral=0.0, yaw_error=0.0):
        """Base pose at `distance` from the mug on the requested side, facing it."""
        u = np.array([np.cos(self.approach), np.sin(self.approach)])
        xy = self.mug_xy + distance * u + lateral * np.array([-u[1], u[0]])
        return np.array([*xy, wrap(self.approach + np.pi + yaw_error)])

    def clearance(self, xy):
        """Distance from the base's edge to the closest wall or obstacle (negative = overlapping)."""
        xy = np.asarray(xy, float)
        c = ROOM - 0.02 - np.abs(xy).max(-1)
        for o in self.obstacles:
            c = np.minimum(c, np.linalg.norm(np.maximum(np.abs(xy - o) - 0.08, 0), axis=-1))
        return c - BASE_RADIUS

    def _start_near_parking(self, rng, error):
        while True:
            a = rng.uniform(-np.pi, np.pi)
            pose = self.parking_pose(PARK + error * np.cos(a), error * np.sin(a), rng.uniform(-1, 1) * min(error, 0.3))
            if np.linalg.norm(pose[:2] - self.mug_xy) > MIN_DISTANCE and self.clearance(pose[:2]) > 0.03:
                return pose

    # --- state -----------------------------------------------------------------
    @property
    def base(self):
        return self.d.qpos[self.base_q].copy()

    @property
    def mug(self):
        return self.d.xpos[self.mug_body].copy()

    @property
    def tip(self):
        return self.d.site_xpos[self.site].copy()

    def scan(self):
        """Lidar-like distances to walls and obstacles, computed from the 2D layout."""
        x, y, yaw = self.base
        a = yaw + np.arange(N_RAYS) * 2 * np.pi / N_RAYS
        u = np.stack([np.cos(a), np.sin(a)], 1)
        u = np.where(np.abs(u) < 1e-9, 1e-9, u)
        p = np.array([x, y])
        best = np.where(u > 0, (ROOM - p) / u, (-ROOM - p) / u).min(1)
        for o in self.obstacles:
            t1, t2 = (o - 0.08 - p) / u, (o + 0.08 - p) / u
            near, far = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
            best = np.where((near <= far) & (near > 0), np.minimum(best, near), best)
        return np.clip(best, 0, RAY_RANGE)

    def obs(self):
        x, y, yaw = self.base
        c, s = np.cos(yaw), np.sin(yaw)
        to_base = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        origin = np.array([x, y, 0])
        mug, tip = to_base @ (self.mug - origin), to_base @ (self.tip - origin)
        rel = wrap(self.approach - yaw)
        return np.concatenate([
            mug, tip, mug - tip, [np.sin(rel), np.cos(rel)],
            self.d.qpos[self.arm_q], [self.d.qpos[self.grip_q], self.d.qvel[self.grip_v]], self.q_target, [self.d.ctrl[self.act_grip]],
            self.scan(), (to_base @ self.d.xmat[self.mug_body].reshape(3, 3)[:, 0])[:2],  # last: which way the mug is turned (its handle)
        ]).astype(np.float32)

    # --- control ---------------------------------------------------------------
    def step(self, action):
        """action in [-1, 1]: base velocity (3, robot frame), arm joint change (5), gripper (1, >0 opens)."""
        action = np.clip(action, -1, 1)
        v = action[:3] * VMAX
        self.q_target = np.clip(self.q_target + action[3:8] * DQMAX, *self.arm_range.T)
        self.d.ctrl[self.act_arm] = self.q_target
        self.d.ctrl[self.act_grip] = GRIP_OPEN if action[8] > 0 else GRIP_CLOSED
        for _ in range(round(DT / self.m.opt.timestep)):
            yaw = self.d.qpos[self.base_q[2]]
            c, s = np.cos(yaw), np.sin(yaw)
            self.d.ctrl[self.act_base] = [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]]
            mujoco.mj_step(self.m, self.d)
            self.collided |= self._hits_scene()
        self.t += 1
        lifted = self.mug[2] - MUG_HEIGHT / 2 > LIFT
        if not lifted and self.mug[2] - MUG_HEIGHT / 2 < 0.02:  # side is judged while the mug is still down
            d = self.base[:2] - self.mug[:2]
            self.side_ok = abs(wrap(np.arctan2(d[1], d[0]) - self.approach)) < SIDE_TOLERANCE
        success = bool(lifted and self.side_ok and not self.collided)
        self.tipped = not lifted and self.d.xmat[self.mug_body][8] < 0.5 and self.mug[2] < 0.06
        done = success or lifted or self.collided or self.tipped or self.t >= MAX_STEPS
        return self.obs(), done, success

    def _hits_scene(self):
        for g1, g2 in self.d.contact.geom[: self.d.ncon]:
            if (g1 in self.static and g2 in self.robot) or (g2 in self.static and g1 in self.robot):
                return True
        return False
