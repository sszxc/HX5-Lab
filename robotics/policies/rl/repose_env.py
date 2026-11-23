"""ADEPT-style hand-only reposing pretraining (MJX-Warp): palm-up HX5 moves a random primitive (box / cylinder /
sphere, size per world) to a goal pose. Reward = reach + keypoint goal term gated by thumb + finger contact.
An ADR level (0..50, set by the trainer in info['adr']) ramps gravity, goal angle, goal sharpness, success
tolerance and physics DR. Dict obs: 'state' (noisy actor), 'privileged_state' (critic). Episodes auto-reset.
gate_goal=False pays the goal term without the contact gate (gate = 0.5 bonus); consecutive=True adds keypoint
progress + a success bonus and samples a new goal from the current orientation on each success.
min_ang: smallest goal rotation (rad), so no goal is already solved at reset.
Metrics goal_hit / goal_try feed the trainer's ADR (success rate per goal attempt)."""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

from robotics.sim import scene

PALM_X = 0.021                            # palm surface height in the hand frame (x = palm normal)
P0 = np.array([PALM_X, 0.0, 0.05])         # palm reference point (hand frame): obs positions are relative to it
SPAWN_X = 0.03                             # object bottom at reset: just above the knuckle tops (flat hand)
FINGER_ROOTS = ("finger_r_link1", "finger_r_link5", "finger_r_link9", "finger_r_link13", "finger_r_link17")
TIPS = ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")
KP = 0.04 * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)  # keypoint cube
SHAPE_P = (0.5, 0.3, 0.2)                  # box, cylinder, sphere
DENSITY = (300.0, 700.0)                   # kg/m^3 (wood-like); 50 mm cube ~ 40-90 g
EP_LEN = 200                               # control steps (10 s)
CON_PER_WORLD, CCD_PER_WORLD, NJ_PER_WORLD = 64, 24, 400
TAU_MAX = 0.387                            # hand actuator force limit (Nm): current-proxy obs = force / TAU_MAX
GATE_N = 1.0                               # contact gate threshold (N)
# physics DR at full width (w_dr = 1); interpolated from nominal by the ADR level
DR = dict(fric=(0.6, 1.2), kp=(0.7, 1.3), damp=(0.5, 2.0), arm=(0.5, 2.0), floss=0.01, q_bias=0.05,
          tau=(0.8, 1.2), delay=(0.4, 0.2), kick_p=0.02, kick=0.1)


def knobs(L):
    """ADR level (0..50) -> gravity scale, max goal angle (rad), goal sharpness, success tol (m), DR width."""
    L = jnp.asarray(L, jnp.float32)
    return dict(g=jnp.minimum(1.0, L / 20), ang=0.4 + (jnp.pi - 0.4) * jnp.minimum(1.0, L / 30),
                alpha=15.0 + 15.0 * L / 50, tol=0.04 - 0.02 * L / 50, w=jnp.clip((L - 25) / 25, 0.0, 1.0))


def qmul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qconj(q):
    return q * jnp.array([1.0, -1, -1, -1])


def qmat(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def qaxis(axis_angle):
    th = jnp.linalg.norm(axis_angle) + 1e-9
    return jnp.concatenate([jnp.cos(th / 2)[None], jnp.sin(th / 2) * axis_angle / th])


def canon(q):
    return q * jnp.where(q[0] < 0, -1.0, 1.0)


def support(shape, size, d):
    """Half extent of the object along unit direction d (object frame)."""
    box = jnp.sum(size * jnp.abs(d))
    cyl = size[0] * jnp.linalg.norm(d[:2]) + size[2] * jnp.abs(d[2])
    return jnp.select([shape == 0, shape == 1], [box, cyl], size[0])


def surf_dist(shape, size, p):
    """Signed distance from points p (k, 3; object frame) to the object surface."""
    q = jnp.abs(p) - size
    box = jnp.linalg.norm(jnp.maximum(q, 0), axis=-1) + jnp.minimum(q.max(-1), 0)
    c = jnp.stack([jnp.linalg.norm(p[:, :2], axis=-1) - size[0], jnp.abs(p[:, 2]) - size[2]], -1)
    cyl = jnp.linalg.norm(jnp.maximum(c, 0), axis=-1) + jnp.minimum(c.max(-1), 0)
    return jnp.select([shape == 0, shape == 1], [box, cyl], jnp.linalg.norm(p, axis=-1) - size[0])


def sample_object(rng):
    """-> shape id, size (3; box half extents / cyl (r, r, half length) / sphere (r, r, r)), density."""
    k = jax.random.split(rng, 7)
    u = lambda key, lo, hi, shape=(): jax.random.uniform(key, shape, minval=lo, maxval=hi)
    shape = jax.random.choice(k[0], 3, p=jnp.array(SHAPE_P))
    box = u(k[1], 0.02, 0.032) * u(k[2], 0.75, 1.25, (3,))
    box = jnp.minimum(box.at[jax.random.randint(k[3], (), 0, 3)].multiply(
        jnp.where(jax.random.uniform(k[4]) < 0.35, u(k[5], 1.6, 2.8), 1.0)), 0.07)
    r = u(k[6], 0.018, 0.032)
    cyl = jnp.array([r, r, u(jax.random.fold_in(k[6], 1), 0.018, 0.065)])
    sph = jnp.full(3, u(jax.random.fold_in(k[6], 2), 0.02, 0.032))
    size = jnp.select([shape == 0, shape == 1], [box, cyl], sph)
    return shape, size, u(jax.random.fold_in(k[0], 1), *DENSITY)


def mass_inertia(shape, size, rho):
    a, b, c = size
    m_box = rho * 8 * a * b * c
    i_box = m_box / 3 * jnp.array([b * b + c * c, a * a + c * c, a * a + b * b])
    m_cyl = rho * jnp.pi * a * a * 2 * c
    i_cyl = m_cyl * jnp.array([(3 * a * a + 4 * c * c) / 12, (3 * a * a + 4 * c * c) / 12, a * a / 2])
    m_sph = rho * 4 / 3 * jnp.pi * a ** 3
    m = jnp.select([shape == 0, shape == 1], [m_box, m_cyl], m_sph)
    return m, jnp.select([shape == 0, shape == 1], [i_box, i_cyl], jnp.full(3, 0.4 * m_sph * a * a))


def build_model(sim_dt=0.005):
    """Palm-up hand + one free object body with a box, a cylinder and a sphere geom (the inactive two shrink to
    0.1 mm inside the active one per world); finger / palm <-> object contact sensors. Returns (model, R, o)."""
    spec = scene.hand_only(pos=(0, 0, 0.3))
    b = spec.worldbody.add_body(name="obj", pos=[0.05, 0, 0.36])
    b.add_freejoint(name="obj")
    for name, t in (("obj_box", mujoco.mjtGeom.mjGEOM_BOX), ("obj_cyl", mujoco.mjtGeom.mjGEOM_CYLINDER),
                    ("obj_sph", mujoco.mjtGeom.mjGEOM_SPHERE)):
        b.add_geom(name=name, type=t, size=[0.025, 0.025, 0.025], condim=4, friction=[1, 0.01, 0.001],
                   rgba=[0.85, 0.65, 0.4, 1])
    b.mass, b.inertia, b.ipos, b.explicitinertial = 0.08, [3e-5] * 3, [0, 0, 0], True
    for f in FINGER_ROOTS:  # net contact force of each finger (subtree) and the palm body on the object
        spec.add_sensor(type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname=f,
                        reftype=mujoco.mjtObj.mjOBJ_BODY, refname="obj", intprm=[2, 3, 1])
    spec.add_sensor(type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_BODY, objname="hand_base",
                    reftype=mujoco.mjtObj.mjOBJ_BODY, refname="obj", intprm=[2, 3, 1])
    scene.add_hand_self_pairs(spec)
    m = spec.compile()
    for g in range(m.ngeom):  # only object <-> hand contacts (+ explicit hand self pairs)
        body = m.body(m.geom_bodyid[g]).name
        if body == "obj":
            m.geom_contype[g], m.geom_conaffinity[g] = 1, 0
        elif body == "world":
            m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
        elif m.geom_contype[g] or m.geom_conaffinity[g]:
            m.geom_contype[g], m.geom_conaffinity[g] = 0, 1
    m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = sim_dt, 5, 8
    m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    return m, d.body("hand_base").xmat.reshape(3, 3).copy(), d.body("hand_base").xpos.copy()


class ReposeEnv(Env):
    HIT_BONUS = 25.0   # consecutive mode: reward per goal reached
    CHAIN = False      # consecutive mode: next goal from the old goal (True) or from the current pose (False)

    def __init__(self, nworld, ctrl_dt=0.05, sim_dt=0.005, action_scale=0.15, windup=0.3, ramp=True,
                 gate_goal=True, consecutive=False, min_ang=0.8):
        self.nworld, self.action_scale, self.windup, self.ramp = nworld, action_scale, windup, ramp
        self.gate_goal, self.consecutive, self.min_ang = gate_goal, consecutive, min_ang
        self.mj_model, R, o = build_model(sim_dt)
        m = self.mj_model
        self.mjx_model = mjx.put_model(m, impl="warp")
        self.n_frames = int(round(ctrl_dt / sim_dt))
        self.R, self.o = jnp.array(R), jnp.array(o)
        qR = np.zeros(4)
        mujoco.mju_mat2Quat(qR, R.ravel())
        self.qR = jnp.array(qR)
        self.lo, self.hi = jnp.array(m.actuator_ctrlrange.T)
        self.geoms = jnp.array([m.geom(n).id for n in ("obj_box", "obj_cyl", "obj_sph")])
        self.body = m.body("obj").id
        self.tips = jnp.array([m.site(n).id for n in TIPS])
        hand = [g for g in range(m.ngeom) if m.geom_conaffinity[g] and m.body(m.geom_bodyid[g]).name != "obj"]
        self.hand_geoms = jnp.array(hand)
        self.m0 = {k: jnp.array(getattr(self.mjx_model, k)) for k in ("geom_size", "geom_aabb", "geom_rbound", "geom_friction",
                   "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm", "dof_damping",
                   "dof_armature", "dof_frictionloss")}

    @property
    def observation_size(self):
        return {"state": 184, "privileged_state": 204}

    @property
    def action_size(self):
        return 20

    @property
    def backend(self):
        return "mjx"

    # ---- per-world model ----
    def _model(self, info, g):
        m0, gs, w = self.m0, self.geoms, info["dr"]
        shape, size = info["shape"], info["size"]
        tiny = jnp.full(3, 1e-4)
        mj_size = jnp.stack([size, jnp.array([size[0], size[2], 0.0]), jnp.array([size[0], 0.0, 0.0])])
        rb = jnp.stack([jnp.linalg.norm(size), jnp.hypot(size[0], size[2]), size[0]])
        on = (jnp.arange(3) == shape)[:, None]
        sizes, aabb = jnp.where(on, mj_size, tiny), jnp.where(on, size, tiny)  # aabb half: (a,b,c) / (r,r,h) / r
        rbound = jnp.where(on[:, 0], rb, 2e-4)
        mass, inertia = mass_inertia(shape, size, info["rho"])
        fr = m0["geom_friction"].at[gs, 0].multiply(w["fric"]).at[self.hand_geoms, 0].multiply(w["fric"])
        gp = m0["actuator_gainprm"].at[:, 0].multiply(w["kp"])
        bp = m0["actuator_biasprm"].at[:, 1].multiply(w["kp"]).at[:, 2].multiply(jnp.sqrt(w["kp"]))
        return self.mjx_model.tree_replace({
            "geom_size": m0["geom_size"].at[gs].set(sizes), "geom_aabb": m0["geom_aabb"].at[gs, 1].set(aabb),
            "geom_rbound": m0["geom_rbound"].at[gs].set(rbound), "geom_friction": fr,
            "body_mass": m0["body_mass"].at[self.body].set(mass),
            "body_inertia": m0["body_inertia"].at[self.body].set(inertia),
            "actuator_gainprm": gp, "actuator_biasprm": bp,
            "dof_damping": m0["dof_damping"].at[:20].multiply(w["damp"]),
            "dof_armature": m0["dof_armature"].at[:20].multiply(w["arm"]),
            "dof_frictionloss": m0["dof_frictionloss"].at[:20].set(w["floss"]),
            "opt.gravity": jnp.array([0.0, 0.0, -9.81]) * g})

    def _sample_dr(self, rng, w):
        k = jax.random.split(rng, 9)
        u = lambda key, lo_hi, shape=(): jax.random.uniform(key, shape, minval=lo_hi[0], maxval=lo_hi[1])
        lu = lambda key, lo_hi, shape=(): jnp.exp(u(key, np.log(lo_hi), shape))
        mix = lambda x: 1 + w * (x - 1)  # w = 0: nominal, w = 1: full range
        uu = jax.random.uniform(k[6])
        return {"fric": mix(u(k[0], DR["fric"])), "kp": mix(u(k[1], DR["kp"], (20,))),
                "damp": mix(lu(k[2], DR["damp"], (20,))), "arm": mix(lu(k[3], DR["arm"], (20,))),
                "floss": w * u(k[4], (0.0, DR["floss"]), (20,)), "tau": mix(u(k[5], DR["tau"], (20,))),
                "q_bias": w * u(k[7], (-DR["q_bias"], DR["q_bias"]), (20,)),
                "delay": jnp.where(uu < w * DR["delay"][1], 2.0, jnp.where(uu < w * sum(DR["delay"]), 1.0, 0.0))}

    # ---- task hooks (overridden by downstream envs) ----
    def _knobs(self, L):
        return knobs(L)

    def _object(self, rng):
        return sample_object(rng)

    def _start_quat(self, rng):
        q = jax.random.normal(rng, (4,))
        return q / jnp.linalg.norm(q)

    def _goal_now(self, info, pw, qw):  # goal used this step (a downstream env may track the object)
        return info["goal_p"], info["goal_q"]

    # ---- frames ----
    def _hand(self, p):
        return (p - self.o) @ self.R - P0

    def _kp(self, pos, quat):
        return pos + KP @ qmat(quat).T

    def _e_kp(self, p, q, pg, qg):
        return jnp.linalg.norm(self._kp(p, q) - self._kp(pg, qg), axis=-1).mean()

    def _goal(self, rng, shape, size, q_from, L):
        """Goal: random rotation (angle in [min_ang, max(ADR max, min_ang + 0.4)]) of q_from, resting height of
        that orientation + 0-10 mm, +-10 mm in the palm plane."""
        k = jax.random.split(rng, 4)
        u = lambda key, lo, hi, shape=(): jax.random.uniform(key, shape, minval=lo, maxval=hi)
        ax = jax.random.normal(k[0], (3,))
        ang = self._knobs(L)["ang"]
        hi = jnp.maximum(ang, self.min_ang + 0.4) if self.min_ang > 0 else ang
        qg = qmul(qaxis(ax / jnp.linalg.norm(ax) * u(k[1], self.min_ang, hi)), q_from)
        hg = support(shape, size, qmat(qg).T @ self.R[:, 0])
        return self.o + self.R @ (P0 + jnp.array([hg + u(k[2], 0.0, 0.01), *u(k[3], -0.01, 0.01, (2,))])), qg

    def _init(self, rng, L):
        """New episode: flat hand, random object dropped above the palm, goal = random rotation of the start."""
        kn = self._knobs(L)
        k = jax.random.split(rng, 10)
        u = lambda key, lo, hi, shape=(): jax.random.uniform(key, shape, minval=lo, maxval=hi)
        hand_q = jnp.clip(0.03 * jax.random.normal(k[0], (20,)), self.lo, self.hi)
        shape, size, rho = self._object(k[1])
        q0 = self._start_quat(k[2])
        h0 = support(shape, size, qmat(q0).T @ self.R[:, 0])  # along the palm normal
        p0 = self.o + self.R @ (P0 + jnp.array([SPAWN_X - PALM_X + h0, *u(k[3], -0.01, 0.01, (2,))]))
        pg, qg = self._goal(k[4], shape, size, q0, L)
        qpos = jnp.concatenate([hand_q, p0, q0])
        info = {"rng": k[8], "shape": shape, "size": size, "rho": rho, "goal_p": pg, "goal_q": qg,
                "e_prev": self._e_kp(p0, q0, pg, qg),
                "dr": self._sample_dr(k[9], kn["w"]), "ctrl": hand_q, "abuf": jnp.zeros((2, 20)),
                "last_a": jnp.zeros(20), "t": jnp.zeros((), jnp.int32), "reached": jnp.zeros(()),
                "o_bias": 0.001 * jax.random.normal(jax.random.fold_in(k[3], 1), (3,))}
        return qpos, info

    def _obs(self, data, info, rng):
        k = jax.random.split(rng, 6)
        shape, size, dr = info["shape"], info["size"], info["dr"]
        q, qd = data.qpos[:20], data.qvel[:20]
        tau = data.actuator_force / TAU_MAX
        tips = jax.vmap(self._hand)(data.site_xpos[self.tips])
        pw, qw = data.qpos[20:23], data.qpos[23:27]
        p, qh = self._hand(pw), canon(qmul(qconj(self.qR), qw))
        kp = jax.vmap(self._hand)(self._kp(pw, qw))
        pg, qg = self._hand(info["goal_p"]), canon(qmul(qconj(self.qR), info["goal_q"]))
        kpg = jax.vmap(self._hand)(self._kp(info["goal_p"], info["goal_q"]))
        onehot = jax.nn.one_hot(shape, 3)
        g = self._knobs(info["adr"])["g"][None]
        clean = jnp.concatenate([q, 0.1 * qd, info["ctrl"], tau, info["last_a"], 10 * tips.ravel(), 10 * p, qh,
                                 10 * kp.ravel(), 10 * pg, qg, 10 * (kpg - kp).ravel(), onehot, 10 * size, g])
        # actor: joint noise + zero offset, scaled/noisy current, noisy object pose (per-episode position bias)
        pn = pw + info["o_bias"] + 0.002 * jax.random.normal(k[0], (3,))
        qn = qmul(qaxis(0.05 * jax.random.normal(k[1], (3,))), qw)
        kpn = jax.vmap(self._hand)(self._kp(pn, qn))
        noisy = jnp.concatenate([
            q + dr["q_bias"] + 0.005 * jax.random.normal(k[2], (20,)),
            0.1 * (qd + 0.1 * jax.random.normal(k[3], (20,))), info["ctrl"] + dr["q_bias"],
            tau * dr["tau"] + 0.03 * jax.random.normal(k[4], (20,)), info["last_a"],
            10 * (tips.ravel() + 0.002 * jax.random.normal(k[5], (15,))), 10 * self._hand(pn),
            canon(qmul(qconj(self.qR), qn)), 10 * kpn.ravel(), 10 * pg, qg, 10 * (kpg - kpn).ravel(), onehot,
            10 * size, g])
        f = jnp.linalg.norm(data.sensordata.reshape(6, 3), axis=-1)
        vel = jnp.concatenate([data.qvel[20:23] @ self.R, 0.1 * data.qvel[23:26]])
        drv = jnp.stack([dr["fric"] - 1, dr["kp"].mean() - 1, jnp.log(dr["damp"]).mean(), dr["delay"] / 2,
                         10 * jnp.abs(dr["q_bias"]).mean(), info["rho"] / 1000])
        priv = jnp.concatenate([clean, vel, jnp.log1p(f), drv, (info["adr"] / 50)[None], (info["t"] / EP_LEN)[None]])
        return {"state": noisy, "privileged_state": priv}

    def reset(self, rng, adr=0.0):
        qpos, info = self._init(rng, adr)
        info["adr"] = jnp.asarray(adr, jnp.float32)
        data = mjx.make_data(self.mj_model, impl="warp", naconmax=self.nworld * CON_PER_WORLD,
                              naccdmax=self.nworld * CCD_PER_WORLD, njmax=NJ_PER_WORLD)
        data = mjx.forward(self._model(info, self._knobs(adr)["g"]), data.replace(qpos=qpos, ctrl=qpos[:20]))
        obs = self._obs(data, info, jax.random.fold_in(rng, 7))
        z = jnp.zeros(())
        metrics = {"ep_end": z, "success": z, "reached": z, "dropped": z, "e_kp": z, "gate": z, "thumb": z,
                   "nfing": z, "trunc": z, "goal_hit": z, "goal_try": z}
        return State(data, obs, z, z, metrics, info)

    def step(self, state, action):
        data, info = state.pipeline_state, state.info
        L = info["adr"]
        kn = self._knobs(L)
        rng, k_kick, k_obs, k_new = jax.random.split(info["rng"], 4)
        dr = info["dr"]
        a = jnp.clip(action, -1.0, 1.0)
        ab = info["abuf"]
        used = jnp.where(dr["delay"] > 1.5, ab[1], jnp.where(dr["delay"] > 0.5, ab[0], a))
        cmd = info["ctrl"] + self.action_scale * used
        if self.windup is not None:
            cmd = jnp.clip(cmd, data.qpos[:20] - self.windup, data.qpos[:20] + self.windup)
        cmd = jnp.clip(cmd, self.lo, self.hi)
        mdl = self._model(info, kn["g"])
        kk = jax.random.split(k_kick, 2)
        kick = (jax.random.uniform(kk[0]) < kn["w"] * DR["kick_p"]) * DR["kick"] * jax.random.normal(kk[1], (3,))
        c0 = data.ctrl
        data = data.replace(ctrl=cmd, qvel=data.qvel.at[20:23].add(kick))
        if self.ramp:  # the real trajectory controller interpolates to each new target over one control step
            sub = lambda i, d: mjx.step(mdl, d.replace(ctrl=c0 + (i + 1) / self.n_frames * (cmd - c0)))
        else:
            sub = lambda _, d: mjx.step(mdl, d)
        data = jax.lax.fori_loop(0, self.n_frames, sub, data)

        # reward (ADEPT): reach + keypoint goal term (gated by thumb + finger contact) + gate bonus
        pw, qw = data.qpos[20:23], data.qpos[23:27]
        goal_p, goal_q = self._goal_now(info, pw, qw)
        e_kp = self._e_kp(pw, qw, goal_p, goal_q)
        tips_o = (data.site_xpos[self.tips] - pw) @ qmat(qw)
        d_h = jnp.maximum(surf_dist(info["shape"], info["size"], tips_o), 0.0).max()
        f = jnp.linalg.norm(data.sensordata.reshape(6, 3), axis=-1)
        gate = (f[0] > GATE_N) & (f[1:5].max() > GATE_N)
        goal_r = 5.0 * jnp.exp(-kn["alpha"] * e_kp) * (gate if self.gate_goal else 1.0)
        reward = (jnp.exp(-10.0 * d_h) + goal_r + (0.01 if self.gate_goal else 0.5) * gate
                  - 0.001 * jnp.sum(a ** 2))
        ph = self._hand(pw)
        nan = ~jnp.isfinite(data.qpos).all() | ~(jnp.abs(data.qvel) < 1e3).all()  # diverged (inf / NaN / blow-up)
        dropped = (jnp.linalg.norm(ph) > 0.12) | (ph[0] < 0.0) | nan
        t = info["t"] + 1
        trunc = (t >= EP_LEN) & ~dropped
        end = dropped | trunc
        reached = jnp.maximum(info["reached"], (e_kp < kn["tol"]).astype(jnp.float32))
        success = trunc & (e_kp < kn["tol"])
        e_prev = e_kp
        if self.consecutive:  # progress (+-0.5 per step at 5 mm) + bonus, then a new goal from here
            hit = (e_kp < kn["tol"]) & ~dropped
            reward = reward + 100.0 * jnp.clip(info["e_prev"] - e_kp, -0.005, 0.005) + self.HIT_BONUS * hit
            q_from = info["goal_q"] if self.CHAIN else qw
            pg2, qg2 = self._goal(jax.random.fold_in(k_new, 1), info["shape"], info["size"], q_from, L)
            goal_p, goal_q = jnp.where(hit, pg2, goal_p), jnp.where(hit, qg2, goal_q)
            e_prev = self._e_kp(pw, qw, goal_p, goal_q)
            goal_hit, goal_try = hit, hit.astype(jnp.float32) + end
        else:
            goal_hit, goal_try = success, end
        metrics = {"ep_end": end.astype(jnp.float32), "success": success.astype(jnp.float32),
                   "reached": reached * end, "dropped": (dropped & ~nan).astype(jnp.float32), "e_kp": e_kp,
                   "gate": gate.astype(jnp.float32), "thumb": (f[0] > GATE_N).astype(jnp.float32),
                   "nfing": (f[:5] > GATE_N).sum().astype(jnp.float32), "trunc": trunc.astype(jnp.float32),
                   "goal_hit": goal_hit.astype(jnp.float32), "goal_try": goal_try.astype(jnp.float32)}
        info = {**info, "rng": rng, "ctrl": cmd, "abuf": jnp.stack([a, ab[0]]), "last_a": a, "t": t,
                "reached": reached, "goal_p": goal_p, "goal_q": goal_q, "e_prev": e_prev}

        # auto reset: new object / goal / DR sample for ended worlds (only qpos / qvel / ctrl are per world)
        q_new, i_new = self._init(k_new, L)
        i_new["adr"] = L
        info = jax.tree.map(lambda x, y: jnp.where(end, x, y), i_new, info)
        data = data.replace(qpos=jnp.where(end, q_new, data.qpos), qvel=jnp.where(end, 0.0, data.qvel),
                            qacc_warmstart=jnp.where(end, 0.0, data.qacc_warmstart),
                            ctrl=jnp.where(end, q_new[:20], data.ctrl))
        data = mjx.forward(self._model(info, kn["g"]), data)
        obs = self._obs(data, info, k_obs)
        return state.replace(pipeline_state=data, obs=obs, reward=jnp.where(nan, 0.0, reward),
                             done=dropped.astype(jnp.float32), metrics=metrics, info=info)
