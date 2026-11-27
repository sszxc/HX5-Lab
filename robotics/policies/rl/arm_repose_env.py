"""ADEPT-style arm + hand reposing pretraining (MuJoCo Warp): the lab UR5 + HX5 (lab_scene, table top at TABLE_Z)
picks a random primitive (box / cylinder / sphere) lying on the table and brings it to a 6D goal pose 10-25 cm above
the table. Reward = repose_env's ADEPT form + a hand-table force penalty. An arm link touching the workcell, or the
object leaving the table, ends the episode. Arm actions go through arm_filter (velocity / acceleration caps, windup,
joint limits); the same function with numpy is meant for the real arm. ADR levels as repose_env.knobs.
Dict obs: 'state' (noisy actor), 'privileged_state' (critic). Episodes auto-reset."""
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

from robotics.policies.rl import repose_env as R
from robotics.policies.rl.repose_env import qmul, qconj, qmat, qaxis, canon, support, surf_dist, KP, DR
from robotics.sim import scene

TABLE_Z = 0.74                                 # table top: measured 11-26 (camera estimate 0.72; ros2_ur xacro 0.61)
SPAWN = np.array([[-0.05, -0.725], [0.25, -0.475]])  # object spawn rectangle on the table (world x, y)
W0 = np.array([0.10, -0.60, TABLE_Z])          # observation origin (world-aligned axes)
GOAL_Z = (0.10, 0.25)                          # goal object-centre height above the table
EP_LEN = 200                                   # control steps (10 s)
DT = 0.05                                      # control period (s)
ARM_VMAX, ARM_AMAX, ARM_WIND = 0.6, 4.0, 0.1   # rad/s, rad/s^2, rad (target never leads the measured joint more)
ARM_LO = scene.LAB_HOME - np.array([1.5, 1.6, 1.4, 2.0, 2.0, np.pi])  # elbow-up branch around home;
ARM_HI = np.minimum(scene.LAB_HOME + np.array([1.5, 1.6, 1.4, 2.0, 2.0, np.pi]), [9, 9, np.pi, 9, 9, 9])  # wrist_3 +-pi
ARM_KV = 100.0                                 # big-joint servo damping (lab model 400 lags 0.12 rad at 0.6 rad/s)
HAND_SCALE, HAND_WIND = 0.15, 0.3
TABLE_F = 5.0                                  # hand-table force (N) where the penalty starts
START_CLEAR = 0.03                             # start configs: robot >= 3 cm above the table (real grasps: wrist_1 >= 3.1 cm)
STAND_CLEAR = 0.02                             # and >= 2 cm from stand / wall (shoulder_link sits 2.4 cm from the stand)
ARM_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
              "hand_mount")
ENV_GEOMS = ("table", "stand", "wall")
CON_PER_WORLD, CCD_PER_WORLD, NJ_PER_WORLD = 48, 24, 300  # random actions: ~3.5 contacts, nefc <= 62
NA, NH = 6, 20
OBS, PRIV = 217, 239
S2 = np.sqrt(0.5)
FACES = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [S2, S2, 0, 0], [S2, -S2, 0, 0], [S2, 0, S2, 0], [S2, 0, -S2, 0]])


def arm_filter(xp, q_cmd, v_cmd, a, q_meas, dt=DT):
    """Arm action (6, [-1, 1]) -> joint target: velocity a * VMAX, commanded-velocity change <= AMAX * dt,
    target within ARM_WIND of the measured joints and inside the joint limits. Returns (target, velocity)."""
    v = xp.clip(a * ARM_VMAX, v_cmd - ARM_AMAX * dt, v_cmd + ARM_AMAX * dt)
    q = xp.clip(xp.clip(q_cmd + v * dt, q_meas - ARM_WIND, q_meas + ARM_WIND), ARM_LO, ARM_HI)
    return q, (q - q_cmd) / dt


def build_model(sim_dt=0.005, frame=False):
    """lab_scene + table at TABLE_Z + free object (box / cylinder / sphere geoms, as repose_env) + contact sensors:
    5 fingers / palm vs object, hand subtree vs workcell, each arm body vs workcell (force, 3 each).
    frame=True: also a free square ring (4 box walls 'frame_0..3', sized by the insert env) after the object."""
    spec = scene.lab_scene()
    spec.joint("finger_r_joint2").range = [-1.570796, 0]  # RL hand range (lab_scene has the real -3.14)
    dz = TABLE_Z - 0.61
    for g in ("table", "table_visual"):
        spec.geom(g).pos[2] += dz
    spec.site("table_surface_center").pos[2] += dz
    spec.body("hand_mount").add_geom(name="wrist_cam", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02, 0.02, 0.015],
                                     pos=[0.04435, -0.04729, 0.04253], rgba=[0.1, 0.1, 0.1, 1])
    b = spec.worldbody.add_body(name="obj", pos=list(W0 + [0, 0, 0.05]))
    b.add_freejoint(name="obj")
    for name, t in (("obj_box", mujoco.mjtGeom.mjGEOM_BOX), ("obj_cyl", mujoco.mjtGeom.mjGEOM_CYLINDER),
                    ("obj_sph", mujoco.mjtGeom.mjGEOM_SPHERE)):
        b.add_geom(name=name, type=t, size=[0.025, 0.025, 0.025], condim=4, friction=[1, 0.01, 0.001],
                   rgba=[0.85, 0.65, 0.4, 1])
    b.mass, b.inertia, b.ipos, b.explicitinertial = 0.08, [3e-5] * 3, [0, 0, 0], True
    if frame:
        fb = spec.worldbody.add_body(name="frame", pos=list(W0 + [0.1, 0, 0.015]))
        fb.add_freejoint(name="frame")
        for i, p in enumerate(([0.03, 0, 0], [-0.03, 0, 0], [0, 0.03, 0], [0, -0.03, 0])):  # off-origin: geom_pos stays live
            fb.add_geom(name=f"frame_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3, pos=p, rgba=[0.2, 0.4, 0.8, 1])
        fb.mass, fb.inertia, fb.ipos, fb.explicitinertial = 0.1, [9e-5, 9e-5, 1.5e-4], [0, 0, 0], True
    sens = lambda ot, on, rt, rn: spec.add_sensor(type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=ot, objname=on,
                                                  reftype=rt, refname=rn, intprm=[2, 3, 1])
    X, B = mujoco.mjtObj.mjOBJ_XBODY, mujoco.mjtObj.mjOBJ_BODY
    for f in R.FINGER_ROOTS:
        sens(X, f, B, "obj")
    sens(B, "hand_base", B, "obj")
    sens(X, "hand_base", B, "workcell")
    for a in ARM_BODIES:
        sens(B, a, B, "workcell")
    scene.add_hand_self_pairs(spec)
    m = spec.compile()
    # contact bits: object 1, robot 2, workcell 4 -> object-robot, object-workcell, robot-workcell only
    hand = {i for i in range(m.nbody) if i == m.body("hand_base").id or m.body_parentid[i] >= m.body("hand_base").id}
    robot = hand | {m.body(n).id for n in ARM_BODIES}
    envg = {m.geom(n).id for n in ENV_GEOMS}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        bid = m.geom_bodyid[g]
        ct, ca = ((1, 6) if bid == m.body("obj").id else (2, 4) if bid in robot else (4, 3) if g in envg
                  else (8, 7) if frame and bid == m.body("frame").id else (0, 0))  # frame: hits object, robot, workcell
        m.geom_contype[g], m.geom_conaffinity[g] = ct, ca
    m.actuator_biasprm[:3, 2] = -ARM_KV
    m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = sim_dt, 5, 8
    m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    return m


def start_bank(m, n=256, seed=0):
    """Arm start configs (CPU IK): palm down (tilt <= 0.25 rad), palm centre 12-18 cm above a point of the spawn
    rectangle (+-5 cm), fingers within 60 deg of world -y, robot >= START_CLEAR from the table and STAND_CLEAR from stand / wall."""
    d = mujoco.MjData(m)
    site, hb = m.site("palm_center").id, m.body("hand_base").id
    envg = {m.geom(k).id for k in ENV_GEOMS}
    obj_adr = m.jnt_qposadr[m.joint("obj").id]
    rng, out = np.random.default_rng(seed), []

    def solve(p, Rt, q):
        for _ in range(150):
            d.qpos[:NA] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Rc = d.xmat[hb].reshape(3, 3)
            ep, er = p - d.site_xpos[site], 0.5 * sum(np.cross(Rc[:, i], Rt[:, i]) for i in (0, 2))
            if np.linalg.norm(ep) < 2e-3 and np.linalg.norm(er) < 0.02:
                return q
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, site)
            J, e = np.vstack([jp, 0.3 * jr])[:, :NA], np.concatenate([ep, 0.3 * er])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), ARM_LO, ARM_HI)
        return None

    tab = m.geom("table").id
    margin0 = m.geom_margin.copy()
    m.geom_margin[list(envg)] = START_CLEAR  # near-contacts with the workcell show up in d.contact
    for _ in range(50 * n):
        if len(out) == n:
            break
        p = np.r_[rng.uniform(SPAWN[0] - 0.05, SPAWN[1] + 0.05), TABLE_Z + rng.uniform(0.12, 0.18)]
        yaw, ax, tilt = -np.pi / 2 + rng.uniform(-np.pi / 3, np.pi / 3), rng.normal(size=3), rng.uniform(0, 0.25)
        f, nrm = np.array([np.cos(yaw), np.sin(yaw), 0]), np.array([0, 0, -1.0])
        ax[2] = 0
        Rtilt = np.zeros(9)
        mujoco.mju_quat2Mat(Rtilt, np.r_[np.cos(tilt / 2), np.sin(tilt / 2) * ax / np.linalg.norm(ax)])
        Rt = Rtilt.reshape(3, 3) @ np.column_stack([nrm, np.cross(f, nrm), f])
        for s in [scene.LAB_HOME] + ([min(out, key=lambda o: np.linalg.norm(o[1] - p))[0]] if out else []):
            q = solve(p, Rt, s.copy())
            if q is None:
                continue
            d.qpos[:NA], d.qpos[NA:NA + NH] = q, 0.0
            d.qpos[obj_adr:obj_adr + 3] = [0, 0, -1]  # object (and frame) out of the way
            if m.njnt > NA + NH + 1:
                d.qpos[obj_adr + 7:obj_adr + 10] = [0, 0.5, -1]
            mujoco.mj_forward(m, d)
            if not any(c.dist < (START_CLEAR if tab in (c.geom1, c.geom2) else STAND_CLEAR) and (c.geom1 in envg or c.geom2 in envg)
                       for c in d.contact[:d.ncon]):
                out.append((q, p))
                break
    m.geom_margin[:] = margin0
    assert len(out) == n, f"start bank: only {len(out)} configs"
    return np.array([q for q, _ in out])


class ArmReposeEnv(Env):
    FRAME, EP = False, EP_LEN
    BUF = (CON_PER_WORLD, CCD_PER_WORLD, NJ_PER_WORLD)

    def __init__(self, nworld, sim_dt=0.005):
        self.nworld = nworld
        m = self.mj_model = build_model(sim_dt, frame=self.FRAME)
        self.mjx_model = mjx.put_model(m, impl="warp")
        self.n_frames = int(round(DT / sim_dt))
        self.hand_lo, self.hand_hi = jnp.array(m.actuator_ctrlrange[NA:].T)
        self.geoms = jnp.array([m.geom(n).id for n in ("obj_box", "obj_cyl", "obj_sph")])
        self.body = m.body("obj").id
        self.tips = jnp.array([m.site(n).id for n in R.TIPS])
        self.palm, self.hb = m.site("palm_center").id, m.body("hand_base").id
        hb = self.hb
        hand = [g for g in range(m.ngeom) if m.geom_contype[g] == 2
                and (m.geom_bodyid[g] == hb or m.body_parentid[m.geom_bodyid[g]] >= hb)]
        self.fric_geoms = jnp.array(hand + [m.geom("table").id])
        self.bank = jnp.array(start_bank(m))
        self.m0 = {k: jnp.array(getattr(self.mjx_model, k)) for k in (
            "geom_size", "geom_aabb", "geom_rbound", "geom_friction", "body_mass", "body_inertia",
            "actuator_gainprm", "actuator_biasprm", "dof_damping", "dof_armature", "dof_frictionloss")}

    @property
    def observation_size(self):
        return {"state": OBS, "privileged_state": PRIV}

    @property
    def action_size(self):
        return NA + NH

    @property
    def backend(self):
        return "mjx"

    def _knobs(self, L):
        return R.knobs(L)

    def _goal_now(self, data, info, kn):  # goal used this step (subclasses: moving goals)
        return info["goal_p"], info["goal_q"]

    def _extra(self, data, info, kn, end):  # -> (extra episode-ending condition, extra metrics, extra reward)
        return jnp.zeros((), bool), {}, jnp.zeros(())

    # ---- per-world model ----
    def _model(self, info, g):
        m0, gs, w = self.m0, self.geoms, info["dr"]
        shape, size = info["shape"], info["size"]
        tiny = jnp.full(3, 1e-4)
        mj_size = jnp.stack([size, jnp.array([size[0], size[2], 0.0]), jnp.array([size[0], 0.0, 0.0])])
        rb = jnp.stack([jnp.linalg.norm(size), jnp.hypot(size[0], size[2]), size[0]])
        on = (jnp.arange(3) == shape)[:, None]
        mass, inertia = R.mass_inertia(shape, size, info["rho"])
        h = slice(NA, NA + NH)
        return self.mjx_model.tree_replace({
            "geom_size": m0["geom_size"].at[gs].set(jnp.where(on, mj_size, tiny)),
            "geom_aabb": m0["geom_aabb"].at[gs, 1].set(jnp.where(on, size, tiny)),
            "geom_rbound": m0["geom_rbound"].at[gs].set(jnp.where(on[:, 0], rb, 2e-4)),
            "geom_friction": m0["geom_friction"].at[gs, 0].multiply(w["fric"]).at[self.fric_geoms, 0].multiply(w["fric"]),
            "body_mass": m0["body_mass"].at[self.body].set(mass),
            "body_inertia": m0["body_inertia"].at[self.body].set(inertia),
            "actuator_gainprm": m0["actuator_gainprm"].at[h, 0].multiply(w["kp"]),
            "actuator_biasprm": m0["actuator_biasprm"].at[h, 1].multiply(w["kp"]).at[h, 2].multiply(jnp.sqrt(w["kp"])),
            "dof_damping": m0["dof_damping"].at[h].multiply(w["damp"]),
            "dof_armature": m0["dof_armature"].at[h].multiply(w["arm"]),
            "dof_frictionloss": m0["dof_frictionloss"].at[h].set(w["floss"]),
            "opt.gravity": jnp.array([0.0, 0.0, -9.81]) * g})

    def _kp(self, pos, quat):
        return pos + KP @ qmat(quat).T

    def _e_kp(self, p, q, pg, qg):
        return jnp.linalg.norm(self._kp(p, q) - self._kp(pg, qg), axis=-1).mean()

    def _init(self, rng, L):
        """New episode: arm from the start bank, open hand, object lying on a random face (random yaw) in the spawn
        rectangle, goal = random rotation (<= ADR angle) of the start at 10-25 cm above a point of the rectangle."""
        kn = self._knobs(L)
        k = jax.random.split(rng, 14)
        u = lambda key, lo, hi, shape=(): jax.random.uniform(key, shape, minval=lo, maxval=hi)
        qa = jnp.clip(self.bank[jax.random.randint(k[0], (), 0, self.bank.shape[0])]
                      + 0.02 * jax.random.normal(k[1], (NA,)), ARM_LO, ARM_HI)
        qh = jnp.clip(0.03 * jax.random.normal(k[2], (NH,)), self.hand_lo, self.hand_hi)
        shape, size, rho = R.sample_object(k[3])
        q0 = qmul(qaxis(jnp.array([0.0, 0.0, u(k[4], -jnp.pi, jnp.pi)])), jnp.array(FACES)[jax.random.randint(k[5], (), 0, 6)])
        h0 = support(shape, size, qmat(q0).T @ jnp.array([0.0, 0.0, 1.0]))
        p0 = jnp.concatenate([u(k[6], SPAWN[0], SPAWN[1], (2,)), (TABLE_Z + h0 + 0.001)[None]])
        ax = jax.random.normal(k[7], (3,))
        qg = qmul(qaxis(ax / jnp.linalg.norm(ax) * u(k[8], 0.0, kn["ang"])), q0)
        pg = jnp.concatenate([u(k[9], SPAWN[0], SPAWN[1], (2,)), TABLE_Z + u(k[10], *GOAL_Z)[None]])
        qpos = jnp.concatenate([qa, qh, p0, q0])
        info = {"rng": k[11], "shape": shape, "size": size, "rho": rho, "goal_p": pg, "goal_q": qg,
                "dr": R.ReposeEnv._sample_dr(self, k[12], kn["w"]), "ctrl": jnp.concatenate([qa, qh]),
                "v_arm": jnp.zeros(NA), "abuf": jnp.zeros((2, NA + NH)), "last_a": jnp.zeros(NA + NH),
                "t": jnp.zeros((), jnp.int32), "reached": jnp.zeros(()),
                "o_bias": 0.003 * jax.random.normal(k[13], (3,))}
        return qpos, info

    def _obs(self, data, info, rng):
        k = jax.random.split(rng, 8)
        shape, size, dr = info["shape"], info["size"], info["dr"]
        w0 = jnp.array(W0)
        qa, qh, qda, qdh = data.qpos[:NA], data.qpos[NA:NA + NH], data.qvel[:NA], data.qvel[NA:NA + NH]
        tau = data.actuator_force[NA:] / R.TAU_MAX
        tips, palm = data.site_xpos[self.tips] - w0, data.site_xpos[self.palm] - w0
        Rh = data.xmat[self.hb].reshape(3, 3)
        prot = jnp.concatenate([Rh[:, 0], Rh[:, 2]])  # palm normal, finger axis
        pw, qw = data.qpos[NA + NH:NA + NH + 3], data.qpos[NA + NH + 3:NA + NH + 7]
        kp, kpg = self._kp(pw, qw) - w0, self._kp(info["goal_p"], info["goal_q"]) - w0
        tail = [10 * (info["goal_p"] - w0), canon(info["goal_q"])]
        meta = [jax.nn.one_hot(shape, 3), 10 * size, self._knobs(info["adr"])["g"][None]]
        ca, ch = info["ctrl"][:NA], info["ctrl"][NA:]
        clean = jnp.concatenate([qa, 0.1 * qda, ca, qh, 0.1 * qdh, ch, tau, info["last_a"], 10 * palm, prot,
                                 10 * tips.ravel(), 10 * (pw - w0), canon(qw), 10 * kp.ravel(), *tail,
                                 10 * (kpg - kp).ravel(), *meta])
        n = lambda i, s, shp: s * jax.random.normal(k[i], shp)
        pn = pw + info["o_bias"] + n(0, 0.003, (3,))
        qn = qmul(qaxis(n(1, 0.05, (3,))), qw)
        kpn = self._kp(pn, qn) - w0
        noisy = jnp.concatenate([
            qa + n(2, 0.002, (NA,)), 0.1 * (qda + n(3, 0.05, (NA,))), ca,
            qh + dr["q_bias"] + n(4, 0.005, (NH,)), 0.1 * (qdh + n(5, 0.1, (NH,))), ch + dr["q_bias"],
            tau * dr["tau"] + n(6, 0.03, (NH,)), info["last_a"], 10 * palm, prot,
            10 * (tips.ravel() + n(7, 0.002, (15,))), 10 * (pn - w0), canon(qn), 10 * kpn.ravel(), *tail,
            10 * (kpg - kpn).ravel(), *meta])
        f = jnp.linalg.norm(data.sensordata.reshape(-1, 3), axis=-1)
        vel = jnp.concatenate([data.qvel[NA + NH:NA + NH + 3], 0.1 * data.qvel[NA + NH + 3:NA + NH + 6]])
        drv = jnp.stack([dr["fric"] - 1, dr["kp"].mean() - 1, jnp.log(dr["damp"]).mean(), dr["delay"] / 2,
                         10 * jnp.abs(dr["q_bias"]).mean(), info["rho"] / 1000])
        priv = jnp.concatenate([clean, vel, jnp.log1p(f[:7]), jnp.log1p(f[7:].max())[None], drv,
                                (info["adr"] / 50)[None], (info["t"] / self.EP)[None]])
        return {"state": noisy, "privileged_state": priv}

    def reset(self, rng, adr=0.0):
        qpos, info = self._init(rng, adr)
        info["adr"] = jnp.asarray(adr, jnp.float32)
        con, ccd, nj = self.BUF
        data = mjx.make_data(self.mj_model, impl="warp", naconmax=self.nworld * con, naccdmax=self.nworld * ccd,
                             njmax=nj)
        kn = self._knobs(adr)
        data = mjx.forward(self._model(info, kn["g"]), data.replace(qpos=qpos, ctrl=qpos[:NA + NH]))
        info["goal_p"], info["goal_q"] = self._goal_now(data, info, kn)
        obs = self._obs(data, info, jax.random.fold_in(rng, 7))
        z = jnp.zeros(())
        metrics = {"ep_end": z, "success": z, "reached": z, "dropped": z, "e_kp": z, "gate": z, "thumb": z,
                   "nfing": z, "trunc": z, "goal_hit": z, "goal_try": z, "ep_crash": z, "ep_nan": z, "lift": z,
                   "table_f": z, **{k: z for k in self._extra(data, info, kn, jnp.zeros((), bool))[1]}}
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
        qa, qh = data.qpos[:NA], data.qpos[NA:NA + NH]
        cmd_a, v_arm = arm_filter(jnp, info["ctrl"][:NA], info["v_arm"], used[:NA], qa)
        cmd_h = jnp.clip(jnp.clip(info["ctrl"][NA:] + HAND_SCALE * used[NA:], qh - HAND_WIND, qh + HAND_WIND),
                         self.hand_lo, self.hand_hi)
        cmd = jnp.concatenate([cmd_a, cmd_h])
        mdl = self._model(info, kn["g"])
        kk = jax.random.split(k_kick, 2)
        kick = (jax.random.uniform(kk[0]) < kn["w"] * DR["kick_p"]) * DR["kick"] * jax.random.normal(kk[1], (3,))
        c0 = data.ctrl
        data = data.replace(ctrl=cmd, qvel=data.qvel.at[NA + NH:NA + NH + 3].add(kick))
        sub = lambda i, d: mjx.step(mdl, d.replace(ctrl=c0 + (i + 1) / self.n_frames * (cmd - c0)))  # ramp
        data = jax.lax.fori_loop(0, self.n_frames, sub, data)

        # reward (ADEPT): reach + keypoint goal term (gated by thumb + finger contact) + gate bonus; table penalty
        pw, qw = data.qpos[NA + NH:NA + NH + 3], data.qpos[NA + NH + 3:NA + NH + 7]
        info = {**info, **dict(zip(("goal_p", "goal_q"), self._goal_now(data, info, kn)))}
        e_kp = self._e_kp(pw, qw, info["goal_p"], info["goal_q"])
        tips_o = (data.site_xpos[self.tips] - pw) @ qmat(qw)
        d_h = jnp.maximum(surf_dist(info["shape"], info["size"], tips_o), 0.0).max()
        f = jnp.linalg.norm(data.sensordata.reshape(-1, 3), axis=-1)
        gate = (f[0] > R.GATE_N) & (f[1:5].max() > R.GATE_N)
        reward = (jnp.exp(-10.0 * d_h) + 5.0 * jnp.exp(-kn["alpha"] * e_kp) * gate + 0.01 * gate
                  - 0.001 * jnp.sum(a ** 2) - jnp.minimum(0.02 * jax.nn.relu(f[6] - TABLE_F), 1.0))
        low = pw[2] - support(info["shape"], info["size"], qmat(qw)[2]) - TABLE_Z  # object bottom above the table
        nan = ~jnp.isfinite(data.qpos).all() | ~(jnp.abs(data.qvel) < 1e3).all()
        dropped = (pw[2] < TABLE_Z - 0.03) | (jnp.linalg.norm(pw[:2] - W0[:2]) > 0.45) | (pw[2] > TABLE_Z + 0.6) | nan
        t = info["t"] + 1
        lost, _, r_x = self._extra(data, info, kn, jnp.zeros((), bool))
        dropped = dropped | lost
        crash = (f[7:].max() > 0.1) & ~dropped
        trunc = (t >= self.EP) & ~dropped & ~crash
        end = dropped | crash | trunc
        reached = jnp.maximum(info["reached"], (e_kp < kn["tol"]).astype(jnp.float32))
        success = trunc & (e_kp < kn["tol"])
        fl = lambda x: x.astype(jnp.float32)
        metrics = {"ep_end": fl(end), "success": fl(success), "reached": reached * end,
                   "dropped": fl(dropped & ~nan), "e_kp": e_kp, "gate": fl(gate), "thumb": fl(f[0] > R.GATE_N),
                   "nfing": fl((f[:5] > R.GATE_N).sum()), "trunc": fl(trunc), "goal_hit": fl(success),
                   "goal_try": fl(end), "ep_crash": fl(crash), "ep_nan": fl(nan), "lift": fl(low > 0.02), "table_f": f[6],
                   **self._extra(data, info, kn, trunc)[1]}
        info = {**info, "rng": rng, "ctrl": cmd, "v_arm": v_arm, "abuf": jnp.stack([a, ab[0]]), "last_a": a, "t": t,
                "reached": reached}

        # auto reset: new arm pose / object / goal / DR sample for ended worlds
        q_new, i_new = self._init(k_new, L)
        i_new["adr"] = L
        info = jax.tree.map(lambda x, y: jnp.where(end, x, y), i_new, info)
        data = data.replace(qpos=jnp.where(end, q_new, data.qpos), qvel=jnp.where(end, 0.0, data.qvel),
                            qacc_warmstart=jnp.where(end, 0.0, data.qacc_warmstart),
                            ctrl=jnp.where(end, q_new[:NA + NH], data.ctrl))
        data = mjx.forward(self._model(info, kn["g"]), data)
        info["goal_p"], info["goal_q"] = self._goal_now(data, info, kn)
        obs = self._obs(data, info, k_obs)
        return state.replace(pipeline_state=data, obs=obs, reward=jnp.where(nan, 0.0, reward + r_x),
                             done=fl(dropped | crash), metrics=metrics, info=info)
