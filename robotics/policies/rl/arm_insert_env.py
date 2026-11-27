"""Downstream (arm + hand): insert a square-section cuboid into a free square ring ('口' frame) lying on the table; the
cuboid starts lying elsewhere on the table. Per episode sizes from `ranges` (RANGES; NOMINAL = the red 50 x 50 x 135 mm
cuboid in a 30 mm high, 15 mm wall frame, 2 mm clearance): cuboid side / length, frame height / wall / final clearance
per side. Obs / reward / termination as arm_repose_env (the prior loads directly; the policy sees the cuboid size, not
the frame's) plus a frame-disturbance penalty (xy shift beyond 1 cm, tilt). The goal is the cuboid's inserted pose in
the frame (upright, square axes along the frame's, nearest of the 8 symmetric poses), recomputed every step.
ADR: L 0-25 goal 2 cm above the frame top, L 25-50 it descends to full depth (bottom on the table) while the clearance
shrinks 8 mm -> the sampled final one; tol 40 -> 10 mm; physics DR off; gravity full (g_curriculum: 0 -> g, L 0-20).
Fair metrics: ep_ins (episode end: bottom <= 5 mm above the table, centre inside the hole, tilt < 10 deg), ep_lost
(frame left the table area or tipped: ends the episode), ep_fshift (frame xy shift at the end, m)."""
import jax
import jax.numpy as jnp
import numpy as np

from robotics.policies.rl import arm_repose_env as AR, repose_env as R
from robotics.policies.rl.arm_repose_env import NA, NH, TABLE_Z, SPAWN, W0, FACES
from robotics.policies.rl.repose_env import qmul, qmat, qaxis, support

RANGES = {"side": (0.04, 0.06), "len": (0.10, 0.14), "fh": (0.02, 0.04), "ft": (0.01, 0.02), "clr": (0.002, 0.004)}
NOMINAL = {"side": 0.05, "len": 0.135, "fh": 0.03, "ft": 0.015, "clr": 0.002}
RHO, RHO_F = 600.0, 800.0                   # cuboid / frame density (kg/m^3): nominal 203 g / 99 g
CLR0 = 0.008                                # clearance per side at L <= 25
ABOVE = 0.02                                # pre-insert gap: cuboid bottom above the frame top (L <= 25)
MIN_SEP = 0.14                              # start: cuboid centre to frame centre (m)
SHIFT_FREE, W_SHIFT, W_TILT = 0.01, 5.0, 2.0  # frame penalty: W_SHIFT * (xy shift - 1 cm)+ + W_TILT * (1 - cos tilt)
OBJ, FRM = NA + NH, NA + NH + 7             # qpos index of the object / frame free joints
SYM = np.array([[np.cos(k * np.pi / 4), 0, 0, np.sin(k * np.pi / 4)] for k in range(4)])  # yaw k * 90 deg
SYM = np.concatenate([SYM, [[0, q[0], q[3], 0] for q in SYM]])  # the same after a flip (pi about x)


def frame_geoms(xp, half, clr, fh, ft):
    """Wall positions / half sizes (4, 3) in the frame body (origin = hole centre at mid height); half = cuboid half side."""
    a = half + clr
    o, z = a + ft / 2, xp.zeros_like(a)
    pos = xp.stack([xp.stack([o, z, z]), xp.stack([-o, z, z]), xp.stack([z, o, z]), xp.stack([z, -o, z])])
    sx = xp.stack([ft / 2 + z, a + ft, fh / 2 + z])
    sy = xp.stack([a, ft / 2 + z, fh / 2 + z])
    return pos, xp.stack([sx, sx, sy, sy])


def frame_mass(xp, half, clr, fh, ft):
    """Ring mass and diagonal inertia (solid square minus the hole)."""
    o, i = 2 * (half + clr + ft), 2 * (half + clr)
    mo, mi = RHO_F * fh * o * o, RHO_F * fh * i * i
    ixx = (mo * (o * o + fh * fh) - mi * (i * i + fh * fh)) / 12
    return mo - mi, xp.stack([ixx, ixx, (mo * o * o - mi * i * i) / 6])


class ArmInsertEnv(AR.ArmReposeEnv):
    FRAME, EP = True, 300                   # 15 s
    BUF = (48, 24, 320)                     # prior rollouts: <= 29 contacts / world, nefc <= 245

    def __init__(self, nworld, g_curriculum=False, ranges=None, **kw):
        self.g_curriculum, self.ranges = g_curriculum, {**RANGES, **(ranges or {})}
        super().__init__(nworld, **kw)
        m = self.mj_model
        self.fg = jnp.array([m.geom(f"frame_{i}").id for i in range(4)])
        self.fb = m.body("frame").id
        self.gpos0 = jnp.array(self.mjx_model.geom_pos)

    def _knobs(self, L):
        kn = R.knobs(L)
        L = jnp.asarray(L, jnp.float32)
        return kn | {"g": kn["g"] if self.g_curriculum else jnp.ones(()), "w": jnp.zeros(()),
                     "tol": 0.04 - 0.03 * L / 50, "depth": jnp.clip((L - 25) / 25, 0.0, 1.0)}

    def _model(self, info, g):
        m = super()._model(info, g)
        args = (jnp, info["size"][0], info["clr"], info["fdim"][0], info["fdim"][1])
        pos, size = frame_geoms(*args)
        mass, inertia = frame_mass(*args)
        return m.tree_replace({"geom_size": m.geom_size.at[self.fg].set(size),
                               "geom_pos": self.gpos0.at[self.fg].set(pos),
                               "geom_aabb": m.geom_aabb.at[self.fg, 0].set(0.0).at[self.fg, 1].set(size),
                               "geom_rbound": m.geom_rbound.at[self.fg].set(jnp.linalg.norm(size, axis=-1)),
                               "body_mass": m.body_mass.at[self.fb].set(mass),
                               "body_inertia": m.body_inertia.at[self.fb].set(inertia)})

    def _init(self, rng, L):
        """Arm from the start bank, open hand; sizes from `ranges`; cuboid lying (random long face down, random yaw)
        and the frame (random yaw) at two points of the spawn rectangle >= MIN_SEP apart."""
        kn = self._knobs(L)
        k = jax.random.split(rng, 13)
        u = lambda key, lo, hi, shape=(): jax.random.uniform(key, shape, minval=lo, maxval=hi)
        sz = {n: u(kk, *self.ranges[n]) for n, kk in zip(RANGES, jax.random.split(k[11], len(RANGES)))}
        half = jnp.stack([sz["side"] / 2, sz["side"] / 2, sz["len"] / 2])
        qa = jnp.clip(self.bank[jax.random.randint(k[0], (), 0, self.bank.shape[0])]
                      + 0.02 * jax.random.normal(k[1], (NA,)), AR.ARM_LO, AR.ARM_HI)
        qh = jnp.clip(0.03 * jax.random.normal(k[2], (NH,)), self.hand_lo, self.hand_hi)
        q0 = qmul(qaxis(jnp.array([0.0, 0.0, u(k[3], -jnp.pi, jnp.pi)])),
                  jnp.array(FACES)[2 + jax.random.randint(k[4], (), 0, 4)])  # long axis horizontal
        p0 = jnp.concatenate([u(k[5], SPAWN[0], SPAWN[1], (2,)), (TABLE_Z + half[0] + 0.001)[None]])
        cand = u(k[6], SPAWN[0], SPAWN[1], (16, 2))
        dist = jnp.linalg.norm(cand - p0[:2], axis=-1)
        i = jnp.where((dist >= MIN_SEP).any(), jnp.argmax(dist >= MIN_SEP), jnp.argmax(dist))
        pf = jnp.concatenate([cand[i], (TABLE_Z + sz["fh"] / 2 + 0.0005)[None]])
        qf = qaxis(jnp.array([0.0, 0.0, u(k[7], 0.0, jnp.pi / 2)]))
        qpos = jnp.concatenate([qa, qh, p0, q0, pf, qf])
        clr = CLR0 + (sz["clr"] - CLR0) * kn["depth"]
        info = {"rng": k[8], "shape": jnp.zeros((), jnp.int32), "size": half, "rho": jnp.asarray(RHO), "clr": clr,
                "fdim": jnp.stack([sz["fh"], sz["ft"]]), "f0": pf[:2],
                "goal_p": p0, "goal_q": q0, "dr": R.ReposeEnv._sample_dr(self, k[9], kn["w"]),
                "ctrl": jnp.concatenate([qa, qh]), "v_arm": jnp.zeros(NA), "abuf": jnp.zeros((2, NA + NH)),
                "last_a": jnp.zeros(NA + NH), "t": jnp.zeros((), jnp.int32), "reached": jnp.zeros(()),
                "o_bias": 0.003 * jax.random.normal(k[10], (3,))}
        return qpos, info

    def _goal_now(self, data, info, kn):
        pf, Rf = data.qpos[FRM:FRM + 3], qmat(data.qpos[FRM + 3:FRM + 7])
        yaw = jnp.arctan2(Rf[1, 0], Rf[0, 0])
        cands = jax.vmap(lambda s: qmul(qaxis(jnp.array([0.0, 0.0, yaw])), s))(jnp.array(SYM))
        qg = cands[jnp.argmax(jnp.abs(cands @ data.qpos[OBJ + 3:OBJ + 7]))]
        z = TABLE_Z + info["size"][2] + 0.001 + (1 - kn["depth"]) * (info["fdim"][0] + ABOVE)
        return jnp.concatenate([pf[:2], z[None]]), qg

    def _extra(self, data, info, kn, end):
        pf, Rf = data.qpos[FRM:FRM + 3], qmat(data.qpos[FRM + 3:FRM + 7])
        lost = (jnp.linalg.norm(pf[:2] - W0[:2]) > 0.45) | (Rf[2, 2] < 0.7) | (pf[2] < TABLE_Z - 0.03)
        pw, Ro = data.qpos[OBJ:OBJ + 3], qmat(data.qpos[OBJ + 3:OBJ + 7])
        low = pw[2] - support(0, info["size"], Ro[2]) - TABLE_Z
        rel = Rf.T @ (pw - pf)
        ins = ((low < 0.005) & (jnp.abs(rel[:2]).max() < info["size"][0] + info["clr"])
               & (jnp.abs(Ro[2, 2]) > np.cos(0.175)))
        shift = jnp.linalg.norm(pf[:2] - info["f0"])
        pen = W_SHIFT * jax.nn.relu(shift - SHIFT_FREE) + W_TILT * (1 - Rf[2, 2])
        fl = lambda x: x.astype(jnp.float32)
        return lost, {"ep_ins": fl(ins & end), "ep_lost": fl(lost), "ep_fshift": shift * end}, -pen
