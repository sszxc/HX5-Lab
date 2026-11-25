"""Downstream (arm + hand): insert the 50x50x135 mm cuboid into a free square ring ('口' frame: 30 mm high, 15 mm
walls, hole 50 mm + 2 x clearance) lying on the table; the cuboid starts lying elsewhere on the table. Obs / reward /
termination as arm_repose_env (the prior loads directly): the goal is the cuboid's inserted pose in the frame (upright,
square axes along the frame's, nearest of the 8 symmetric poses), recomputed every step from the frame pose.
ADR: L 0-25 goal 2 cm above the frame top, L 25-50 it descends to full depth (bottom on the table) while the clearance
shrinks 8 -> 2 mm; tol 40 -> 10 mm; physics DR off; gravity full (g_curriculum: 0 -> g over L 0-20, as pretraining).
Fair metric ep_ins: at the episode end the cuboid is in the hole (bottom <= 5 mm above the table, centre inside the
hole, tilt < 10 deg); the frame leaving the table area or tipping ends the episode (ep_lost)."""
import jax
import jax.numpy as jnp
import numpy as np

from robotics.policies.rl import arm_repose_env as AR, repose_env as R
from robotics.policies.rl.arm_repose_env import NA, NH, TABLE_Z, SPAWN, W0, FACES
from robotics.policies.rl.repose_env import qmul, qmat, qaxis, support

HALF = np.array([0.025, 0.025, 0.0675])   # cuboid half extents, long axis = object z
RHO = 600.0                                 # kg/m^3 -> 203 g
FH, FT = 0.03, 0.015                        # frame height, wall thickness (frame mass 0.1 kg in build_model)
CLR = (0.008, 0.002)                        # clearance per side at L <= 25 / at L 50
ABOVE = 0.02                                # pre-insert gap: cuboid bottom above the frame top (L <= 25)
MIN_SEP = 0.14                              # start: cuboid centre to frame centre (m)
OBJ, FRM = NA + NH, NA + NH + 7             # qpos index of the object / frame free joints
SYM = np.array([[np.cos(k * np.pi / 4), 0, 0, np.sin(k * np.pi / 4)] for k in range(4)])  # yaw k * 90 deg
SYM = np.concatenate([SYM, [[0, q[0], q[3], 0] for q in SYM]])  # the same after a flip (pi about x)


def frame_geoms(xp, clr):
    """Wall positions / half sizes (4, 3) in the frame body (origin = hole centre at mid height)."""
    a = 0.025 + clr
    o, z = a + FT / 2, xp.zeros_like(a)
    pos = xp.stack([xp.stack([o, z, z]), xp.stack([-o, z, z]), xp.stack([z, o, z]), xp.stack([z, -o, z])])
    sx = xp.stack([FT / 2 + z, a + FT, FH / 2 + z])
    sy = xp.stack([a, FT / 2 + z, FH / 2 + z])
    return pos, xp.stack([sx, sx, sy, sy])


class ArmInsertEnv(AR.ArmReposeEnv):
    FRAME, EP = True, 300                   # 15 s
    BUF = (48, 24, 320)                     # prior rollouts: <= 29 contacts / world, nefc <= 245

    def __init__(self, nworld, g_curriculum=False, **kw):
        self.g_curriculum = g_curriculum
        super().__init__(nworld, **kw)
        m = self.mj_model
        self.fg = jnp.array([m.geom(f"frame_{i}").id for i in range(4)])
        self.gpos0 = jnp.array(self.mjx_model.geom_pos)

    def _knobs(self, L):
        kn = R.knobs(L)
        s = jnp.clip((jnp.asarray(L, jnp.float32) - 25) / 25, 0.0, 1.0)
        return kn | {"g": kn["g"] if self.g_curriculum else jnp.ones(()), "w": jnp.zeros(()),
                     "tol": 0.04 - 0.03 * jnp.asarray(L, jnp.float32) / 50, "depth": s,
                     "clr": CLR[0] + (CLR[1] - CLR[0]) * s}

    def _model(self, info, g):
        m = super()._model(info, g)
        pos, size = frame_geoms(jnp, info["clr"])
        return m.tree_replace({"geom_size": m.geom_size.at[self.fg].set(size),
                               "geom_pos": self.gpos0.at[self.fg].set(pos),
                               "geom_aabb": m.geom_aabb.at[self.fg, 0].set(0.0).at[self.fg, 1].set(size),
                               "geom_rbound": m.geom_rbound.at[self.fg].set(jnp.linalg.norm(size, axis=-1))})

    def _init(self, rng, L):
        """Arm from the start bank, open hand; cuboid lying (random long face down, random yaw) and the frame (random
        yaw) at two points of the spawn rectangle >= MIN_SEP apart."""
        kn = self._knobs(L)
        k = jax.random.split(rng, 12)
        u = lambda key, lo, hi, shape=(): jax.random.uniform(key, shape, minval=lo, maxval=hi)
        qa = jnp.clip(self.bank[jax.random.randint(k[0], (), 0, self.bank.shape[0])]
                      + 0.02 * jax.random.normal(k[1], (NA,)), AR.ARM_LO, AR.ARM_HI)
        qh = jnp.clip(0.03 * jax.random.normal(k[2], (NH,)), self.hand_lo, self.hand_hi)
        q0 = qmul(qaxis(jnp.array([0.0, 0.0, u(k[3], -jnp.pi, jnp.pi)])),
                  jnp.array(FACES)[2 + jax.random.randint(k[4], (), 0, 4)])  # long axis horizontal
        p0 = jnp.concatenate([u(k[5], SPAWN[0], SPAWN[1], (2,)), jnp.array([TABLE_Z + HALF[0] + 0.001])])
        cand = u(k[6], SPAWN[0], SPAWN[1], (16, 2))
        dist = jnp.linalg.norm(cand - p0[:2], axis=-1)
        i = jnp.where((dist >= MIN_SEP).any(), jnp.argmax(dist >= MIN_SEP), jnp.argmax(dist))
        pf = jnp.concatenate([cand[i], jnp.array([TABLE_Z + FH / 2 + 0.0005])])
        qf = qaxis(jnp.array([0.0, 0.0, u(k[7], 0.0, jnp.pi / 2)]))
        qpos = jnp.concatenate([qa, qh, p0, q0, pf, qf])
        info = {"rng": k[8], "shape": jnp.zeros((), jnp.int32), "size": jnp.array(HALF), "rho": jnp.asarray(RHO),
                "goal_p": p0, "goal_q": q0, "clr": kn["clr"], "dr": R.ReposeEnv._sample_dr(self, k[9], kn["w"]),
                "ctrl": jnp.concatenate([qa, qh]), "v_arm": jnp.zeros(NA), "abuf": jnp.zeros((2, NA + NH)),
                "last_a": jnp.zeros(NA + NH), "t": jnp.zeros((), jnp.int32), "reached": jnp.zeros(()),
                "o_bias": 0.003 * jax.random.normal(k[10], (3,))}
        return qpos, info

    def _goal_now(self, data, info, kn):
        pf, Rf = data.qpos[FRM:FRM + 3], qmat(data.qpos[FRM + 3:FRM + 7])
        yaw = jnp.arctan2(Rf[1, 0], Rf[0, 0])
        cands = jax.vmap(lambda s: qmul(qaxis(jnp.array([0.0, 0.0, yaw])), s))(jnp.array(SYM))
        qg = cands[jnp.argmax(jnp.abs(cands @ data.qpos[OBJ + 3:OBJ + 7]))]
        z = TABLE_Z + HALF[2] + 0.001 + (1 - kn["depth"]) * (FH + ABOVE)
        return jnp.concatenate([pf[:2], z[None]]), qg

    def _extra(self, data, info, kn, end):
        pf, Rf = data.qpos[FRM:FRM + 3], qmat(data.qpos[FRM + 3:FRM + 7])
        lost = (jnp.linalg.norm(pf[:2] - W0[:2]) > 0.45) | (Rf[2, 2] < 0.7) | (pf[2] < TABLE_Z - 0.03)
        pw, Ro = data.qpos[OBJ:OBJ + 3], qmat(data.qpos[OBJ + 3:OBJ + 7])
        low = pw[2] - support(0, info["size"], Ro[2]) - TABLE_Z
        rel = Rf.T @ (pw - pf)
        ins = (low < 0.005) & (jnp.abs(rel[:2]).max() < 0.025 + info["clr"]) & (jnp.abs(Ro[2, 2]) > np.cos(0.175))
        return lost, {"ep_ins": (ins & end).astype(jnp.float32), "ep_lost": lost.astype(jnp.float32)}
