"""Downstream B (hand only, palm up): stand a 50x50x135 mm cuboid upright (any yaw); it starts lying on the palm.
Goal = the upright pose nearest to the current one (minimal tilt, yaw kept) at the palm center, recomputed every
step; ADEPT reward; success = upright within tol at the episode end. ADR / gravity / DR as in rotate_env.
student=True: actor / critic obs without the goal features (fixed goal: the pose alone defines it), plus
obs['teacher'] = the 184-dim pretraining actor obs (BC from the prior). student=False: pretraining obs (zero-shot)."""
import jax
import jax.numpy as jnp

from robotics.policies.rl import repose_env as R

HALF = jnp.array([0.025, 0.025, 0.0675])   # long axis = object z
RHO = 600.0                                 # kg/m^3 -> 203 g (real cuboid not weighed)
GOAL = slice(146, 177)                      # goal pos / quat / keypoint deltas in the pretraining obs layout


class StandEnv(R.ReposeEnv):
    def __init__(self, nworld, g_curriculum=False, student=False, **kw):
        super().__init__(nworld, **kw)
        self.g_curriculum, self.student = g_curriculum, student

    @property
    def observation_size(self):
        return {"state": 153, "privileged_state": 173} if self.student else super().observation_size

    def _knobs(self, L):
        kn = R.knobs(L) | {"w": jnp.zeros(())}
        return kn if self.g_curriculum else kn | {"g": jnp.ones(())}

    def _object(self, rng):
        return jnp.zeros((), jnp.int32), HALF, jnp.asarray(RHO)

    def _start_quat(self, rng):  # lying, long axis in the palm plane within +-45 deg of the finger direction
        yaw = jax.random.uniform(rng, (), minval=-jnp.pi / 4, maxval=jnp.pi / 4)
        return R.qmul(R.qaxis(self.R[:, 0] * yaw), self.qR)

    def _goal(self, rng, shape, size, q_from, L):
        n = self.R[:, 0]
        z = R.qmat(q_from)[:, 2]
        z = z * jnp.where(z @ n < 0, -1.0, 1.0)  # either end up
        ax = jnp.cross(z, n)
        s = jnp.linalg.norm(ax)
        qg = R.qmul(R.qaxis(ax / (s + 1e-9) * jnp.arctan2(s, z @ n)), q_from)
        return self.o + self.R @ (R.P0 + jnp.array([HALF[2] + 0.005, 0.0, 0.0])), qg

    def _goal_now(self, info, pw, qw):
        return self._goal(None, info["shape"], info["size"], qw, None)

    def _obs(self, data, info, rng):
        o = super()._obs(data, info, rng)
        if not self.student:
            return o
        cut = lambda x: jnp.concatenate([x[:GOAL.start], x[GOAL.stop:]])
        return {"state": cut(o["state"]), "privileged_state": cut(o["privileged_state"]), "teacher": o["state"]}
