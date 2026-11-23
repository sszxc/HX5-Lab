"""Downstream A (hand only, palm up): rotate a 50 mm cube about the palm normal, one +90 deg goal after another.
Same obs / ADEPT reward as repose_env in consecutive mode (+ keypoint progress + hit bonus); start face down with a
random yaw; ADR ramps sharpness and tolerance as in pretraining, gravity only with g_curriculum (0 -> g over
L 0-20, for runs from scratch; the prior forgot g = 0); physics DR off at every level."""
import jax
import jax.numpy as jnp

from robotics.policies.rl import repose_env as R

HALF = 0.025          # 50 mm wooden cube
RHO = 600.0           # kg/m^3 -> 75 g (real cube not weighed)
TURN = jnp.pi / 2


class RotateEnv(R.ReposeEnv):
    HIT_BONUS = 100.0
    CHAIN = True

    def __init__(self, nworld, g_curriculum=False, **kw):
        super().__init__(nworld, consecutive=True, **kw)
        self.g_curriculum = g_curriculum

    def _knobs(self, L):
        kn = R.knobs(L) | {"w": jnp.zeros(())}
        return kn if self.g_curriculum else kn | {"g": jnp.ones(())}

    def _object(self, rng):
        return jnp.zeros((), jnp.int32), jnp.full(3, HALF), jnp.asarray(RHO)

    def _start_quat(self, rng):  # faces aligned with the palm, random yaw about the palm normal
        yaw = jax.random.uniform(rng, (), minval=-jnp.pi, maxval=jnp.pi)
        return R.qmul(R.qaxis(self.R[:, 0] * yaw), self.qR)

    def _goal(self, rng, shape, size, q_from, L):
        qg = R.qmul(R.qaxis(self.R[:, 0] * TURN), q_from)
        hg = R.support(shape, size, R.qmat(qg).T @ self.R[:, 0])
        return self.o + self.R @ (R.P0 + jnp.array([hg + 0.005, 0.0, 0.0])), qg
