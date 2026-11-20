"""Geometry and quaternion helpers of the reposing env (CPU, no Warp)."""
import jax.numpy as jnp
import numpy as np

from robotics.policies.rl import repose_env as R


def test_support_and_distance():
    box, cyl, sph = jnp.array([0.025, 0.02, 0.07]), jnp.array([0.02, 0.02, 0.05]), jnp.full(3, 0.03)
    assert np.isclose(R.support(0, box, jnp.array([0.0, 0, 1])), 0.07)
    assert np.isclose(R.support(1, cyl, jnp.array([1.0, 0, 0])), 0.02)
    assert np.isclose(R.support(2, sph, jnp.array([0.6, 0.8, 0])), 0.03)
    p = jnp.array([[0.035, 0, 0], [0, 0, 0]])
    assert np.allclose(R.surf_dist(0, box, p), [0.01, -0.02], atol=1e-6)
    assert np.allclose(R.surf_dist(1, cyl, p), [0.015, -0.02], atol=1e-6)
    assert np.allclose(R.surf_dist(2, sph, p), [0.005, -0.03], atol=1e-6)


def test_mass_inertia_cube():
    m, i = R.mass_inertia(0, jnp.full(3, 0.025), 600.0)
    assert np.isclose(m, 0.075, rtol=1e-4)
    assert np.allclose(i, m * 0.05 ** 2 / 6, rtol=1e-4)


def test_quaternion_helpers():
    q = R.qaxis(jnp.array([0.0, 0, np.pi / 2]))
    assert np.allclose(R.qmat(q) @ jnp.array([1.0, 0, 0]), [0, 1, 0], atol=1e-6)
    assert np.allclose(R.qmul(q, R.qconj(q)), [1, 0, 0, 0], atol=1e-6)
