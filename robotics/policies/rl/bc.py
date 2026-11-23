"""ADEPT post-training step 1: distill a teacher checkpoint into a new obs space (DAgger, state obs).
The env gives the student obs in obs['state'] and the teacher's in obs['teacher']. Acting policy: teacher with
probability beta (1 -> 0 over the first half), else the student; labels = teacher mean; loss = mean over joints of
((mu_s - mu_t) / sigma_t)^2. Output: a ppo checkpoint (student actor, teacher log_std, fresh critic, obs stats
of the visited states) for --init.
Example: python -m robotics.policies.rl.bc --teacher out/rl/stand/zeroshot/prior.pkl --out out/rl/stand/bc.pkl"""
import argparse
import os

import jax
import jax.numpy as jnp
import numpy as np
import optax

from robotics.policies.rl import ppo
from robotics.policies.rl.repose_eval import make_env

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--task", default="stand")
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--iters", type=int, default=100, help="iterations of 32 steps x envs")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    tk = ppo.load(a.teacher)
    env_kw = {"student": True, "g_curriculum": False}
    env = make_env(a.task, a.envs, env_kw)
    cfg = ppo.Config(envs=a.envs, seed=a.seed)
    N, T = a.envs, cfg.unroll
    key = jax.random.PRNGKey(a.seed)
    key, kp, ke = jax.random.split(key, 3)
    fresh = ppo.init_params(kp, cfg, env.observation_size, env.action_size)
    actor, stats = fresh["actor"], ppo.norm_init(env.observation_size)
    t_std = jnp.exp(tk["params"]["log_std"])
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    opt_s = opt.init(actor)
    st = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(jax.random.split(ke, N), 0.0)
    vstep = jax.vmap(env.step)
    t_mu = lambda o: ppo.mlp(tk["params"]["actor"], ppo.normalize(tk["norm"]["state"], o, cfg.obs_clip))
    s_mu = lambda w, s, o: ppo.mlp(w, ppo.normalize(s["state"], o, cfg.obs_clip))

    @jax.jit
    def iteration(actor, opt_s, stats, st, key, beta):
        def body(carry, _):
            st, key = carry
            key, k = jax.random.split(key)
            mt, ms = t_mu(st.obs["teacher"]), s_mu(actor, stats, st.obs["state"])
            act = jnp.where(jax.random.uniform(k, (N, 1)) < beta, mt, ms)
            st2 = vstep(st, act)
            return (st2, key), (st.obs, mt, st2.metrics)
        (st, key), (obs, mt, m) = jax.lax.scan(body, (st, key), None, T)
        stats = ppo.norm_update(stats, obs)
        x, y = obs["state"].reshape(T * N, -1), mt.reshape(T * N, -1)

        def epoch(carry, k):
            def mb(carry, idx):
                w, o = carry
                loss, g = jax.value_and_grad(lambda w: (((s_mu(w, stats, x[idx]) - y[idx]) / t_std) ** 2).mean())(w)
                u, o = opt.update(g, o, w)
                return (optax.apply_updates(w, u), o), loss
            return jax.lax.scan(mb, carry, jax.random.permutation(k, T * N).reshape(cfg.minibatches, -1))
        key, ks = jax.random.split(key)
        (actor, opt_s), loss = jax.lax.scan(epoch, (actor, opt_s), jax.random.split(ks, cfg.epochs))
        ends = m["ep_end"].sum()
        return actor, opt_s, stats, st, key, {"loss": loss[-1].mean(), "succ": m["success"].sum() / jnp.maximum(ends, 1),
                                               "drop": m["dropped"].sum() / jnp.maximum(ends, 1)}

    for it in range(a.iters):
        beta = max(0.0, 1.0 - it / (a.iters / 2))
        actor, opt_s, stats, st, key, info = iteration(actor, opt_s, stats, st, key, beta)
        if it % 10 == 0 or it == a.iters - 1:
            print(f"it {it:4d} beta {beta:.2f} loss {float(info['loss']):.4f} succ {float(info['succ']):.2f} "
                  f"drop {float(info['drop']):.2f}", flush=True)
    params = {"actor": actor, "log_std": tk["params"]["log_std"], "critic": fresh["critic"]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ppo.save(a.out, params, stats, 0, a.iters * N * T, cfg, {"env": env_kw, "task": a.task})
    print("saved", a.out, "env steps", a.iters * N * T)
