"""Compact PPO in JAX for dict-obs envs that auto-reset inside step (repose_env): separate actor / critic MLPs
(ELU), state-independent log-std, running obs normalization, KL-adaptive actor LR, separate critic LR, and an
ADR hook: the level lives in env info['adr'] and rises by 1 when the goal success rate (env metrics goal_hit /
goal_try) over the last adr_window iterations at this level exceeds adr_threshold.
Truncated steps are masked out of GAE (brax style)."""
import dataclasses
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax


@dataclasses.dataclass
class Config:
    steps: int = 1_000_000_000
    envs: int = 4096
    unroll: int = 32
    epochs: int = 5
    minibatches: int = 8
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    kl_target: float = 0.0         # > 0: adaptive actor LR (rl_games rule); smoke: 0.01 kept the LR at 1e-6-6e-5
    entropy: float = 0.0
    max_grad_norm: float = 1.0
    reward_scale: float = 0.1
    hidden: tuple = (512, 256, 128)
    log_std_init: float = -0.5
    log_std_max: float = 0.0  # actions are clipped to [-1, 1]: a larger std only saturates
    bounds: float = 1e-4  # rl_games bounds loss: pulls the mean back inside +-1.1 (clipped dims drift freely)
    obs_clip: float = 5.0
    adr_threshold: float = 0.4
    adr_max: int = 50
    adr_window: int = 10           # iterations averaged (at the current level) for a level-up
    critic_warmup: int = 0         # first iterations train the critic only (actor frozen; ADEPT post-training)
    save_every: int = 50           # iterations
    seed: int = 0


# ---- networks ----
def mlp_init(key, sizes, last_scale):
    params = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        scale = last_scale if i == len(sizes) - 2 else np.sqrt(2)
        params.append({"w": jax.nn.initializers.orthogonal(scale)(k, (a, b)), "b": jnp.zeros(b)})
    return params


def mlp(params, x):
    for p in params[:-1]:
        x = jax.nn.elu(x @ p["w"] + p["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def init_params(key, cfg, obs_size, act_size):
    k1, k2 = jax.random.split(key)
    return {"actor": mlp_init(k1, (obs_size["state"], *cfg.hidden, act_size), 0.01),
            "log_std": jnp.full(act_size, cfg.log_std_init),
            "critic": mlp_init(k2, (obs_size["privileged_state"], *cfg.hidden, 1), 1.0)}


# ---- running obs normalization ----
def norm_init(obs_size):
    return {k: {"mean": jnp.zeros(n), "var": jnp.ones(n), "count": jnp.array(1e-4)} for k, n in obs_size.items()}


def norm_update(stats, obs):
    out = {}
    for k, s in stats.items():
        x = obs[k].reshape(-1, obs[k].shape[-1])
        n, m, v = x.shape[0], x.mean(0), x.var(0)
        tot = s["count"] + n
        d = m - s["mean"]
        out[k] = {"mean": s["mean"] + d * n / tot,
                  "var": (s["var"] * s["count"] + v * n + d ** 2 * s["count"] * n / tot) / tot, "count": tot}
    return out


def normalize(stats, x, clip):
    return jnp.clip((x - stats["mean"]) / jnp.sqrt(stats["var"] + 1e-8), -clip, clip)


def policy_mean(params, stats, obs, clip):
    return mlp(params["actor"], normalize(stats["state"], obs["state"], clip))


def gauss_logp(a, mu, log_std):
    return (-0.5 * ((a - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)


def save(path, params, stats, adr, step, cfg, extra=None):
    with open(path, "wb") as f:
        pickle.dump({"params": jax.device_get(params), "norm": jax.device_get(stats), "adr": adr, "step": step,
                     "cfg": dataclasses.asdict(cfg), **(extra or {})}, f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


LOGGED = {"reward", "ends", "hits", "tries", "success", "reached", "drop", "e_kp", "gate", "thumb", "nfing", "loss_a",
          "loss_c", "kl", "lr", "std", "skipped"}
KNOWN = {"ep_end", "success", "reached", "dropped", "e_kp", "gate", "thumb", "nfing", "trunc", "goal_hit", "goal_try"}


def train(env, cfg, out, restore=None, init=None, log_fn=print, extra=None):
    """Runs PPO until cfg.steps env steps (counting from a restored checkpoint's step); checkpoints to
    out/latest.pkl and out/step_<M>M.pkl. init: weights + obs stats only (new task: step 0, ADR 0).
    Stops early after 20 non-finite updates in a row."""
    os.makedirs(out, exist_ok=True)
    json.dump(dataclasses.asdict(cfg), open(os.path.join(out, "ppo.json"), "w"), indent=1)
    N, T, A = cfg.envs, cfg.unroll, env.action_size
    obs_size = env.observation_size
    key = jax.random.PRNGKey(cfg.seed)
    key, kp, ke = jax.random.split(key, 3)
    params, stats, adr, step0 = init_params(kp, cfg, obs_size, A), norm_init(obs_size), 0, 0
    if restore is not None:
        ck = load(restore)
        params, stats, adr, step0 = ck["params"], ck["norm"], ck["adr"], ck["step"]
        params["log_std"] = jnp.minimum(params["log_std"], cfg.log_std_max)
    elif init is not None:
        ck = load(init)
        params, stats = ck["params"], ck["norm"]
        params["log_std"] = jnp.minimum(params["log_std"], cfg.log_std_max)
    actor_opt = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                            optax.inject_hyperparams(optax.adam)(learning_rate=cfg.actor_lr))
    critic_opt = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.critic_lr))
    pa = {"actor": params["actor"], "log_std": params["log_std"]}
    opt_a, opt_c = actor_opt.init(pa), critic_opt.init(params["critic"])

    vreset, vstep = jax.vmap(env.reset, in_axes=(0, None)), jax.vmap(env.step)
    env_state = jax.jit(vreset)(jax.random.split(ke, N), float(adr))  # first episodes at the (restored) level

    def set_adr(st, level):
        return st.replace(info={**st.info, "adr": jnp.full(N, level, jnp.float32)})

    def rollout(params, stats, st, key):
        def body(carry, _):
            st, key = carry
            key, k = jax.random.split(key)
            mu = policy_mean(params, stats, st.obs, cfg.obs_clip)
            a = mu + jnp.exp(params["log_std"]) * jax.random.normal(k, mu.shape)
            st2 = vstep(st, a)
            tr = {"obs": st.obs, "a": a, "mu": mu, "logp": gauss_logp(a, mu, params["log_std"]), "r": st2.reward,
                  "done": st2.done, "trunc": st2.metrics["trunc"], "m": st2.metrics}
            return (st2, key), tr
        (st, key), tr = jax.lax.scan(body, (st, key), None, T)
        return st, tr

    def gae(v, v_last, r, done, trunc):
        vn = jnp.concatenate([v[1:], v_last[None]])
        delta = (r * cfg.reward_scale + cfg.gamma * vn * (1 - done) - v) * (1 - trunc)

        def back(acc, x):
            d, nd, nt = x
            acc = d + cfg.gamma * cfg.lam * nd * nt * acc
            return acc, acc
        _, adv = jax.lax.scan(back, jnp.zeros_like(v_last), (delta, 1 - done, 1 - trunc), reverse=True)
        return adv, adv + v

    def losses(pa, pc, stats, b):
        mu = mlp(pa["actor"], normalize(stats["state"], b["obs"]["state"], cfg.obs_clip))
        logp = gauss_logp(b["a"], mu, pa["log_std"])
        ratio = jnp.exp(logp - b["logp"])
        adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        ent = (pa["log_std"] + 0.5 * np.log(2 * np.pi * np.e)).sum()
        so, sn = jnp.exp(b["log_std_old"]), jnp.exp(pa["log_std"])
        kl = (jnp.log(sn / so) + (so ** 2 + (b["mu"] - mu) ** 2) / (2 * sn ** 2) - 0.5).sum(-1).mean()
        v = mlp(pc, normalize(stats["privileged_state"], b["obs"]["privileged_state"], cfg.obs_clip))[:, 0]
        bl = (jax.nn.relu(jnp.abs(mu) - 1.1) ** 2).sum(-1).mean()
        return pg - cfg.entropy * ent + cfg.bounds * bl, 0.5 * ((v - b["ret"]) ** 2).mean(), kl

    @jax.jit
    def iteration(params, opt_a, opt_c, stats, st, key, lr, actor_on):
        key, kr, ks = jax.random.split(key, 3)
        st, tr = rollout(params, stats, st, kr)
        crit = lambda o: mlp(params["critic"], normalize(stats["privileged_state"], o, cfg.obs_clip))[..., 0]
        v, v_last = crit(tr["obs"]["privileged_state"]), crit(st.obs["privileged_state"])
        adv, ret = gae(v, v_last, tr["r"], tr["done"], tr["trunc"])
        flat = lambda x: x.reshape((T * N,) + x.shape[2:])
        data = {"obs": jax.tree.map(flat, tr["obs"]), "a": flat(tr["a"]), "mu": flat(tr["mu"]),
                "logp": flat(tr["logp"]), "adv": flat(adv), "ret": flat(ret)}
        log_std_old, opt_a0, opt_c0 = params["log_std"], opt_a, opt_c
        pa, pc = {"actor": params["actor"], "log_std": params["log_std"]}, params["critic"]

        def epoch(carry, k):
            pa, pc, oa, oc, lr = carry
            perm = jax.random.permutation(k, T * N).reshape(cfg.minibatches, -1)

            def mb(carry, idx):
                pa, pc, oa, oc, lr = carry
                b = jax.tree.map(lambda x: x[idx], data) | {"log_std_old": log_std_old}
                (la, kl), ga = jax.value_and_grad(lambda p: losses(p, pc, stats, b)[::2], has_aux=True)(pa)
                lc, gc = jax.value_and_grad(lambda p: losses(pa, p, stats, b)[1])(pc)
                oa = (oa[0], oa[1]._replace(hyperparams={**oa[1].hyperparams, "learning_rate": lr}))
                ua, oa = actor_opt.update(ga, oa, pa)
                uc, oc = critic_opt.update(gc, oc, pc)
                pa, pc = optax.apply_updates(pa, ua), optax.apply_updates(pc, uc)
                pa = pa | {"log_std": jnp.minimum(pa["log_std"], cfg.log_std_max)}
                if cfg.kl_target > 0:
                    lr = jnp.where(kl > 2 * cfg.kl_target, jnp.maximum(lr / 1.5, 1e-6),
                                   jnp.where(kl < cfg.kl_target / 2, jnp.minimum(lr * 1.5, 1e-2), lr))
                return (pa, pc, oa, oc, lr), (la, lc, kl)
            return jax.lax.scan(mb, (pa, pc, oa, oc, lr), perm)
        (pa, pc, opt_a, opt_c, lr), (la, lc, kl) = jax.lax.scan(
            epoch, (pa, pc, opt_a, opt_c, lr), jax.random.split(ks, cfg.epochs))
        pa0 = {"actor": params["actor"], "log_std": params["log_std"]}
        pa, opt_a = jax.tree.map(lambda a, b: jnp.where(actor_on, a, b), (pa, opt_a), (pa0, opt_a0))
        new = {"actor": pa["actor"], "log_std": pa["log_std"], "critic": pc}, norm_update(stats, tr["obs"])
        ok = jnp.all(jnp.array([jnp.isfinite(x).all() for x in jax.tree.leaves(new)]))  # never keep a NaN update
        params, stats = jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, (params, stats))
        opt_a, opt_c = jax.tree.map(lambda a, b: jnp.where(ok, a, b), (opt_a, opt_c), (opt_a0, opt_c0))
        m = tr["m"]
        ends = m["ep_end"].sum()
        info = {"reward": tr["r"].mean(), "ends": ends, "hits": m["goal_hit"].sum(), "tries": m["goal_try"].sum(),
                "success": m["success"].sum() / jnp.maximum(ends, 1),
                "reached": m["reached"].sum() / jnp.maximum(ends, 1), "drop": m["dropped"].sum() / jnp.maximum(ends, 1),
                "e_kp": m["e_kp"].mean(), "gate": m["gate"].mean(), "thumb": m["thumb"].mean(),
                "nfing": m["nfing"].mean(), "loss_a": la.mean(), "loss_c": lc.mean(), "kl": kl.mean(), "lr": lr,
                "std": jnp.exp(params["log_std"]).mean(), "skipped": 1.0 - ok,
                **{k: m[k].sum() / jnp.maximum(ends, 1) if k.startswith("ep_") else m[k].mean()
                   for k in m if k not in KNOWN}}  # env metrics: ep_* per ended episode, others per step
        return params, opt_a, opt_c, stats, st, key, lr, info

    env_state = set_adr(env_state, adr)
    lr, it, step, win, bad = jnp.array(cfg.actor_lr), 0, step0, [], 0
    hist = open(os.path.join(out, "history.jsonl"), "a")
    t0, s0, extras = time.time(), step, None
    while step < cfg.steps:
        params, opt_a, opt_c, stats, env_state, key, lr, info = iteration(params, opt_a, opt_c, stats, env_state,
                                                                          key, lr, jnp.array(it >= cfg.critic_warmup))
        info = {k: float(v) for k, v in info.items()}
        extras = extras or [k for k in info if k not in KNOWN | LOGGED]
        it, step = it + 1, step + N * T
        win = (win + [(info["hits"], info["tries"])])[-cfg.adr_window:]
        goal = sum(h for h, _ in win) / max(sum(t for _, t in win), 1)
        info.update(goal=info["hits"] / max(info["tries"], 1), goal_win=goal)
        if len(win) == cfg.adr_window and goal > cfg.adr_threshold and adr < cfg.adr_max:
            adr, win = adr + 1, []
            env_state = set_adr(env_state, adr)
        info.update(it=it, step=step, adr=adr, sps=(step - s0) / (time.time() - t0), time=time.time() - t0)
        hist.write(json.dumps(info) + "\n")
        hist.flush()
        if it % 10 == 0 or it == 1:
            log_fn(f"{info['time']:7.0f}s it {it:5d} step {step / 1e6:8.1f}M  adr {adr:2d}  r {info['reward']:.3f}  "
                   f"goal {info['goal']:.2f} ({info['goal_win']:.2f}) hits/ep {info['hits'] / max(info['ends'], 1):.2f} "
                   f"succ {info['success']:.2f} reach {info['reached']:.2f} drop {info['drop']:.2f}  "
                   f"e_kp {1000 * info['e_kp']:5.1f}mm gate {info['gate']:.2f} thumb {info['thumb']:.2f} "
                   f"nf {info['nfing']:.2f}  kl {info['kl']:.4f} lr {info['lr']:.1e} std {info['std']:.2f} "
                   f"vl {info['loss_c']:.3f}  {info['sps']:,.0f} sps" + "".join(f" {k} {info[k]:.3f}" for k in extras)
                   + ("  SKIPPED (non-finite)" if info["skipped"] else ""))
        bad = bad + 1 if info["skipped"] else 0
        if bad >= 20:
            log_fn(f"STOP: {bad} non-finite updates in a row at step {step / 1e6:.1f}M")
            break
        if it % cfg.save_every == 0 or step >= cfg.steps:
            save(os.path.join(out, "latest.pkl"), params, stats, adr, step, cfg, extra)
            save(os.path.join(out, f"step_{step // 1_000_000:05d}M.pkl"), params, stats, adr, step, cfg, extra)
    return params, stats, adr
