"""Reposing pretraining (ADEPT-style; hand only, or --task arm: UR5 + HX5) and downstream tasks (rotate / stand: hand,
insert: arm) with the compact PPO + ADR.
Example: python -m robotics.policies.rl.repose_train --steps 2_000_000_000 --envs 4096 --out out/rl/repose/pre"""
import argparse
import dataclasses
import os

from robotics.paths import output_path
from robotics.policies.rl import ppo
from robotics.policies.rl.arm_insert_env import NOMINAL
from robotics.policies.rl.repose_eval import make_env

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000_000)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--out", default=str(output_path("rl/repose/pre")))
    p.add_argument("--restore", help="checkpoint .pkl to continue from (params, obs stats, ADR level, step)")
    p.add_argument("--init", help="checkpoint .pkl for weights + obs stats only (step 0, ADR 0): post-training")
    p.add_argument("--task", choices=("repose", "rotate", "stand", "arm", "insert"), default="repose")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ppo", nargs="*", default=[], help="Config overrides key=value (see ppo.Config)")
    p.add_argument("--gate_goal", type=int, default=1, help="1: goal term gated by thumb + finger contact (ADEPT)")
    p.add_argument("--consecutive", type=int, default=0, help="1: progress + success bonus + new goal on success")
    p.add_argument("--min_ang", type=float, default=0.8, help="min goal rotation (rad); 0: uniform up to ADR max")
    p.add_argument("--g_curriculum", type=int, default=0, help="rotate / stand / insert: 1 = gravity 0 -> g over ADR 0-20")
    p.add_argument("--fixed_size", type=int, default=0, help="insert: 1 = nominal cuboid / frame only (no size ranges)")
    a = p.parse_args()
    cfg = ppo.Config(steps=a.steps, envs=a.envs, seed=a.seed)
    types = {f.name: f.type for f in dataclasses.fields(ppo.Config)}
    for kv in a.ppo:
        k, v = kv.split("=")
        cfg = dataclasses.replace(cfg, **{k: (int if types[k] in (int, "int") else float)(v)})
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a")

    def log_fn(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    env_kw = {"rotate": dict(g_curriculum=bool(a.g_curriculum)),
              "stand": dict(g_curriculum=bool(a.g_curriculum), student=True), "arm": {},
              "insert": dict(g_curriculum=bool(a.g_curriculum),
                             ranges={k: (v, v) for k, v in NOMINAL.items()} if a.fixed_size else None)}.get(
        a.task, dict(gate_goal=bool(a.gate_goal), consecutive=bool(a.consecutive), min_ang=a.min_ang))
    log_fn(f"config {dataclasses.asdict(cfg)} task {a.task} env {env_kw} init {a.init} restore {a.restore}")
    ppo.train(make_env(a.task, a.envs, env_kw), cfg, a.out, restore=a.restore, init=a.init, log_fn=log_fn,
              extra={"env": env_kw, "task": a.task})
