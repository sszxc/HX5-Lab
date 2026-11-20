"""Hand-only reposing pretraining (ADEPT-style) with the compact PPO + ADR.
Example: python -m robotics.policies.rl.repose_train --steps 2_000_000_000 --envs 4096 --out out/rl/repose/pre"""
import argparse
import dataclasses
import os

from robotics.paths import output_path
from robotics.policies.rl import ppo
from robotics.policies.rl.repose_env import ReposeEnv

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000_000)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--out", default=str(output_path("rl/repose/pre")))
    p.add_argument("--restore", help="checkpoint .pkl to continue from (params, obs stats, ADR level, step)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ppo", nargs="*", default=[], help="Config overrides key=value (see ppo.Config)")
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

    log_fn(f"config {dataclasses.asdict(cfg)}")
    ppo.train(ReposeEnv(a.envs), cfg, a.out, restore=a.restore, log_fn=log_fn)
