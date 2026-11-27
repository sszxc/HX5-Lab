"""Evaluate a reposing checkpoint (deterministic actions) at a fixed ADR level: first episode of each world
-> success / drop / final keypoint error by shape, finger contact fractions; optional video of a few worlds
(CPU MuJoCo render of the recorded states, goal pose as a green ghost).
Example: MUJOCO_GL=egl python -m robotics.policies.rl.repose_eval out/rl/repose/pre/latest.pkl --video"""
import argparse
import json
import os

import cv2
import jax
import mujoco
import numpy as np

from robotics.policies.rl import arm_repose_env as AR, ppo, repose_env as R
from robotics.policies.rl.arm_insert_env import ArmInsertEnv, frame_geoms
from robotics.policies.rl.arm_repose_env import ArmReposeEnv
from robotics.policies.rl.rotate_env import RotateEnv
from robotics.policies.rl.stand_env import StandEnv

SHAPES = ("box", "cyl", "sph")


def make_env(task, n, env_kw):
    return {"rotate": RotateEnv, "stand": StandEnv, "arm": ArmReposeEnv, "insert": ArmInsertEnv}.get(
        task, R.ReposeEnv)(n, **env_kw)


def run(ck, adr, n, seed=0, record=0, task=None, env_kw=None):
    task0 = ck.get("task", "repose")
    task = task or task0
    env = make_env(task, n, {**(ck.get("env", {}) if task == task0 else {}), **(env_kw or {})})
    cfg = ck["cfg"]
    reset, step = jax.jit(jax.vmap(env.reset, in_axes=(0, None))), jax.jit(jax.vmap(env.step))
    pol = jax.jit(lambda o: ppo.policy_mean(ck["params"], ck["norm"], o, cfg["obs_clip"]))
    s = reset(jax.random.split(jax.random.PRNGKey(seed), n), float(adr))
    first = {k: np.array(s.info[k]) for k in ("shape", "size", "goal_p", "goal_q", "clr", "fdim") if k in s.info}
    done = np.zeros(n, bool)
    eps = [k for k in s.metrics if k.startswith("ep_") and k != "ep_end"]
    out = {k: np.zeros(n) for k in ("success", "dropped", "e_kp", "len", "hits", "trunc", *eps)}
    contact = np.zeros((n, 6))
    frames = []
    for t in range(getattr(env, "EP", R.EP_LEN)):
        s = step(s, pol(s.obs))
        m = jax.tree.map(np.array, s.metrics)
        f = np.linalg.norm(np.array(s.pipeline_state.sensordata).reshape(n, -1, 3)[:, :6], axis=-1) > R.GATE_N
        live = ~done
        contact[live] += f[live]
        out["len"][live] += 1
        out["hits"][live] += m["goal_hit"][live]
        end = (m["ep_end"] > 0) & live
        if record:  # an ended world's post-step state is already the next episode's reset
            frames.append((np.array(s.pipeline_state.qpos[:record]), (live & ~end)[:record].copy(),
                           np.array(s.info["goal_p"][:record]), np.array(s.info["goal_q"][:record])))
        for k in ("success", "dropped", "e_kp", "trunc", *eps):
            out[k][end] = m[k][end]
        done |= end
    res = {"adr": adr, "n": n, "success": out["success"].mean(), "drop": out["dropped"].mean(),
           "e_kp_mm": 1000 * np.median(out["e_kp"]), "len": out["len"].mean(), "goal_hits": out["hits"].mean(),
           **{k[3:]: out[k].mean() for k in eps if k != "ep_fshift"}}
    if "ep_fshift" in out:  # frame shift over the episodes that ran to the end
        res["fshift_mm_p50"], res["fshift_mm_p90"] = 1000 * np.percentile(out["ep_fshift"][out["trunc"] > 0], [50, 90])
    for i, name in enumerate(SHAPES):
        sel = first["shape"] == i
        res[f"success_{name}"] = out["success"][sel].mean() if sel.any() else float("nan")
    for i, name in enumerate(("thumb", "index", "middle", "ring", "pinky", "palm")):
        res[f"contact_{name}"] = (contact[:, i] / np.maximum(out["len"], 1)).mean()
    return res, first, frames, env


def render(env, first, frames, path, k, size=(320, 240)):
    """Tile k worlds' first episodes into one mp4 (one frame per control step, 20 fps)."""
    arm = isinstance(env, ArmReposeEnv)  # own model copy (geom sizes are edited per world); goal ghost = extra mjvGeom
    m = AR.build_model(frame=env.FRAME) if arm else R.build_model()[0]
    fg = [m.geom(f"frame_{i}").id for i in range(4)] if arm and env.FRAME else []
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, size[1], size[0])
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0 if arm else 1, 0, 0]  # arm: hide collision hulls / table box (group 3)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (
        (AR.W0 + [0, 0, 0.12], 0.9, 120, -30) if arm else ([0.06, 0, 0.34], 0.34, 60, -35))
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (size[0] * min(k, 3), size[1] * ((k + 2) // 3)))
    last = [None] * k
    for qpos, live, goal_p, goal_q in frames:
        tiles = []
        for w in range(k):
            if live[w] or last[w] is None:
                shape, sz = int(first["shape"][w]), first["size"][w]
                for i, g in enumerate(("obj_box", "obj_cyl", "obj_sph")):
                    gid = m.geom(g).id
                    m.geom_size[gid] = [sz, [sz[0], sz[2], 0], [sz[0], 0, 0]][i] if i == shape else 1e-4
                    m.geom_rbound[gid] = np.linalg.norm(sz) if i == shape else 2e-4
                    m.geom_rgba[gid] = [0.85, 0.65, 0.4, 1] if i == shape else [0, 0, 0, 0]
                if fg:  # this world's frame walls
                    m.geom_pos[fg], m.geom_size[fg] = frame_geoms(np, sz[0], first["clr"][w], *first["fdim"][w])
                    m.geom_rbound[fg] = np.linalg.norm(m.geom_size[fg], axis=-1)
                d.qpos[:] = qpos[w]
                mujoco.mj_forward(m, d)
                r.update_scene(d, cam, opt)
                gid = m.geom(("obj_box", "obj_cyl", "obj_sph")[shape]).id
                if r.scene.ngeom < r.scene.maxgeom:  # goal ghost
                    mat = np.zeros(9)
                    mujoco.mju_quat2Mat(mat, goal_q[w])
                    mujoco.mjv_initGeom(r.scene.geoms[r.scene.ngeom], int(m.geom_type[gid]), m.geom_size[gid],
                                        goal_p[w], mat, np.array([0.2, 0.9, 0.3, 0.35], np.float32))
                    r.scene.ngeom += 1
                img = r.render().copy()
                cv2.putText(img, f"{SHAPES[shape]} {np.round(1000 * sz).astype(int)}", (5, 18), 0, 0.5,
                            (255, 255, 255), 1)
                last[w] = img
            tiles.append(last[w])
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 3)
        rows = [np.concatenate(tiles[i:i + 3], 1) for i in range(0, len(tiles), 3)]
        vw.write(np.concatenate(rows, 0)[..., ::-1])
    vw.release()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--adr", type=float, help="ADR level (default: the checkpoint's)")
    p.add_argument("--n", type=int, default=512, help="worlds = evaluated episodes")
    p.add_argument("--video", action="store_true", help="mp4 of 6 worlds next to the checkpoint")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--task", choices=("repose", "rotate", "stand", "arm", "insert"), help="default: the checkpoint's task")
    p.add_argument("--tag", default="", help="suffix of the output names")
    p.add_argument("--env", default="{}", help='env kwargs JSON over the checkpoint\'s, e.g. \'{"ranges": {"side": [0.04, 0.04]}}\'')
    a = p.parse_args()
    ck = ppo.load(a.ckpt)
    adr = ck["adr"] if a.adr is None else a.adr
    res, first, frames, env = run(ck, adr, a.n, a.seed, record=6 if a.video else 0, task=a.task, env_kw=json.loads(a.env))
    print(json.dumps({k: round(float(v), 3) for k, v in res.items()}))
    stem = os.path.splitext(a.ckpt)[0] + f"_adr{adr:g}{a.tag}"
    json.dump({k: float(v) for k, v in res.items()}, open(stem + "_eval.json", "w"), indent=1)
    if a.video:
        render(env, first, frames, stem + ".mp4", 6)
        print("video", stem + ".mp4")
