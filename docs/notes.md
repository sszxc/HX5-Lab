# HX5-D20 + UR5e MuJoCo hand tasks — results and notes

Goal: get a feel for the ROBOTIS HX5-D20 right hand in sim (UR5e arm). Privileged state only (no cameras),
no domain randomization. RL comes later, so collisions are primitives and hand-only scenes exist.

## Layout
- `assets/mujoco/hx5_right.xml` — hand with primitive collisions (source of truth; vendored `robotis_hand/` untouched).
- `assets/mujoco/scene_base.xml`, `assets/mujoco/objects/*.xml` — world and task objects.
- `robotics/sim/scene.py` — `hand_only(pos, quat)`, `arm_hand()`, `add_table`, `add_object`, `hand_quat(palm_dir, finger_dir)`.
- `robotics/sim/runner.py` — `Sim`: `reset`, `move(arm_q, hand_q, duration)`, `ik`/`ik_high`/`move_site`, `cart_move` (straight line), `tip_ik` (fingertips), `hold`, video/viewer/log.
- `robotics/sim/hand.py` — 20-dim hand target layout and named postures.
- `robotics/policies/scripted/*.py` — one script per task (commands in `docs/usage.md`).
- `robotics/sim/view.py` — interactive viewer for base scenes.

Headless rendering needs `MUJOCO_GL=egl`.

## Hand facts (sim model)
- Hand frame: palm normal +x, fingers +z, thumb side +y. Sites: `palm`, `<finger>_tip`.
- 20 joints, all independently position-controlled: kp=4, force limit ±0.387 Nm per joint.
- Base mass is a placeholder (0.4 kg); no adapter between UR5e flange and hand yet.

## Task list and priority
| # | Task | Approach | Status |
|---|------|----------|--------|
| 1 | Multi-pose grasps (power / pinch / tripod / lateral / hook; top & side) | script, arm+hand | done: 5/5 lift 15 cm; payload upper bounds power ~6 kg (suspicious), pinch ~0.64 kg |
| 2 | Spray bottle trigger | script, arm+hand | done: 3/3 full pulls, bottle held |
| 3 | Hammer a nail | script, arm+hand | done: 2.2 cm in 8 strikes, 230 g hammer |
| 4 | Scissors open/close | script, hand-only | done: 5 cycles, 75–85% of range; paper cut faked by weld release |
| 5 | In-hand position alignment (slide/pivot a rod to a target) | script first, RL later | partial: slide −20 mm ±0.4, pivot +16° ±0.2, translate ±6 mm ±1 mm; one direction only, RL needed for general |
| 6 | Cube arbitrary reorientation | RL (hand-only, palm up) | done (self-collision, 2026-09-25): MJX+PPO ~154M steps (36.7M + 117M warm-start in out/rl/cube/cont); eval 4.0 consecutive successes (0.4 rad tol) per 30 s, 0 drops (5 ep); 5.0 / 1 drop over 20 ep |
| 7 | Screwdriver twirl with fingers only | scripted + RL | RL done (self-collision, 2026-09-25): 281–288 deg/s CPU (~290 MJX), both directions, thumb/index/middle gaiting; scripted: index-only 32 deg/s one direction |
| 8 | Pen spinning (yaw about palm normal) | RL | partial (self-collision retrain, 2026-09-25): one half-turn (~185°) then holds, 0.17 rad/s both directions; 0/10 CPU, 0/64 MJX drops; exploit checks passed. Pre-fix ~5 rad/s relied on finger pass-through; 6 runs (out/rl/pen/run1–6, best run6 54.1M) did not recover gaiting |
| 9 | Baoding balls | RL (scripted failed) | done (self-collision, 2026-09-25): ~21 half-swaps per 20 s (CPU, 1/10 drops; MJX 66.2 rad, 9% drops); fast flicking gait, ignores 16 s target pace; pace-tracking variant 442°/450° per 20 s, 0 drops |
| 10 | Rubik's cube one-face turn | scripted (fixture) done; in-hand RL not solved | done (fixture): 4 consecutive quarter turns, 1 thumb stroke each; in-hand RL 0.25 turns/ep, see report |

## Decisions log
- 2026-09-23: replaced the mesh-collision combined model (`ur5e_hand.xml`) with MjSpec composition in `robotics/sim/scene.py`.
- 2026-09-23: own DLS IK instead of adding `mink` (6-DoF arm, one site target is enough).
- 2026-09-23: installed into base conda: pytest, mujoco-mjx 3.7.0, jax[cuda12] 0.11.2, brax 0.14.2 (RL uses MJX + brax PPO on GPU).
- 2026-09-23 consolidation: scene_base has `compiler angle="radian"` (spec-added joint ranges were silently degrees)
  and multiccd (flat cylinder ends; MJX accepts the flag); `arm_hand(base_height)` adds a pedestal; wrist servos kv 100 → 25
  (`scene.WRIST_KV`); ARM_HOME is now the wrist-up branch; Sim gained `cart_move` (lerp + slerp), `ik_high`
  (multi-seed, wrist above site, nearest to current ctrl) and `tip_ik`; postures CURL/PINCH/TRIPOD/KEY_PINCH/HOOK/POWER in sim/hand.py.
- 2026-09-24: RL envs had no hand self-collision (hand masks 0/1 → fingers passed through each other by up to 25 mm in
  all RL policies). Fix: `scene.HAND_SELF_PAIRS` (57 explicit frictionless pairs, sampled so every >1 mm overlap config
  has one in contact) added by `scene.add_hand_self_pairs` in every RL env; MJX cost ~1.4x (bitmask all-pairs 14x).
  Scripted tasks were unaffected (default masks). RL results in the task table predate this and need retraining.
- Arm position servos sag ~1 cm under the hand's weight (no gravity compensation); tasks close the loop on object pose where it matters.

## Hand limits seen
- Fingers can't wrap thin handles alone (35.5 mm phalanges, 20 mm thick): objects must seat against the palm.
- Thumb opposes only in front of the palm; it can't face the index pad squarely (~55° off at yaw limit −1.571).
  Joint ranges match the vendored ROBOTIS model, so this is kept as-is.
- Adjacent straight fingers touch after ~0.05 rad inward MCP roll (index→middle); flexed 1.6 rad, ~0.15 rad.
  The vendored mesh model gives the same onsets within ~0.02 rad, so roll is mainly for spreading outward.
- Straight-thumb CMC barely moves the tip sideways; grip hold/slip threshold is ~0.01 rad of extra squeeze.

## Task #10 report — Rubik's cube one-face turn (2026-09-23)
**Scripted, cube in a table fixture (`robotics/policies/scripted/rubik.py`): works.** Arm brings the palm down over a fixed cube; only the thumb
sweeps the top layer (CMC −1.4 → 1.0, retract outside), closed-loop on the hinge angle, plus a 4-fold detent (0.01 Nm peak).
4 consecutive quarter turns, one stroke each: −89.4 / −178.4 / −267.3 / −357.0°. Robustness: 24/27 cube offsets within ±6 mm pass
(6/27 without the detent, so the snap-to-quarter behaviour matters). Scripted in-hand (palm up) failed: one turn at most, very sensitive.

**RL, cube free in the palm-up hand (`robotics/policies/rl/rubik_env.py`, `rubik_train.py`, `rubik_eval.py`): not solved.**
- Obs 76 (hand qpos/qvel/ctrl, cube pose/vel, top-layer error sin/cos, hinge vel). Reward: 20·progress + 0.5/(err+0.1)
  − 10·cube displacement − 0.5·cube rotation + 100·success − 100·drop. Success: err < 10° and hinge vel < 1 rad/s, then target += 90°.
- PPO 39M steps (9000 s timeout of a 50M run). Training-eval peak 1.18 quarter turns/ep at 25M, drop ≈ 0.55 throughout.
- Re-evaluated (64 eps in MJX, 20 eps in CPU MuJoCo):

| checkpoint | MJX turns / drop | CPU turns / drop |
|---|---|---|
| 25.2M (best in log) | 0.08 / 0.36 | 0.50 / 0.00 |
| 39.0M (final) | 0.25 / 0.47 | 0.00 / 1.00 (flings cube in ~5 steps) |

- Takeaways: the policy never learned a reliable regrasp gait (holding the lower layers with ring/pinky + palm while
  index/thumb push the top is at the edge of this hand's workspace); results are high-variance and the MJX→CPU gap is large
  for this contact-rich task. Next: fixture-based RL first (lower layers fixed), then a curriculum loosening the fixture;
  longer training; check MJX vs CPU contact settings (solver iterations, condim) before trusting CPU evals.
- 2026-09-25 retrain with hand self-collision: still unsolved. Best run-1 39.0M (out/rl/rubik/best_params.pkl): MJX 0.07 turns / 0.48 drop (256 ep), CPU 0.50 / 0.00 (one +1 turn only; −1 ~0). Tried `--assist_prob 0.5 --w_vel 2` (spring fixture curriculum + anti-fling) and `--w_prog 50 --detent 0`: flat. Even with the cube held the policies never find the turn stroke → next: scripted/demo prior (thumb stroke from robotics/policies/scripted/rubik.py). Rank checkpoints with `python -m robotics.policies.rl.rubik_mjx_eval --params ...`.
- RL screwdriver: `python -m robotics.policies.rl.screwdriver_train` (stopped at 68M steps, 3.5 h on shared GPU; plateaued from ~52M; best_params = params_68157440), eval `python -m robotics.policies.rl.screwdriver_eval` → out/rl/screwdriver/screwdriver.mp4. RL model uses a capsule handle (MJX lacks cylinder–box). Caveats: fingertips penetrate up to 4.8 mm (soft contact, 5 solver iters); thumb/index/middle run at the 0.387 Nm limit.
- RL baoding: two-stage PPO (14.4M steps holding at 8 s/rev, then ~52.8M at 16 s/rev with progress weight 50, split 18.35M + 34.4M resume in stage2b/); tracks the pace until ~20M stage-2 steps, fast flicking from ~23M. Best stage2b/params_32112640 → out/rl/baoding/best_params.pkl, eval `python -m robotics.policies.rl.baoding_eval` → out/rl/baoding/baoding.mp4; pace-tracking 18.35M → pace_params.pkl (`--params out/rl/baoding/pace_params.pkl --video out/rl/baoding/baoding_pace.mp4`). MJX sweep in out/rl/baoding/mjx_eval.txt. Scripted CEM gait failed (144° in 20 s): curled fingertips only reach the finger-side half of the palm, so nothing pushes balls toward the wrist.
- RL pen: pen rests on the proximal phalanges of slightly curled fingers (flat on the palm it can't be pushed sideways → first 110M-step run learned to hold still). Reward 2·yaw rate (clip ±3 rad/s), small offset/tilt terms, drop −10; NaN-safe obs. 204M steps (~2.1 h), best 183.5M → out/rl/pen/best_params.pkl; eval `python -m robotics.policies.rl.pen_eval`, exploit checks `python -m robotics.policies.rl.pen_check` → out/rl/pen/pen.mp4. Index/middle/ring drive CCW, ring/pinky CW; thumb unused; pen also rolls about its own axis while yawing.

## Baoding: noisy teacher → vision policy (plan 2026-10-31; sim only, no real robot)
Goal: pace-tracking Baoding from a top-down RGB camera. Two students from the same noisy env: DAgger distillation
of a noisy privileged teacher, and direct vision PPO (asymmetric critic). Code: `robotics/policies/rl/baoding_noisy_*`,
`baoding_render.py`, `baoding_dagger.py`.
- Step 0 (`baoding_check.py`): both old checkpoints are closed-loop: ball obs frozen at reset → pair turn 64.6 → 0.7
  rad/ep (best), 7.6 → 0.8 (pace); a 0.15 m/s ball kick at 10 s changes nothing.
- Reward: tracking `Σ exp(-err/15mm)` + `w_turn · clip(Δpair, -0.3, ω·dt)` (progress capped at the target pace, so
  flicking faster earns nothing) − action² − 50·drop. Period 16 s, one direction.
- Noise (actor side): ball pos σ 2 mm/step + per-episode bias σ 1 mm, last 3 ball positions instead of ball velocity,
  joint pos/vel noise, action noise σ 0.05, per-episode 0/1-step action delay, random ball kicks (~1%/step), random
  start phase (balls placed on the orbit, target starts aligned). No physics randomization (no sim2real goal).
- Critic sees the clean 78-dim privileged obs (+ delay flag, ball bias).
- Camera: fixed top-down (along −palm normal), 64×64 RGB, 2 stacked frames; pure-JAX ray caster over the collision
  primitives (spheres/capsules/boxes) so it batches inside MJX. Balls red/blue (identity matters for the targets).
- Vision actor sees pixels + hand proprio + target phase only (no ball state).
- Results (MJX, 128 eps × 20 s, noisy env unless [clean]; target 7.85 rad = 450°; `baoding_noisy_eval`):

| policy | pair turn (rad/ep) | drop | track err | pixels frozen at reset |
|---|---|---|---|---|
| teacher, 49.0M steps (`teacher/best_params.pkl`, 72 min) | 7.88 (100%) | 0.00 | 2.6 mm | — |
| teacher [clean] | 7.89 | 0.00 | 2.6 mm | — |
| DAgger student, 10 iters × 192 eps (`dagger/student.pkl`, 12 min) | 7.87 (100%) | 0.00 | 2.6 mm | 2.42, drop 0.33 |
| DAgger student [clean] | 7.87 | 0.00 | 2.6 mm | 2.40, drop 0.38 |
| vision PPO, 48.0M steps (`vision_rl/best_params.pkl`, 2.5 h) | 7.80 (99%) | 0.01 | 3.5 mm | 0.68, drop 0.43 |
| vision PPO [clean] | 7.70 | 0.02 | 3.9 mm | 0.70, drop 0.38 |

  Teacher reached the pace by ~11M steps and plateaued from ~23M. DAgger: plain BC (iter 1 rollouts) already 7.63 rad /
  2% drops; later iters close the gap. Both vision policies collapse with frozen pixels, so they read the balls from the image.
  Vision PPO (512 envs, ~6.7k steps/s): pace by ~2M steps, plateau from ~15M (99% pace, 1% drops, 4.8 mm);
  checkpoints 14.6M–60.6M all 98–101% pace, 0–3% drops, 3.6–4.8 mm. Repeat evals of one checkpoint vary
  ~±0.05 rad / ±1% drop (GPU nondeterminism). Verdict: both routes work in sim; teacher + DAgger took 84 min
  (72 + 12) vs 2.5 h for vision PPO and matches the teacher exactly; vision PPO tracks ~1 mm worse.
  Caveats: images are flat-shaded collision primitives from a fixed camera, no image noise/augmentation,
  and the target phase is given to the policy; not a sim2real result.

## Baoding v2: speed command + MuJoCo Warp (2026-11-03; sim only)
Same noisy env, plus a per-episode speed command and real mesh rendering. Flags: `--periods 2 16 --warp`
(`baoding_noisy_train`, `baoding_dagger`, `baoding_noisy_eval --cmd`); outputs in `out/rl/baoding_cmd/`.
- Command: period T log-uniform in [2, 16] s/rev, ω = 2π/T, one direction; ω/π is the last entry of every obs
  (state, vis_state, privileged_state); reward cap = ω·dt. No curriculum was needed: the teacher learned all of [2, 16].
- MuJoCo Warp (MJX `impl="warp"`; needs `mujoco-warp==3.7.0` + `warp-lang==1.12.0`, 1.19 breaks the MJX import):
  batched rendering, meshes and lights work in jit/vmap. At 1024 envs: physics 88k env-steps/s (vs 15k for MJX-JAX),
  64 px render ~130 µs/img (mesh face count dominates). Chosen: 64 px, full hand meshes, no shadows, camera "top"
  matching the old ray-caster view. All v2 policies train and evaluate on Warp physics (the v1 teacher transfers to it
  unchanged). `naconmax` is a total over worlds (64 per world); contact buffers are shared across worlds, so episode
  re-sampling only touches qpos/qvel/ctrl.
- Vision PPO run 1 (no over-speed penalty) reward-hacked: it spun faster than commanded at every speed (pace 172–187%,
  34 mm, stopped at 10M; `vision_rl_overspeed/`). Fix `--w_over 1`: subtract `w_turn·clip(Δpair − ω·dt, 0, 0.3)`.
  The teacher and DAgger used w_over 0, so the vision PPO reward differs slightly.
- Jobs were run one at a time: a second GPU job next to vision PPO (0.7 mem fraction) crashed it with
  `CUDA_ERROR_ILLEGAL_ADDRESS`.
- Results (`baoding_noisy_eval --cmd`, 128 eps × 20 s per cell, noisy env; pace = achieved / commanded pair rotation,
  drops count as no progress; switch = command changed at 10 s, pace over 5–10 s / 10–13 s / 13–20 s):

| policy | T=2 s | T=3 s | T=4 s | T=8 s | T=16 s | switch 8→3 s | switch 3→8 s |
|---|---|---|---|---|---|---|---|
| teacher, 83.1M steps (17 min) | 100%, 30.5 mm | 101%, 16.6 | 101%, 11.7 | 100%, 5.9 | 101%, 5.6 | 100 / 103 / 101% | 100 / 88 / 97% |
| DAgger, 10 iters × 192 eps (9 min) | 99%, 30.5 mm | 101%, 16.9 | 101%, 11.9 | 100%, 5.9 | 100%, 6.0 | 99 / 102 / 100% | 100 / 88 / 98% |
| DAgger, pixels frozen | 2% | 3% | 4% | 8% | 19% | — | — |
| vision PPO, 60.6M steps, w_over 1 (4.4 h) | 72%, 34.0 mm | 86%, 32.6 | 90%, 30.4 | 98%, 9.3 | 98%, 7.0 | 99 / 76 / 86% | 88 / 127 / 93% |
| vision PPO, pixels frozen | 1% | 1% | 1% | 3% | 6% | — | — |

  Drops: teacher and DAgger 0.00 everywhere; vision PPO ≤ 0.02; frozen 0.07–0.31. Sweep videos (16→8→4→2 s/rev,
  MuJoCo view | 64 px policy view): `teacher_sweep.mp4` (99% pace), `dagger_sweep.mp4` (98%), `vision_rl_sweep.mp4` (80%).
  Vision PPO plateaued at 88–91% training-eval pace from ~25M steps; checkpoints all look alike, so the last one is used.
- Verdict: teacher + DAgger (26 min total) follow the command over the whole range and match each other exactly;
  vision PPO tracks slow commands (T ≥ 8 s) but lags at T ≤ 4 s and overshoots briefly after slowing down.
  Both students collapse with frozen pixels, so they read the balls from the image.
- Caveats: track error grows with speed for every policy (the balls lag the target phase; the reward checks speed,
  not phase). Fixed camera, no image noise/augmentation, target phase given to the policy; not a sim2real result.

## Baoding v3: toward the real hand — wrist camera, palm tilt, physics DR (2026-11-04; sim only)
Goal (user): make the vision policy transferable in principle: wrist camera close to the wrist base with an oblique
view, a large palm-tilt range with the tilt as a policy input, physics DR. No real robot / SysID yet. Stages are added
one at a time, each with its own conclusion. Route: noisy privileged teacher → DAgger RGB student (vision PPO skipped:
4× the cost and worse in v2). All runs local (4090 laptop). Outputs `out/rl/baoding_{wrist,tilt,dr}/`.
Env flags (`baoding_noisy_env.BaodingNoisyEnv`, also on train / dagger / eval): `--cam wrist`, `--tilt DEG`, `--dr`.

### Stage A: oblique wrist camera
- Camera (`cam="wrist"`): aimed at the orbit center from the wrist side, optical axis 55° off the palm normal, 15 cm
  away (≈13 cm above the palm, 3.7 cm behind the hand-base origin), fovy 42° = square center crop of the D435 color
  stream (the lab RealSense is a D435). Thumb lower right. During Baoding the curled fingers and the near ball
  partly occlude the far ball (top camera: never).
- Same v2 teacher (physics unchanged); DAgger 10 iters × 192 eps (10 min), `--periods 2 16 --warp --cam wrist`.
- Results (`baoding_noisy_eval --cmd --cam wrist`, 128 eps × 20 s, noisy env):

| policy | T=2 s | T=3 s | T=4 s | T=8 s | T=16 s | switch 8→3 s | switch 3→8 s |
|---|---|---|---|---|---|---|---|
| DAgger wrist cam | 100%, 29.7 mm | 101%, 17.1 | 101%, 11.8 | 100%, 5.8 | 100%, 5.8 | 100 / 103 / 100% | 100 / 88 / 97% |
| DAgger wrist cam, pixels frozen | 2% | 3% | 4% | 7% | 14% | — | — |
| (v2 DAgger top cam, for reference) | 99%, 30.5 | 101%, 16.9 | 101%, 11.9 | 100%, 5.9 | 100%, 6.0 | 99 / 102 / 100% | 100 / 88 / 98% |

  No drops (frozen: 0.10–0.31).
- Conclusion A: the oblique, partly occluded wrist view costs nothing: the student matches the teacher (and the
  top-camera student) at every speed and still reads the balls from the image (frozen pixels → collapse).
  Two stacked frames + the ball-position aux head are enough to handle the occlusion. Video `baoding_wrist/dagger_sweep.mp4`.

### Stage B: palm tilt (gravity direction) as a policy input
- Tilt = angle between "up" and the palm normal, azimuth = which side is downhill (0 fingers, 90 thumb, 180 wrist,
  270 pinky); nominal v1/v2 tilt is 17° fingers-downhill. `--tilt DEG`: per episode, uniform over the spherical cap
  ≤ DEG. Applied as a per-body force m·(g_new − g_nom) at each CoM (hand base welded, camera fixed to the hand);
  identical to rotating `opt.gravity` (CPU check: max diff 0.0). Obs: unit gravity in the hand frame (3) before the
  command in state / vis_state / privileged_state; actor copies carry a per-episode σ 0.03 error (≈2°, FK + mount).
- B0, zero-shot v2 teacher (no gravity input; `eval --cmd --tilt_grid --tilt 45 --no_g_obs`, 64 eps, pace% (drop)):

| tilt | T=4 s fingers / thumb / wrist / pinky downhill | T=8 s fingers / thumb / wrist / pinky |
|---|---|---|
| 0° (flat) | 4 (0.95) | 12 (0.94) |
| 10° | 101 (0.00) / 7 (0.83) / 2 (1.00) / −1 (1.00) | 99 (0.00) / 13 (0.77) / 4 (1.00) / −2 (1.00) |
| 17° | 101 (0.00) / 6 (0.77) / 2 (1.00) / −1 (1.00) | 100 (0.00) / 16 (0.72) / 4 (1.00) / −3 (1.00) |
| 25° | 100 (0.00) / 5 (0.72) / 2 (1.00) / −2 (1.00) | 100 (0.00) / 15 (0.66) / 4 (1.00) / −3 (1.00) |
| 35° | 88 (0.02) / 4 (0.73) / 2 (1.00) / −2 (1.00) | 100 (0.00) / 10 (0.80) / 3 (1.00) / −3 (1.00) |
| 45° | 72 (0.03) / 3 (0.92) / 2 (1.00) / −2 (1.00) | 100 (0.00) / 8 (0.86) / 3 (1.00) / −3 (1.00) |

  Conclusion B0: the v2 gait only works with the fingers downhill (the balls rest against the fingers); even a flat
  palm drops 95% of episodes, and any thumb/wrist/pinky-downhill tilt drops almost always. Tilt robustness has to be
  trained, the current policy has none.
- B1 teacher, cap ≤45° about palm-up, all azimuths (`--tilt 45`, w_over 0, 200M steps, 34 min,
  `baoding_tilt/teacher_up45/`): training eval plateaued at ~50% drops from ~100M steps. Tilt grid at T=6 s:

| tilt | fingers | thumb | wrist | pinky downhill |
|---|---|---|---|---|
| 0° | 54 (0.14) | | | |
| 15° | 101 (0.00) | 173 (0.02) | 3 (1.00) | 4 (0.22) |
| 30° | 101 (0.00) | 176 (0.00) | 3 (1.00) | −1 (0.78) |
| 45° | 99 (0.00) | 150 (0.14) | 2 (1.00) | −2 (0.92) |

  Fingers-downhill works at every tilt; thumb-downhill holds the balls but over-spins (no over-speed penalty);
  pinky-downhill only holds at 15° and wrist-downhill always drops (the balls roll off the palm heel, where nothing
  can stop them). So a palm-up-centered cap wastes samples on (probably) infeasible directions.
- B2: cap ≤35° about the nominal 17° fingers-downhill tilt (`--tilt_about nominal`), `--w_over 1`, 300M steps.
  Angle of the grid cells from nominal (in the cap if ≤35°): 0°→17; 15° fingers/thumb/wrist/pinky → 2/23/32/23;
  30° → 13/34/47/34; 45° → 28/48/62/48.
- B2 teacher (`--tilt 35 --tilt_about nominal --w_over 1`, 300M steps, 50 min, `baoding_tilt/teacher/`): training
  eval 93% pace / 12–20% drops at the end (still creeping up). Tilt grid (64 eps; * = outside the 35° cap):

| tilt | T=3 s fingers / thumb / wrist / pinky | T=8 s fingers / thumb / wrist / pinky |
|---|---|---|
| 0° | 82 (0.06) | 99 (0.00) |
| 15° | 100 (0.00) / 77 (0.02) / 8 (0.89) / 75 (0.20) | 100 (0.00) / 97 (0.03) / 14 (0.88) / 77 (0.20) |
| 30° | 100 (0.00) / 75 (0.02) / 1* (1.00) / 25 (0.72) | 100 (0.00) / 98 (0.02) / 3* (1.00) / 27 (0.67) |
| 45° | 99 (0.00) / 54* (0.27) / 1* (1.00) / 7* (0.91) | 100 (0.00) / 77* (0.23) / 3* (1.00) / 5* (0.91) |
- B2 DAgger wrist-cam student (`baoding_dagger --cam wrist --tilt 35 --tilt_about nominal`, 10 iters, 10 min,
  `baoding_tilt/dagger/`). Tilt grid (64 eps):

| tilt | T=3 s fingers / thumb / wrist / pinky | T=8 s fingers / thumb / wrist / pinky |
|---|---|---|
| 0° | 86 (0.03) | 99 (0.00) |
| 15° | 100 (0.00) / 77 (0.02) / 9 (0.84) / 73 (0.22) | 100 (0.00) / 98 (0.02) / 18 (0.83) / 77 (0.19) |
| 30° | 100 (0.00) / 73 (0.02) / 1* (1.00) / 26 (0.69) | 100 (0.00) / 95 (0.03) / 3* (1.00) / 25 (0.69) |
| 45° | 100 (0.00) / 56* (0.23) / 1* (1.00) / 7* (0.89) | 100 (0.00) / 79* (0.19) / 3* (1.00) / 6* (0.89) |

  Random training-like episodes (`eval --random`, 2 × 128 eps, speed T∈[2,16] s, tilt in the cap): teacher 88/78%
  pace, 0.09/0.18 drops; student 88/76%, 0.08/0.20.
- Conclusion B: tilt has to be an input and has to be trained (v2: no robustness at all). With the gravity direction
  as input, one policy covers fingers-downhill (any tilt ≤45°), flat palm and thumb-downhill ≤30° at ~100% (slow) /
  75–100% (T=3 s). Pinky-downhill is only partly solved (≈75% at 15°, ≈25% at 30°) and wrist-downhill is not solved
  at all (the balls roll off the palm heel). These are likely limits of this hand (no wall at the wrist/pinky side),
  not of the distillation: the wrist-camera student matches the teacher cell by cell. Practical rule for the real
  arm: keep the palm within ~30° of "fingers 17° downhill" and avoid tilting toward the wrist or pinky.

### Stage C: physics DR (+ tilt)
- `--dr` (per episode): ball mass ×[0.7,1.3] (each ball), hand friction ×[0.5,1.2] (hand–ball contacts use the hand's
  1.0), ball friction ×[0.5,1.5] (ball–ball), per-joint kp ×[0.7,1.3] (kv ×√, damping ratio kept), per-dof damping
  and armature ×[0.5,2] log-uniform, frictionloss [0,0.01] Nm, finger-link masses ×[0.8,1.2], ball contact solref
  timeconst [0.01,0.03] s, action delay 0/1/2 steps (p 0.4/0.4/0.2). Implemented by overriding model fields per
  episode inside the vmapped step (MJX-Warp batches them); tilt forces use the randomized masses. Critic gets a
  7-dim DR summary. NaN states only appear after an episode has already ended (drop), never inside one.
- Teacher (`--tilt 35 --tilt_about nominal --w_over 1 --dr`, 400M steps, 75 min, `baoding_dr/teacher/`): training
  eval plateaued at ~80% pace / 20–26% drops from ~200M. DAgger wrist-cam student 10 iters (10 min).
- Tilt grid under DR (64 eps), teacher | student:

| tilt | T=8 s teacher: fingers / thumb / wrist / pinky | T=8 s student | T=3 s teacher | T=3 s student |
|---|---|---|---|---|
| 0° | 62 (0.00) | 60 (0.03) | 42 (0.03) | 37 (0.05) |
| 15° | 100 / 99 / 4 (0.95) / 2 (0.45) | 100 / 97 / 4 (0.98) / 2 (0.52) | 99 / 66 / 1 / 1 (0.47) | 98 / 65 / 1 / 1 (0.52) |
| 30° | 100 / 100 / 4* / −2 (0.86) | 100 / 94 / 4* / −2 (0.83) | 99 / 63 / 1* / −1 (0.83) | 100 / 61 / 1* / −1 (0.89) |
| 45° | 100 / 77* (0.23) / 3* / −4* | 100 / 65* (0.36) / 3* / −3* | 99 / 45* / 1* / −1* | 99 / 44* / 1* / −1* |

- Conclusion C: the DR teacher keeps fingers- and thumb-downhill but gives up the pinky side (B: ~75% at 15°, now
  ~2%) and the flat palm drops to ~60% (B: 99%). The student still copies the teacher exactly. In the cross matrix
  below the B student (never saw DR) is *better* under DR physics than the C policies (76% vs 68%), so these DR
  ranges cost little at test time but made the teacher's training harder / narrower at 400M steps. Not yet a
  positive result for DR; next: warm-start the DR teacher from B2 (actor dims match; pad the critic input) or a DR
  curriculum, and narrow the friction range once the real balls/finger pads are known.

### Stage D: visual DR
- `--vis_dr` (DAgger only; the teacher ignores pixels): camera-mount jitter ±1.5 cm per axis + ≤5° rotation (applied
  to the camera pose the renderer reads from data), ball color gain ×[0.75,1.15] per channel, hand gray [0.1,0.6]
  ± tint, floor texture tint ×[0.3,1.2], then contrast ×[0.8,1.2], brightness ±0.1, white balance ×[0.9,1.1], pixel
  noise σ∈[0,0.03]. Example views: `baoding_vis/vis_grid.png`. Student = C teacher, `--dr --vis_dr`, 10 iters (10 min);
  its imitation loss stays higher (action MSE 0.0067 vs 0.0045 for C).

### Cross matrix (all wrist-cam students; `eval --random`, 2 × 128 training-like episodes per cell, speed T∈[2,16] s)
Rows = policy (stage it was trained for), columns = test conditions; pace% / drop rate, mean of the two batches.
"nominal" = fixed 17° fingers-downhill, nominal physics, clean images; "tilt" = 35° cap about nominal.

| policy | nominal | tilt | tilt + DR | tilt + DR + visual DR |
|---|---|---|---|---|
| A student (wrist cam, no tilt input) | 101 / 0.00 | 20 / 0.63 | 18 / 0.67 | 5 / 0.63 |
| B student (+ tilt input) | 99 / 0.00 | 82 / 0.14 | 76 / 0.20 | 9 / 0.55 |
| C student (+ physics DR) | 99 / 0.00 | 72 / 0.16 | 68 / 0.19 | 7 / 0.56 |
| D student (+ visual DR) | 98 / 0.00 | 68 / 0.18 | 62 / 0.21 | 59 / 0.25 |
| C teacher (state, for reference) | 99 / 0.00 | 72 / 0.16 | 68 / 0.19 | 68 / 0.18 |

No episode ended in a NaN state. Track error grows 7–10 mm (nominal) → 12–17 mm (tilt/DR).

### Overall conclusions (v3)
1. Wrist camera (oblique, occluded): free. The student matches the teacher at all speeds.
2. Palm tilt: the single biggest gap. Without the tilt input/training, performance outside "fingers downhill"
   collapses (A: 20% pace, 63% drops in the cap). With it, one policy covers fingers/thumb-downhill and the flat
   palm; wrist- and pinky-downhill are probably beyond this hand. Keep the real palm in that region.
3. Physics DR (these ranges) costs a trained-without-DR policy only ~6 points at test time, while DR training at
   400M steps gave a narrower teacher; DR needs a better training recipe before it pays off.
4. Visual DR is mandatory for any image change: B/C students collapse (5–9% pace) under camera/color/photometric
   randomization, the D student keeps 59% (87% of its teacher's 68%) and loses only ~4 points on clean images.
5. DAgger stays lossless whenever the images are clean (student = teacher in every stage); the remaining
   student–teacher gap (68 → 59) comes from the visual randomization.

### Real camera on the printed mount (2026-11-10; estimate from CAD, not measured)
- Camera: ELP-USBGS1200P01-H120 (AR0234 global shutter, 1920×1200, 3 µm, 38×38 mm board, M12 "low distortion"
  lens, HFOV 120° per spec table / ~126° per listing text). Pinhole at HFOV 120°: f ≈ 554 px, VFOV 94.5°.
- `out/print/Robotis Hand - UR Arm Mount.stl` holds three parts in the lab `hand_mount.stl` frame: the hand–flange
  adapter (same surfaces as the lab mesh), a RealSense bracket (D4xx plate, 2×M3 45 mm apart) and an ELP bracket
  (X plate, 34.0 mm square hole pattern). Both brackets have the same 3.5 mm base plate that drops into the
  adapter's top slot (y 7–10.5) on the PCD-63 bolts at 60/90/120°; the ELP one is exported 30 mm off along +y.
  Mounted ELP bracket = part shifted by (0, −30, 0): `out/print/mount_views/elp_bracket_mounted.stl`.
  Mesh → hand frame: hb = (mz, mx, my − 18) mm (lab `ur5.xml`: hand_mount quat 0.5⁴, hand_attach 24 mm).
- Assuming the board lies on the X face that points at the fingers and the optical center is 15 mm in front of
  it (±5 mm, unknown lens height): camera at hb (46, −48, 11) mm (25 mm above the palm ≈ ball-center height, pinky
  side, just in front of the hand base), optical axis hb (0, 0.326, 0.946) = parallel to the palm, yawed 19° toward
  the thumb. tool0 frame: (−48, −46, 35) mm, axis (0.326, 0, 0.946). Orbit center 89 mm away, 14° off-axis.
  The camera cannot go higher (user): only the palm-plane side is available.
- Consequence: the orbit plane is seen edge-on (balls move left–right and change size; the near ball hides most of
  the far one twice per turn), unlike the 55° oblique sim view. Renders: `out/print/mount_views/` (elp_views,
  policy64, third_person).
- Student encoder option `baoding_dagger --enc ssm` (per-frame CNN, 32×32 maps → 32 spatial-softmax keypoints per
  frame; 0.33M params vs 2.4M flatten); not trained yet (GPU held by the film_split queue).

### Wrist camera calibrated; sim camera replaced (2026-11-12)
- Calibration (ros2_ur `scripts/calib`, ChArUco on a laptop screen, 81 views): intrinsics rms 0.35 px, rational
  model, HFOV 109.6° / VFOV 91.0° at 640×480 (f ≈ 240 px); hand-eye reprojection 0.78 px, board spread 1.3 mm /
  0.40°. Copy of the result: `assets/mujoco/lab/wrist_camera.json` (K, dist, `T_hand_cam`, `T_tool0_cam`).
- Camera in the hand frame: (44.3, −47.3, 18.5) mm, optical axis (−0.010, 0.223, 0.975) = parallel to the palm,
  yawed 13° toward the thumb (CAD estimate: (46, −48, 11) mm, 19°); image down = palm normal (hand body at the top), thumb left.
- Sim: camera `wrist` on `hand_mount` in `lab/ur5.xml` = ideal pinhole on the calibrated optical axis, fovy 90°,
  88×64 px → 108°×90°. This lies inside the real image (−56..54° × −45..46° about the axis) and holds the balls
  over the whole orbit (−53..9° × −21..18°; a 90° square would cut the thumb-side ball).
- `baoding_noisy_env` `cam="wrist"` now reads that camera (pose, fovy, resolution) instead of the 55° oblique
  placeholder; the wrist image is 88×64 (top stays 64×64), `baoding_dagger` takes the size from the env. Earlier
  wrist-cam students / results (stages A–D above) used the old oblique 64×64 view and do not load into this one.
- Real image → policy image (lens distortion removed, same pinhole as the sim):
  `Kn = [[32, 0, 43.5], [0, 32, 31.5], [0, 0, 1]]`;
  `m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, Kn, (88, 64), cv2.CV_32FC1)`; `cv2.remap(img, m1, m2, ...)`
  (blur or area-average first: one policy pixel covers about 5–7 real pixels).
- Checked: lab scene rendered from `wrist` at recorded arm + finger angles overlays the undistorted real frames
  (fingers and forearm); Warp env returns (64, 88, 6) for wrist and (64, 64, 6) for top. Not retrained yet.

## Baoding v4: toward the real hand (2026-11-12)
Arm static during the rotation (per-episode tilt, 35° cap about nominal as in v3). Real data from ros2_ur
`out/calib`: `balls/` (33 frames, clicked circles, colors), `background/` (115 frames around the palm-up arm pose).

### Calibration check
- Two independent calibrations (11-11: 26 views, 11-12: 81 views, different screens) agree: f 242.4 / 240.6 px,
  camera pose 1.8 / 1.1 / 3.2 mm and 0.56°. `ur5.xml` camera = `wrist_camera.json` (position, rotation).
- Weak spot: thumb-side image edge (few corners there). Same ray projected with both intrinsics: 1–3 px in the
  center / right, 7 px at −45°, 10 px at −53° (the thumb-side ball's extreme) = up to ~1.3 policy px. Covered by the
  camera jitter below; no recapture.

### Stage 0: env aligned to the real setup
- Balls: 10 g (`baoding.py` MASS), white = ball0, yellow = ball1 (albedo from the measured sRGB). The 60 g B2 teacher
  zero-shot at 10 g: 92 / 81% pace, 0.09 / 0.17 drops (`eval --random`, 2 × 128; at 60 g it was 88 / 78%, 0.09 / 0.18),
  so the lighter balls do not change the task; later teachers warm-start from B2.
- Wrist image: rendered at 2× (176×128), floor not rendered, rays that miss (depth 0) = background mask, composite,
  then 2×2 average to 88×64. One fill light along the view direction (the real balls have no dark side).
- `--vis_dr` v2 (`VIS` in `baoding_noisy_env.py`), per episode: background = 70% a real lab frame (`--bg`, library from
  `baoding_real --bg`; rotation ±40°, zoom 1–1.6, shift ±25%, flip, mirrored borders) / 30% smooth random colors,
  gain ×[0.6, 1.3]; camera jitter ±5 mm, ≤3° (was ±15 mm, 5°: CAD guess → calibrated); light directions rotated ≤40°;
  ball gain ×[0.75, 1.15] with ±7% tint; hand gray [0.03, 0.25] (real ≈ 0.1); image delay 1 (p 0.7) or 2 steps (real
  image age at a 20 Hz policy ≈ 35–70 ms); contrast / brightness / white balance ±7% / pixel noise as before.
- Not randomized: focal length (the renderer precomputes its rays; ±2% ≈ 1 px at the edge, inside the rotation jitter).
- Images: `docs/results/baoding_real_vis.html` (real frames, sim before / after the composite, backgrounds alone).
  Ball pixels, mean sRGB real vs sim: white (225, 223, 203) vs (207, 213, 203); yellow (205, 184, 67) vs (217, 209, 62).
- Known differences left: the real palm / mount fills more of the image top than the sim hand base; the real
  background frames contain the (open) real fingers, which stay in the composite as distractors.
- Two `BaodingNoisyEnv(warp=True)` in one process fail in `mjx.forward` (model metadata equality): one env per process.

### Stage 1: teachers at 10 g (`out/rl/baoding_real/`, chain `pipeline.sh`)
- Teacher: B2 warm start, `--tilt 35 --tilt_about nominal --w_over 1`, 150M steps (28 min). DR teacher: warm start
  from it (`--dr`, ball mass ×[0.9, 1.1], other ranges as v3; critic input padded), 200M steps (39 min).
- Tilt grid, pace% (drop), 64 eps, fingers / thumb / wrist / pinky downhill (DR teacher under DR physics):

| tilt | teacher T=3 s | teacher T=8 s | DR teacher T=3 s | DR teacher T=8 s |
|---|---|---|---|---|
| 0° | 100 (0.00) | 100 (0.00) | 96 (0.03) | 100 (0.00) |
| 15° | 100 / 95 / 18 (0.81) / 82 (0.16) | 100 / 98 / 21 (0.81) / 90 (0.09) | 100 / 95 / 14 (0.86) / 70 (0.28) | 100 / 99 / 16 (0.86) / 69 (0.28) |
| 30° | 100 / 91 / 1 (1.00) / 37 (0.61) | 100 / 99 / 3 (1.00) / 41 (0.56) | 100 / 87 / 1 (1.00) / 25 (0.73) | 100 / 99 / 3 (1.00) / 28 (0.69) |
| 45° | 100 / 74 (0.22) / 1 / 9 (0.89) | 100 / 81 (0.20) / 3 / 9 (0.88) | 99 / 68 (0.28) / 1 / 12 (0.86) | 100 / 76 (0.27) / 3 / 7 (0.89) |

- Conclusion 1: the 10 g teacher is better than v3 B2 at T=3 s (flat palm 82 → 100, thumb-downhill 77 → 95). The
  warm-started DR teacher keeps the flat palm (v3 C from scratch: 42–62%, now 96–100%) and most of the pinky side
  (v3 C: ~2% at 15°, now 70%), so warm start fixes the "DR makes the teacher narrower" problem of v3. Wrist-downhill
  stays unsolved, as expected.

### Stage 2: wrist-camera students (DR teacher, `--dr --vis_dr --bg`, 10 iters, 128 envs; 18–33 min each)
`eval --random`, 2 × 128 episodes per cell, pace% / drop rate (mean of the two batches), T∈[2,16] s:

| policy | nominal | tilt | tilt + DR | tilt + DR + visual DR |
|---|---|---|---|---|
| DR teacher (state) | 100 / 0.00 | 87 / 0.13 | 85 / 0.14 | 85 / 0.15 |
| flat, 2 frames | 99 / 0.01 | 79 / 0.17 | 76 / 0.22 | 69 / 0.27 |
| flat, 3 frames | 98 / 0.02 | 82 / 0.16 | 77 / 0.21 | 70 / 0.26 |
| ssm, 2 frames | 100 / 0.00 | 81 / 0.16 | 79 / 0.20 | 77 / 0.21 |
| ssm, 3 frames | 100 / 0.00 | 84 / 0.15 | 79 / 0.20 | 78 / 0.20 |

- Conclusion 2: the spatial-softmax encoder is the better student for the edge-on real view: it loses 1–2 points
  under the visual randomization (flat: 7) and reaches 92% of its teacher (78 vs 85) with background, delay and
  lighting randomized (v3 D student: 59 vs 68 = 87%, with weaker randomization). A third frame adds ~1 point. Use
  `dagger_ssm3` (ssm2 is equivalent within noise).

### Stage 3: open-loop check on real frames (`baoding_real --check`): weak evidence only
- Ball-position head on the 33 labelled real frames, projected into the 88×64 image, vs the clicked ball centers
  (ball radius ≈ 12 px). Median error white / yellow, fraction within 8 px:

| student | proprio = sim default pose | proprio = real joints |
|---|---|---|
| flat2 | 4.8 / 2.3 px, 0.76 / 0.94 | 4.6 / 5.7 px, 1.00 / 0.91 |
| ssm2 | 4.5 / 3.9 px, 0.88 / 0.85 | 4.6 / 7.9 px, 0.97 / 0.52 |
| flat3 | 5.5 / 2.3 px, 0.79 / 0.79 | 6.8 / 7.6 px, 0.58 / 0.58 |
| ssm3 | 2.9 / 3.1 px, 0.82 / 1.00 | 6.6 / 27 px, 0.64 / 0.00 |
| constant (orbit center) | 5.0 / 9.0 px, 0.67 / 0.42 | |

- With in-distribution proprio the students put both balls on the real balls (ssm3: 2.9 / 3.1 px, clearly better
  than the constant guess for the yellow ball), so the real
  images do drive the vision features. With the real joints the head breaks (ssm3 yellow: 27 px): the real frames
  were taken with a nearly open hand (MCP ≈ 0.2 rad, training poses ≈ 1.2 rad), and the head leans on proprio.
- Limits: balls were static and partly held by a human hand; the clicked radius is a color patch, not the ball edge,
  so there is no depth ground truth; the white ball sits near the constant guess in most frames. This check cannot
  confirm closed-loop transfer.
- Next: (1) record real frames with the fingers in the sim start pose (`E.DEFAULT_POSE`) and balls at several orbit
  phases; (2) add a ball-position head on the image features alone (no proprio), so the probe tests vision only;
  (3) then closed loop on the real hand at T = 8–16 s, palm at the nominal tilt.

### Stage 3b: image-only ball head (`dagger_ssm3_img`, 2026-11-12)
- Student gets a second ball-position head on the image features alone (keypoints → 128 → 6, no proprio; same loss
  weight). Same recipe as ssm3 (33 min). Sim, pace% / drop: nominal 100 / 0.01, tilt 83 / 0.16, tilt + DR 79 / 0.19,
  tilt + DR + visual DR 80 / 0.20 (ssm3: 78 / 0.20): the extra head costs nothing.
- Real frames (same 33, no new data): image-only head 3.2 / 3.3 px median (white / yellow), 97% / 100% within 8 px
  (constant guess 5.0 / 9.0 px, 67% / 42%; proprio head with the real open-hand joints 13.9 / 6.6 px). It follows
  the balls when they swap sides and with a human hand in view: `docs/results/baoding_real/ssm3_img_real_check.png`.
- Conclusion 3: the visual randomization transfers at the level of "where are the two balls" on static real frames.
  Not tested: moving balls, real finger poses of the gait, closed loop. Deploy `dagger_ssm3_img/student.pkl`.

## Baoding v5: perturbations, no orbit tracking (2026-11-13; `out/rl/baoding_real/`, chains `pipeline6.sh`, `pipeline7.sh`)
Goal: checkpoints for the first real closed loop. Balls may be placed anywhere on the palm; more physics gaps covered.

### Stage 0: code
- Student: proprio ball head removed (`dagger_ssm3_img2`: nominal 100 / 0.00, tilt + DR + visual DR 78 / 0.20; real
  frames 2.5 / 1.9 px). No cost.
- `PERT` in `baoding_noisy_env.py` (all off by default; `--pert key=value` in train / dagger / eval): ball forces
  (white, sustained push, spin kick), finger-link push, gravity wander, joint zero offset, proprio delay, action
  delay jitter, start noise, backlash, rate limit; model-level: torsional / rolling friction, ball radius / inertia,
  actuator force limit, palm / finger friction. External forces go through `xfrc_applied` (as the tilt does).
- `--rel`: no orbit tracking. Reward = capped pair rotation + flat-bottomed pair-center term (full within 15 mm of
  the palm center); the 6 goal obs entries are zero (same layout: tracking checkpoints warm-start); start = pair
  center offset y ±12 mm, z −20…+4 mm, gap 1–16 mm, any angle (`REL_INIT`).

### Stage 1: sensitivity of the tracking policies (one perturbation at a time, strong level)
DR teacher / `dagger_ssm3_img2`, tilt + DR + visual DR, 2 × 128 episodes, pace% / drop. Repeats differ by ~±2 points.

| perturbation | teacher | student |
|---|---|---|
| none | 84 / 0.14 | 79 / 0.18 |
| white ball force, std 0.5 ball weights | 56 / 0.50 | 44 / 0.62 |
| ball push, std 1.5 weights, 0.3 s | 64 / 0.46 | 58 / 0.52 |
| joint target rate limit 1 rad/s (nominal max 3) | 56 / 0.32 | 47 / 0.42 |
| joint zero offset, std 0.1 rad | 73 / 0.24 | 52 / 0.41 |
| backlash 0.1 rad | 78 / 0.18 | 69 / 0.26 |
| actuator force limit × 0.5 | 76 / 0.17 | 68 / 0.24 |
| ball radius × 0.95 / × 1.05 | 81 / 0.17, 82 / 0.15 | 71 / 0.25, 77 / 0.20 |
| gravity wander, std 0.15 rad | 82 / 0.17 | 74 / 0.26 |
| proprio one step old | 83 / 0.14 | 76 / 0.21 |
| finger friction × 0.5 | 83 / 0.17 | 76 / 0.26 |
| finger-link push 2 N, ball spin 30 rad/s, action-delay jitter 0.5, palm friction × 0.5 | no effect | no effect |
| rolling friction 2 mm (condim 6) | 88 / 0.12 | 82 / 0.17 |

- Conclusion 1: forces on the balls, joint speed limit and joint zero offset are the large ones (the student is hit
  much harder than the teacher by the zero offset). Rolling friction helps slightly; not checked that condim 6 is
  active in MJX-Warp. Rate / force limits and ball radius are model-level constants here: not trained on, they need
  the real hand's numbers.

### Stage 2: teacher A (`teacher_rel`: `--rel --dr`, warm start from the DR teacher, 200M steps, 38 min)
- Training eval flat from the start (~79% pace while alive, drop 0.23–0.30). Diagnostic, 512 episodes, tilt + DR:

| | pace% / drop |
|---|---|
| DR teacher, tracking, orbit start | 84 / 0.16 |
| teacher A, orbit-like start | 81 / 0.15 |
| teacher A, wide start | 71 / 0.24 |

- Wide-start drops happen in the first 0.5 s (median step 6) and follow the tilt: gravity fingers-downhill component
  > 0.3: 0.04–0.08; wrist-downhill: 0.83. Wrist-side starts (0.32) and large gaps (0.29) add a little.
- Conclusion 2: the tracking reward is not needed. The wide start costs ~9 points of drops, in tilts that were
  already hard; at the real nominal tilt (17° fingers downhill) it is cheap.
- Sim-to-sim warning: both teachers drop 0.53 in MJX-JAX physics on CPU (Warp: 0.16). Cause not investigated.
- Student `dagger_rel` (ssm3): nominal 97 / 0.00; tilt + DR + visual DR 66 / 0.27 (teacher 71 / 0.24); real frames
  4.1 / 2.0 px.

### Stage 3: perturbation-trained variants (P), `pipeline7.sh`
- P (about half the strong levels): white ball force 0.25 weights, push 1.0 weights, joint zero offset 0.05 rad,
  backlash U[0, 0.06] rad, gravity wander 0.08 rad, proprio delay p = 0.5 (delay and backlash are per episode from
  here on; stage 1 used fixed values). Teachers: 200M steps, warm start (`teacher_rel` → `teacher_rel_p`,
  `teacher_dr` → `teacher_trk_p`); ssm3 students trained under the same P.
- Tilt + DR + visual DR, 2 × 128 episodes, teacher | student, pace% / drop. rel rows use the wide start. "trk" =
  DR teacher / `dagger_ssm3_img2` from stage 1 (its backlash row used a fixed 0.1 rad, not comparable).

| perturbation | trk | trk_p | rel | rel_p |
|---|---|---|---|---|
| none | 84 / 0.14, 79 / 0.18 | 82 / 0.15, 74 / 0.21 | 70 / 0.25, 66 / 0.28 | 70 / 0.24, 58 / 0.31 |
| ball force 0.5 | 56 / 0.50, 44 / 0.62 | 61 / 0.38, 54 / 0.45 | 44 / 0.56, 37 / 0.61 | 48 / 0.49, 42 / 0.52 |
| push 1.5 | 64 / 0.46, 58 / 0.52 | 77 / 0.23, 68 / 0.31 | 58 / 0.44, 51 / 0.54 | 65 / 0.32, 53 / 0.40 |
| zero offset 0.1 | 73 / 0.24, 52 / 0.41 | 78 / 0.17, 54 / 0.37 | 62 / 0.29, 47 / 0.41 | 64 / 0.26, 40 / 0.38 |
| backlash ≤ 0.1 | – | 80 / 0.17, 73 / 0.22 | 64 / 0.26, 58 / 0.29 | 64 / 0.25, 52 / 0.32 |
| rate 1 rad/s | 56 / 0.32, 47 / 0.42 | 56 / 0.33, 47 / 0.43 | 41 / 0.41, 38 / 0.42 | 46 / 0.39, 39 / 0.41 |

- Nominal (no tilt, no DR): trk_p 100 / 0.00, 99 / 0.00; rel 98 / 0.00, 97 / 0.00; rel_p 97 / 0.00, 90 / 0.01.
  Real frames, image head: trk_p 3.3 / 2.5 px, rel_p 3.9 / 2.7 px.
- Conclusion 3: P training helps the teachers without a baseline cost (push drops halve for trk_p: 0.46 → 0.23).
  The students keep about half of that gain under ball forces and pay 5 (trk_p) to 8 (rel_p) points without
  perturbations. Joint zero offset stays a student problem (teacher 78, student 54) and the rate limit is untouched
  (not trained on). `dagger_rel_p` is the weakest student.
- Checkpoints for the real hand (`out/rl/baoding_real/<name>/student.pkl`): `dagger_ssm3_img2` (tracking),
  `dagger_trk_p` (tracking + P), `dagger_rel` (no orbit, goal obs = zeros), `dagger_rel_p` (no orbit + P).
  Tracking students need the target phase set from the observed pair angle at the start.
- Open: students under joint zero offset; rate / force limits and ball radius as per-episode DR once the real
  hand's numbers are known; the JAX-vs-Warp gap.

## Baoding v6: thumb engagement, real-hand stuck states (2026-11-14; `out/rl/baoding_real/`, chain `pipeline8.sh`)
Goal (user): a thumb that takes part (mainly looks / human-likeness, secondarily robustness), and a fix for the
stuck states seen on the real hand (route A: train and deploy with the same target dynamics).

### Stage 0: diagnosis from the first real closed loop (2026-11-13, T = 4 s) and code
- Thumb unused already in sim: ball-contact fraction thumb / index / middle / ring / pinky = 0.01 / 0.55 / 0.91 /
  0.91 / 0.63 (DR teacher, T = 4 s, tilt + DR; students 0.02–0.07 for the thumb). Not a reach limit: the thumb can
  touch a ball anywhere on the orbit (11–28% of random thumb poses). Likely cause: with fingers 17° downhill the
  thumb-side arc (wrist → thumb side → fingertips) runs downhill and gravity does the work; the uphill half
  (fingertips → pinky side → wrist) is ring / pinky work. Reversing the direction makes the thumb side uphill.
- Real thumb blocked: with j2 ≈ 0, j1 stops at ≈ −0.48 while commanded −1.57 (23% of those steps; 30 s in
  `141423`); sim p99 of that gap 0.07. Cause unknown (balls or hand geometry vs the collision primitives).
- Stuck states = integrator windup: target = last target + 0.15·a, fingers blocked by the balls → target runs away.
  Real |target − q| ≈ 2× sim (index / middle median 0.21 vs 0.12 rad, p99 0.6–0.7 vs 0.35–0.46); `dagger_rel_p`
  stuck with the index 0.53 rad short all episode. hand_node interpolates each target over 50 ms, the sim steps it.
  A deploy-only clip to q ± δ does not work alone: δ = 0.5 clips 0.5–2% of sim steps but misses the stuck gaps
  (0.3–0.56); δ = 0.3 catches them but clips 11–36% of sim steps. → `--ramp` (targets interpolated over the control
  step) + `--windup 0.3` in training and in `baoding_server`.
- Ball size: `geometry(d)` keeps the wrist-side ball edge ≥ 40 mm from the hand origin (orbit center z = max(86,
  42 + d) mm; 40 mm unchanged), `start_pose(d)` opens the fingers until balls anywhere on the orbit overlap the hand
  ≤ 1.5 mm (40 mm: DEFAULT_POSE, 1.1 mm). Holdable with the hand still (nominal tilt, 64 episodes, 5 s, drop):
  40 mm 0.06, 50 mm 0.09, 52 mm 0.22, 54 mm 0.59, 55 mm 1.00 (flat start fingers, balls roll off the fingertips);
  60 mm overlaps even flat fingers. Ball stays inside the 88 px image up to 55 mm. Mass assumed 10 g × (d / 40)²
  (PLA shell): 46 mm 13.2 g, 52 mm 16.9 g; solid-sphere inertia as before.
- Warp physics is not bit-reproducible run to run (4e-5 after one step); the 40 mm default reproduces the old
  rollout statistics exactly (DR teacher, 64 episodes: pace 0.86, drop 0.14).
- `baoding_rerun`: raw 640×480 wrist frame (JPEG, ~1.6 ms) next to the policy input; only in Rerun / `.rrd`.

### Stage 1: direction × ball size (`pipeline8.sh`; teachers only, warm start from the DR teacher, 250M steps, 50 min each)
Same flags as the DR teacher (tilt 35° about nominal, DR, `--w_over 1`); evals: random = training distribution
(2 × 128 episodes, mean), nominal = 17° fingers downhill + DR (128 episodes). Thumb = share of steps the thumb
touches a ball (`--contacts`, CPU replay of 32 episodes). Repeats of the random eval differ by up to ±6 points.

| teacher | random: pace% / drop / thumb | nominal T = 4 s: pace% / drop / thumb · index · middle · ring · pinky | nominal T = 8 s: pace% / drop / thumb |
|---|---|---|---|
| baseline (DR teacher) | 84 / 0.14 / 0.06 | 100 / 0.00 / 0.00 · 0.56 · 0.94 · 0.93 · 0.59 | 100 / 0.00 / 0.01 |
| fwd 40 (control, +250M) | 84 / 0.15 / 0.07 | 100 / 0.00 / 0.00 · 0.61 · 0.94 · 0.91 · 0.61 | 100 / 0.00 / 0.04 |
| rev 40 | 82 / 0.15 / 0.01 | 100 / 0.00 / 0.00 · 0.87 · 0.52 · 0.91 · 0.81 | 100 / 0.00 / 0.00 |
| fwd 46 | 73 / 0.26 / 0.38 | 100 / 0.00 / 0.22 · 0.61 · 0.97 · 0.93 · 0.73 | 100 / 0.00 / 0.46 |
| rev 46 | 70 / 0.29 / 0.38 | 100 / 0.00 / 0.17 · 0.88 · 0.72 · 0.96 · 0.44 | 100 / 0.00 / 0.49 |
| fwd 52 | 54 / 0.46 / 0.82 | 98 / 0.02 / 0.76 · 0.57 · 0.92 · 0.97 · 0.74 | 99 / 0.01 / 0.80 |
| rev 52 | 52 / 0.45 / 0.74 | 99 / 0.01 / 0.54 · 0.76 · 0.61 · 0.84 · 0.32 | 99 / 0.00 / 0.68 |

- Conclusion 1: ball size engages the thumb, direction does not. Reversing at 40 mm hands the thumb-side uphill work
  to the index (0.56 → 0.87), the thumb stays at 0. The control shows the extra training alone changes nothing.
- Conclusion 2: the price of size is robustness off-nominal (random tilt: drop 0.14 → 0.26 at 46 mm, 0.46 at 52 mm);
  at the real nominal tilt all sizes keep ~100% pace with ≤ 0.02 drops. Reverse is equal or slightly worse
  everywhere (52 mm: thumb 0.54 vs 0.76 at T = 4 s, track error 9.8 vs 4.6 mm).
- Looks (video frames, T = 8 s): the DR teacher keeps the thumb folded back at the wrist; at 46 mm it lies along the
  thumb-side ball as a guide; at 52 mm it wraps around the side and over the balls.
- Decision: final = forward, 52 mm (most thumb, nominal performance intact), + route A.

### Stage 2: final teacher and student (`pipeline10.sh`)
- `teacher_f52a`: fwd 52 mm + `--ramp --windup 0.3`, warm start from `teacher_f52`, 200M steps (45 min).
  `dagger_f52a`: ssm3 student as `dagger_ssm3_img2` (DR + visual DR + background composite, 10 iterations, 34 min).

| policy | random: pace% / drop / thumb | nominal T = 4 s: pace% / drop / thumb | nominal T = 8 s |
|---|---|---|---|
| teacher fwd 52 (no route A) | 54 / 0.46 / 0.82 | 98 / 0.02 / 0.76 | 99 / 0.01 / 0.80 |
| teacher fwd 52 + route A | 50 / 0.50 / 0.79 | 98 / 0.02 / 0.74 | 98 / 0.02 / 0.75 |
| … ball mass × 0.75 / × 1.35 | – | 99 / 0.01, 98 / 0.02 | 99 / 0.02, 97 / 0.03 |
| student (+ visual DR), 10 iterations | 40 / 0.59 / 0.77 | 94 / 0.05 / 0.73 | 98 / 0.02 / 0.75 |
| student, frozen pixels | – | 36 / 0.48 | 32 / 0.31 |

- Conclusion 3: route A costs ≤ 4 points off-nominal and nothing at nominal; |target − q| p99 drops from 0.29–0.72 to
  0.26–0.33 rad (nominal, T = 4 s). Ball mass 12.7–22.8 g makes no difference: print 52 mm balls, weigh, no retrain.
- Thumb posture vs the real blocked region (j2 > −0.4 and j1 < −0.6, where the real j1 stopped at −0.48): DR teacher
  95% of steps, 52 mm teachers 0% (thumb j2 ≈ −1.2, j3 ≈ 1.45: the thumb is rotated in front of the palm instead).
- Student: 4 points behind the teacher at nominal T = 4 s; the 52 mm episodes drop more under random tilt, so DAgger
  collected 190k samples (`dagger_ssm3_img2`: 387k) → longer run, stage 3.
- Thumb-contact reward (`--w_thumb 1`, fwd 40 mm, 250M steps, same protocol as stage 1): no effect (random 84 / 0.15 /
  thumb 0.07, nominal thumb 0.00 / 0.03). The reward pays only on touching and the warm-started policy never touches;
  a dense distance term would be the next try if 40 mm balls must stay.

### Stage 3: longer DAgger for the final student (`pipeline11.sh`)
- `dagger_f52a16`: same as `dagger_f52a` with 16 iterations (55 min, 326k samples).

| student | nominal T = 4 s: pace% / drop / thumb | nominal T = 8 s | random (tilt + DR + visual DR) |
|---|---|---|---|
| 10 iterations (`dagger_f52a`) | 94 / 0.05 / 0.73 | 98 / 0.02 / 0.75 | 40 / 0.59 / 0.77 |
| 16 iterations (`dagger_f52a16`) | 98 / 0.02 / 0.73 | 96 / 0.04 / 0.74 | 44 / 0.55 / 0.77 |
| teacher (`teacher_f52a`), same episodes | 98 / 0.02 / 0.75 | 98 / 0.02 / 0.75 | 48 / 0.51 / 0.79 |

- Conclusion 4: the student now matches the teacher at nominal T = 4 s (T = 8 s: 5 vs 3 drops of 128, noise level)
  and is 4 points behind off-nominal (10 iterations: 9). Frozen pixels: 35–40% pace → it uses the image.
- Real-test checkpoint: `out/rl/baoding_real/dagger_f52a16/student.pkl` (tracking, forward, 52 mm, route A).
  `baoding_server` reads the task from the checkpoint: 52 mm orbit (center z 94 mm), start pose with the fingers
  opened (index mcp 0.48), target within ±0.3 rad of the measured joint angle. Needs 52 mm white + yellow balls;
  any mass in 12.7–22.8 g. The image head has never seen real 52 mm balls (no `--check` frames yet).
- Report with video frames: `docs/results/baoding_thumb.html`.
- Open: real-hand check of the thumb (the 52 mm thumb posture avoids the region where the real j1 stopped, but the
  cause of that stop is unknown); off-nominal robustness of the 52 mm policies (random tilt drop ~0.5); a dense
  thumb term if 40 mm balls must stay.

## ADEPT-style reposing pretraining, hand only (2026-11-20; `repose_env.py`, `ppo.py`, `hpc/`)
Goal: a first intuition whether ADEPT (arXiv 2608.19182: RL pretraining on generic object reposing, then BC +
critic warm-up + conservative PPO post-training per task) works on the HX5. User constraints: hand only first (arm
later), motor current instead of fingertip tactile, cameras = scene D435 + wrist ELP, frugal Sol use, simplest
downstream first: a 50 mm wooden cube and a 50×50×135 mm red cuboid (rotation about the palm normal, next phase).
Comparison planned for the downstream: from scratch vs naive fine-tune vs ADEPT post-training, same budget.

### Env (`repose_env.py`, MuJoCo Warp)
- Palm up (no tilt), flat hand at reset. Object per world: box 50% (half extents 20–32 mm × 0.75–1.25 per axis,
  35%: one axis × 1.6–2.8, ≤ 70 mm), cylinder 30% (r 18–32 mm, half length 18–65 mm), sphere 20% (r 20–32 mm);
  density 300–700 kg/m³. Dropped from 9 mm above the palm in a random orientation.
- Goal: random rotation of the start orientation (angle 0.8 rad to ADR max, see `min_ang` below), resting height of
  that orientation + 0–10 mm, ±10 mm in the palm plane.
- Reward (ADEPT form): exp(−10·d_h) + 5·exp(−α·e_kp)·gate + 0.01·gate − 0.001·|a|². d_h = largest fingertip-to-
  surface distance, e_kp = mean distance of 8 keypoints (±40 mm cube in the object frame) to the goal, gate = thumb
  and any other finger each push > 1 N (MuJoCo contact sensors, net force per finger subtree).
- Episode 10 s (200 steps at 20 Hz); drop (center > 12 cm from the palm point or below the palm surface) ends it.
  Success = final e_kp < tol and not dropped.
- ADR level 0–50: gravity 0 → g (L 0–20), max goal angle 0.4 → π rad (L 0–30), α 15 → 30, tol 40 → 20 mm, physics
  DR width 0 → 1 (L 25–50): friction ×[0.6,1.2], kp ×[0.7,1.3], damping / armature ×[0.5,2], frictionloss ≤ 0.01,
  joint zero offset ±0.05 rad, current scale ×[0.8,1.2], action delay 1 / 2 steps (p 0.4 / 0.2), object kicks.
- Actor obs (184): noisy q (+ zero offset), q̇, targets, actuator force / 0.387 Nm (current proxy), last action,
  fingertips, noisy object pose and keypoints, goal, goal − object keypoints, shape one-hot, size, gravity scale.
  Critic (204): the clean version + object velocity + per-finger / palm contact force + DR summary + ADR level + time.
- Action: target deltas 0.15 rad per step, `ramp` + `windup 0.3` (Baoding v6 route A, the real `hand_node` path).
- Warp gotchas: per-world size needs `geom_size` + `geom_aabb` + `geom_rbound` (a stale aabb lets large objects sink
  ~1 cm); the two inactive geoms shrink to 0.1 mm inside the active one; an explicit inertial in MjSpec needs
  `ipos = 0` (default put the COM at the body position: the object tipped off the palm); `naccdmax` = 24 per world
  (default = naconmax runs the 16 GB GPU out of memory at 2048 worlds).

### PPO (`ppo.py`)
- Own loop (brax `ppo.train` has no ADR feedback and no separate actor / critic LR or frozen actor, both needed for
  post-training). Separate actor / critic MLPs (512, 256, 128, ELU), state-independent log-std, running obs
  normalization (clip 5), 32-step rollouts, 5 epochs × 8 minibatches, γ 0.99, λ 0.95, clip 0.2, entropy 1e-3,
  reward × 0.1; truncated steps masked out of GAE. ADR +1 when one iteration's success rate of finished episodes
  > 0.4 (at least 3 iterations apart).
- Smoke (laptop 4090, 2048 envs, 40M steps, ~7 min, ~95k steps/s incl. updates): KL-adaptive actor LR (target 0.01)
  kept the LR at 1e-6–6e-5 → ADR 6; fixed 3e-4 → ADR 8. Decision: fixed LR (`--ppo kl_target=0`).
- 40M fixed-LR policy at L = 8 (512 episodes): success 0.33 (sphere 0.60, box 0.29, cylinder 0.19), drop 0.23;
  contact fraction thumb 0.69, pinky 0.70, middle 0.35, ring 0.22, index 0.12, palm 0.43. The ADR keeps the
  success rate near its 0.4 threshold, so progress shows in the level, not in the success rate.

### First long runs: the ADEPT reward stalls (diagnosis)
- Sol `repose_pre` (job 2128123, A100, 4096 envs, ~93k steps/s ≈ the laptop at 2048 envs) and a local 400M
  continuation of the smoke run: per ADR level the mean success stays at 0.33 (local L 10–15: 0.32–0.33, per-iteration
  max 0.40–0.41). The level rose only on noisy iterations crossing 0.4, not on real progress. Sol job cancelled after
  22 min (118M steps, L 13, success 0.34).
- Goal-directedness check (local 176M steps, L 15, 1024 episodes, by start-to-goal angle): goals 0–0.3 rad end
  0.52 rad off (start 0.16: the grasp turns the object away), 1.5+ rad close only ~0.3 rad (1.63 → 1.31). The
  policy learned a thumb + pinky clamp (gate on 80% of steps) but not goal-directed reorientation; the successes are
  goals near where the clamp leaves the object.
- Fixes tested at the same budget (60M, 2048 envs, seed 0), all with a smoothed ADR criterion (goal success rate over
  the last 10 iterations at the level > 0.4): R0 = ADEPT reward; R1 = goal term without the gate (gate = 0.5 bonus);
  R2 = R1 + keypoint progress (100 × Δe_kp, ±0.5 per step) + 25 per goal reached, new goal from the current
  orientation on each success (classic in-hand recipe, as in `cube_env`).
- Result (fair test: every checkpoint in the same single-goal env at a fixed level, by start-to-goal angle): none of
  R0–R2 turns the object toward the goal (L 20, 0.5–1.0 rad: 0.75 → 0.87 / 0.96 / 0.97; 1.0–1.6 rad: 1.31 → 1.28 /
  1.44 / 1.41). R0 best (succ 0.15, thumb 0.65). R2's ADR 15 came from cheap hits (new goals near the current pose).
- Root cause: goal angle uniform in [0, ADR max] → many goals already within tol at reset: L 0 100%, L 5 79%,
  L 10 50%, L 15 34%, L 20 25%. The 0.33–0.38 plateau = that fraction; ADR rose on catch-and-hold alone.
- Fix `min_ang` = 0.8 rad (goal angle in [0.8, max(ADR max, 1.2)]): pre-solved 0% at every level. Same budget:
  R0 + min_ang success 0.07 → 0.37 over 60M (still rising, L 0) and turns the object (L 0: 0.90 → 0.72,
  1.10 → 0.87 rad; reach 0.51, drop 0.12, thumb 0.86); R2 + min_ang collapses (no contact, success 0.01).
  Chosen default: ADEPT gate + min_ang 0.8.
- Local check of R0 + min_ang (60M, L 0, 512 episodes): success 0.39 (sphere 0.76, cylinder 0.34, box 0.27), drop
  0.11; contact thumb 0.86, pinky 0.76, middle 0.44, index 0.09.
- Contact-gate discovery from scratch is fragile with min_ang 0.8: gate found in 1/4 runs (local 2048 envs seed 0 =
  r0m; seeds 1, 2 and Sol 4096 envs seed 0 stay at gate 0, reward ≈ 0.65 from the reach term only, 15M+ steps).
  With min_ang 0 every run finds it (seeds 0, 1, 2; gate 0.6–0.8 by 13M): near-start goals pay the gated goal term for
  simply holding the object.
- Two-stage (seed 1: min_ang 0 for 15M, then 0.8 to 60M): no collapse, success at L 1 rises 0.08 → 0.19 (still
  rising) but slower than r0m (0.37 at 60M); fair test L 2: 0.90 → 0.96 rad vs r0m 0.90 → 0.83 (the hold habit is
  unlearned slowly). Robust but slower; a shorter stage 1 is untested.
- Long run: Sol job 2223407 (`out/rl/repose/pre3`, 1 A100, 4096 envs, 2B steps, 7 h limit) restored from r0m 60M
  (`out/rl/repose/init/r0m_60M.pkl` on Sol). First Sol attempt from scratch (job 2222914) cancelled at 17M (gate 0).
- pre3 result (Sol, restored from r0m): ADR 11 at 320M, 17 at 583M, 20 at 845M, 24 at 1.07B; then NaN at it 7763
  (1.077B) for the rest of the 2B / 5 h 14 min (wasted ~0.9B). Fair test (deterministic, goals ≥ 0.8 rad), L 20:
  succ 0.05 (60M) → 0.27 (322M) → 0.35 (584M) → 0.40 (846M) → 0.44 (1056M), drop 0.21; 1.6–3.2 rad goals
  1.91 → 0.80 rad, 1.0–1.6: 1.30 → 0.62, 0.5–1.0: 0.90 → 0.49 (L 23: succ 0.40). Real goal-directed reorientation.
- NaN cause: the divergence check used isnan only, so an inf qpos/qvel was not reset and nan_to_num fed 3.4e38 into
  the obs → normalizer mean/var NaN (40/41 dims in step_01082M). Likely trigger: std grew 0.49 → 3.55 (per joint up
  to 17.6) because actions are clipped to ±1 and the 1e-3 entropy bonus is free once saturated; means saturated too
  (|μ| median 1.3–8.5, clipped on 60–95% of steps = bang-bang targets).
- Fixes: diverged = non-finite qpos or |qvel| ≥ 1e3 (also resets qacc_warmstart); PPO keeps the previous params / obs
  stats / optimizer state if an update is non-finite (logged SKIPPED); entropy 0, log_std ≤ 0 (also clamped on
  restore), rl_games bounds loss 1e-4·Σ relu(|μ| − 1.1)². Smoke from 1056M (2048 envs): KL 0.35 → 0.19, success held
  0.38–0.44, ADR 25.
- pre4 (Sol job 2240928, `out/rl/repose/pre4`, restored from pre3 step_01056M with the fixes, 1.06B → 3.2B in 5 h 43 min,
  ~105k steps/s): stable (0 skipped updates), std 0.86 → 0.27, but ADR stuck at 25 for all 2.1B steps (train success
  0.33–0.38) and KL rose 0.09 → 0.15. Fair test flat: L 20 succ 0.43 (1056M) → 0.43 / 0.43 / 0.42 / 0.41 (1.24B /
  1.63B / 2.42B / 3.2B); L 25 0.40 → 0.37. The plateau began at ~1B. Per shape (1056M, L 20): sphere 0.87, cylinder
  0.34, box 0.26; contact thumb 0.69, pinky 0.57, middle 0.39, palm 0.32, index 0.16.
- Lower LR does not lift the plateau: local 100M from 3.2B with actor / critic LR 5e-5 / 1e-4 (2048 envs): train
  success 0.31–0.37 at L 25, fair test 0.36 → 0.38 (noise); std kept shrinking 0.25 → 0.18.
- Pretraining result (stop here, 2026-11-22): `out/rl/repose/pre4/step_03200M.pkl` (same skill as 1056M, less
  saturated: mean clipped on 56% vs 84% of joint-steps, median |μ| 1.17 vs 3.9). Eval (512 episodes, goals ≥ 0.8 rad):
  L 10 succ 0.41 (box 0.29, cyl 0.24, sphere 0.94), L 20 0.37 (0.25 / 0.22 / 0.87), L 25 0.32 (0.18 / 0.18 / 0.83),
  drop 0.21–0.24; video `step_03200M_adr25.mp4`. Not trained with physics DR (ADR never passed 25).
  Open: why boxes / cylinders stay at ~0.2–0.3 (grasp style: wrap against the palm, index / ring rarely used).

## ADEPT-style post-training, hand only: scratch vs naive FT vs ADEPT (2026-11-22; `rotate_env.py`, `stand_env.py`, `bc.py`)
Question: does the reposing prior (`pre4/step_03200M.pkl`) plus conservative post-training beat training from scratch
on simple downstream tasks with the user's objects? Sim only, privileged teacher obs, physics DR off at every level.
Design (same for both tasks; user chose A then B, local GPU only):
- Arms × seeds 0, 1, 300M env steps each, 2048 envs: scratch (random init); naive FT (prior weights, standard PPO:
  actor / critic LR 3e-4, clip 0.2, no warm-up); ADEPT (prior → [BC if the obs changes] → critic-only warm-up
  20 iterations → actor LR 1e-5, clip 0.05, critic LR 3e-4). Obs normalizer stats come with the prior.
- Downstream ADR as in pretraining (α 15 → 30, tol 40 → 20 mm over L 0–50). Gravity: full at every level for the
  prior arms (the prior forgot g = 0: its normalized g feature at g = 0 is −3.6; zero-shot rotate at g = 0 drops 65%
  of cubes vs 0.4% at full gravity). Scratch first kept the 0 → g curriculum (L 0–20, `scratch_*`), assumed to be its
  best setting; on A the full-gravity control (`scratchg1_*`) was far better (50M: 0.47 vs 0.07 turns / ep), so
  full-gravity scratch is the main scratch arm (B: `scratchg1_s0/1`, curriculum control `scratch_s0` only).
- Fair eval: deterministic, 512 episodes, full gravity, L 20 and L 50. Warp rollouts are not deterministic: four
  identical evals of the prior (rotate, L 20) gave 0.37 / 0.35 / 0.31 / 0.30 turns per episode, so ±0.05 is noise.
- A, `rotate_env.py`: 50 mm cube (600 kg/m³ → 75 g, not weighed), starts face down with random yaw; goal chain of
  +90° about the palm normal (new goal = old goal + 90° on each hit), palm center, 5 mm above resting height.
  Reward = ADEPT terms + keypoint progress + 100 per hit (25 in R2; at the prior's slow pace a smaller bonus makes
  hovering just outside tol pay more than turning). Same obs as pretraining, so no BC. Metric: quarter turns / 10 s.
- B, `stand_env.py`: 50×50×135 mm cuboid (600 kg/m³ → 203 g, not weighed), starts lying with its long axis within
  ±45° of the finger direction; goal = nearest upright pose (minimal tilt, yaw kept, either end up) at the palm
  center, recomputed each step; success = upright within tol at the episode end. Student obs drops the 31 goal dims
  (153 actor / 173 critic), so the prior arms start from BC (`bc.py`: DAgger, β 1 → 0 over the first half, loss
  ((μ_s − μ_t)/σ_t)², 100 iterations = 6.55M steps, counted in their 300M; critic fresh). FT = BC + standard PPO.
- Feasibility (CPU check): the upright cuboid stays at 0° tilt on a flat or lightly curled palm-up hand at the palm
  center. CPU MuJoCo needs midphase off after resizing the object geom (the body BVH keeps the compiled 25 mm size).
- Zero-shot prior: A L 20 0.37 turns / ep (drop 0.4%), L 50 0.18. B L 0 / 20 / 50 success 0.18 / 0.15 / 0.07, drop
  ~9%. BC student (B): L 20 0.15, L 50 0.07, drop 8% (= teacher).
- A result (`out/rl/rotate/`, fair eval = quarter turns per 10 s, 512 episodes, full gravity; drop ≤ 1% everywhere):

  | arm | seeds | L 50 at 100M / 200M / 300M | L 20 at 300M | first ADR 50 |
  |---|---|---|---|---|
  | prior, zero-shot | – | 0.18 | 0.37 | – |
  | ADEPT (LR 1e-5, clip 0.05, warm-up 20) | 0, 1 | 1.3 / 2.3 / 3.2 (both) | 4.3 | 45M |
  | naive FT (LR 3e-4) | 0–3 | 6.8–7.4 / 11.0–11.4 / 12.3–13.3 | 13.1–13.8 | 35–38M |
  | scratch, full gravity | 1, 2, 3 | 17.6 / 13.9 / 11.6 → 19.1 / 16.0 / 12.9 | 13.5–19.6 | 38–49M |
  | scratch, full gravity | 0 | 0.03 / 0.03 / 0.31 (broke out at ~220M, ADR 39) | 1.05 | never |
  | scratch, g curriculum | 0, 1 | 0 (s1 never touches the cube, stopped at 100M) | 0 | never |
- A reading: the prior buys reliability, not peak speed. Naive FT is the most reproducible arm (4 seeds within ±0.5)
  and did not collapse (unlike ADEPT's naive-FT ablation). Scratch at full gravity is bimodal: 3 / 4 seeds find a
  fast gait by ~50M and end at or above FT, 1 / 4 stalls for 200M. ADEPT's conservative LR is too slow for a 300M
  budget (ADEPT used ~3B per task). The gravity curriculum blocks scratch here (the cube floats off at g ≈ 0).
- Checks: hand–cube penetration in CPU replay (6 worlds × 200 steps) is the prior's level for every final policy
  (median 0.4–0.6 mm, max 3.4–4.0 mm). Joint speed: post-trained gaits run near the action limit (3 rad/s), mean
  0.95 (ADEPT) / 1.26 (FT) / 1.43 (scratch s1) rad/s vs 0.43 for the prior; > 1 rad/s on 38–61% of joint-steps
  (likely too fast for the real hand, cf. Baoding v5). Gaits: FT / ADEPT use thumb + index + middle + pinky (ring
  < 4%); scratch seeds differ (s1: no middle finger; s3: no index finger).
- ADR caveat on A: with ~0 drops all episodes end together every 200 steps, so per-iteration goal rates (and the
  training "hits/ep") swing with how many episode ends fall in the 10-iteration window; early level-ups are partly
  this artifact (all arms alike). Fair evals are unaffected.
- B result (`out/rl/stand/`, fair eval = success at the episode end, L 50 = tol 20 mm, 512 episodes, full gravity):

  | arm | seeds | L 50 at 50M / 100M / 200M / 300M | first ADR 50 | final drop |
  |---|---|---|---|---|
  | prior zero-shot / BC student | – | 0.07 / 0.07 | – | 8% |
  | ADEPT (BC → warm-up 20 → LR 1e-5, clip 0.05) | 0, 1 | 0.90 / 0.96 / 0.98 / 0.99 (both) | 43M | 1% |
  | naive FT (BC → LR 3e-4) | 0–3 | 0.98–1.00 / 0.98–1.00 / 0.98–0.99 / 0.97–0.99 | 35–36M | ≤ 1% |
  | scratch, full gravity | 2 | 0.99 / 0.99 / 1.00 / 0.99 | 42M | 0 |
  | scratch, full gravity | 0, 3 | 0 / 0 / 0.99, 0.88 / 0.99 | 143M, 214M | 0.4% |
  | scratch, full gravity | 1 | 0 / 0 / 0 / 0 (L 20: 1.00; steady 22.7 mm error) | never (L 44) | 0 |
  | scratch, g curriculum (s1–3: 200M) | 0–3 | 0.98–1.00 / 0.97–1.00 / 0.99–1.00 / 1.00 (s0) | 37–43M | ≤ 1% |
- B reading: against full-gravity scratch the prior looked like a big win (all 4 FT seeds by 50M vs 1 / 4 scratch),
  but scratch with the gravity curriculum (the pretraining recipe: the cuboid floats at g ≈ 0 and is easy to turn
  upright) solves B as fast and as reliably as FT: 4 / 4 seeds at ADR 50 by 37–43M, ≥ 0.97 at 50M. The best scratch
  setting is task dependent (A: the curriculum blocks scratch; B: it makes scratch as good as FT). Final success
  saturates (~0.98–1.00) for every arm. ADEPT's conservative LR is enough here (small change from the BC student) and
  matches FT by 200M; naive FT never collapsed. Two stances: lifted 5 mm by the fingers (e_kp ~1–3 mm, palm contact
  ~0.1) or resting on the palm (e_kp ~4.4 mm, palm ~0.4–0.7; ADEPT, FT s2 / s3).
- B checks: penetration at the prior's level (median 0.3–0.6 mm, max ≤ 3.6 mm); joint speed mean 0.38 (FT) / 0.42
  (ADEPT) / 0.59 (scratch) rad/s, > 1 rad/s on 12–21% of joint-steps: a quick flip, then a static hold, much
  slower than A.
- Overall (hand only, sim, no physics DR; 2026-11-23):
  - Scratch is very seed and setup dependent (A full gravity: 3 / 4 fast, 1 / 4 stuck 200M; A curriculum 0 / 2;
    B full gravity 42M–never; B curriculum 4 / 4 fast). From the prior, FT is reproducible on both tasks with one fixed
    setting (8 / 8 seeds, tight spread).
  - The prior did not raise mean or peak performance on these simple in-distribution tasks: A mean FT 12.7 vs scratch
    12.1 (lucky scratch seeds reach 16–19; FT keeps the prior's slower grasp); B equal to well-set-up scratch. Its value
    here is reliability and not having to find the right scratch setup per task. Pretraining cost ~10× one downstream
    run, so for one or two simple tasks extra scratch seeds are cheaper.
  - ADEPT post-training: naive FT never forgot the prior, so the conservative LR / clip only cost speed (A 3.2 vs 12.7
    at 300M; B 0.89 vs 0.98 at 50M). The critic warm-up was not isolated (ADEPT vs FT differ in warm-up + LR + clip).
  - Not tested: hard tasks scratch cannot solve (ADEPT's claim; e.g. pen / Rubik), physics DR, real hand.
  - Caveats: one pretraining run, eval noise ±0.05 (A), 2–4 seeds per arm. A's reward paid for speed without limit:
    gaits ran at the action limit (future continuous tasks: target / capped rate, then reward robustness).

## ADEPT-style arm + hand reposing pretraining (2026-11-24; `arm_repose_env.py`)
Scope (user, 2026-11-24): pretraining only (downstream later), ADEPT's full task (object on the table → grasp, lift,
reorient, transport to a 6D goal in the air) with the hand starting near the object, local GPU, arm joint speed
≤ 0.6 rad/s, wrist_3 within home ± π (hand cables). ADEPT paper reference: reward as hand-only, 16 primitives
(scale 0.5–1 by ADR), 4 s episodes at 60 Hz, joint-space geometric fabric (Δq ≤ 0.1 rad/step, acceleration caps,
31 collision spheres), ADR (gravity, scale, fabric damping, goal sharpness), PBT 16 × 8B steps per member. The paper
does not state the table / spawn / goal regions, the start pose or the termination rules.

### Table height (assumed 0.71 m, to be measured)
- `lab_scene` = ros2_ur xacro: base_link at z 1.0, table top 0.61 (0.39 m below base_link). The arm kinematics are
  calibrated; the table box is a fixture entered by hand (the xacro camera pose is also uncalibrated).
- FK of recorded real joint states (ros2_ur lerobot sets) with that model: the hand never goes below z 0.72. Red-block
  pinch (29 eps): lowest fingertip 0.734–0.749 at the grasp, while the wrist camera shows the fingertips ~1–2 cm above
  the table next to a ~3 cm block; cap twist (15 eps, bottle 140 + cap 25 mm): 0.836–0.866 → table ≈ 0.69–0.70;
  blue cup 0.768–0.809. With 0.61 the fingers would be 12–14 cm above the table at a pinch. The 11-23 camera fit gave
  ~0.72. With 0.71 the arm links of the real recordings clear the table by ≥ 3.1 cm (wrist_1, red block), ≥ 5.3 cm
  (forearm).
- If confirmed, ros2_ur's table collision box is ~10 cm below the real table (its collision checks do not protect the hand).
- Palm-down reachability (palm centre 10 cm above the table, 8 finger yaws, no workcell contact): table 0.61 → only a
  strip near the robot (y −0.4 to −0.6, 1–4 yaws); 0.71 → x −0.35 to 0.45, y −0.8 to −0.4, 4–8 yaws at the centre.

### Env (`arm_repose_env.py`, MuJoCo Warp, 26 DoF)
- Scene: `lab_scene` + table at `TABLE_Z` 0.71; RL thumb yaw range (−1.57, not the real −3.14); a 4 × 4 × 3 cm
  collision box for the wrist ELP camera. Contacts: object–robot, object–workcell, robot–workcell (table, stand, wall)
  + the hand self pairs; no arm self-collision; camera rig and floor off. Arm big-joint servo damping kv 400 → 100
  (lag 0.12 → 0.027 rad at 0.6 rad/s; wrists 0.027 rad).
- Object: repose_env primitives (box 20–32 mm half extents, 35% elongated up to 70 mm; cylinder r 18–32 mm, half
  length 18–65 mm; sphere r 20–32 mm; 300–700 kg/m³; includes the 50 mm cube and the 50 × 50 × 135 cuboid), lying on
  a random face (6 axis rotations) with random yaw in a 30 × 25 cm rectangle (x −0.05 to 0.25, y −0.725 to −0.475).
- Start: arm from a bank of 256 IK configs (palm down, tilt ≤ 0.25 rad, palm centre 12–18 cm above the rectangle
  ± 5 cm, fingers within 60° of world −y, elbow-up branch near `LAB_HOME`, robot ≥ 3 cm from the table) + 0.02 rad
  noise; open hand. The hand is not placed over the object (reach is part of the task).
- Goal: object centre 10–25 cm above a random point of the rectangle; orientation = start rotated by a random angle
  ≤ ADR max (0.4 → π over L 0–30). Single goal per episode, 10 s (200 steps at 20 Hz). Success = final keypoint error
  < tol (40 → 20 mm). No goal is solved at reset (≥ 10 cm away).
- Reward: ADEPT form as hand-only (reach exp(−10·d_h) + 5·exp(−α·e_kp)·gate + 0.01·gate − 0.001|a|²) − hand-table
  penalty 0.02·(F − 5 N), capped at 1. Episode ends (terminal) when an arm link (shoulder … hand mount, incl. the
  wrist camera) touches the workcell (`ep_crash`) or the object leaves the table (below the top − 3 cm, > 45 cm from
  the rectangle centre, or > 60 cm above).
- Action 26-dim: hand as hand-only (0.15 rad/step targets, windup 0.3, ramp); arm through `arm_filter` (velocity
  a · 0.6 rad/s, commanded-velocity change ≤ 4 rad/s² · dt, target within 0.1 rad of the measured joints, joint limits
  = home ± (1.5, 1.6, 1.4, 2, 2, π), elbow ≤ π), linear ramp over the 50 ms step (like servoJ streaming). The same
  function runs with numpy for the real arm.
- Obs: actor 217 (arm q / q̇ / target, hand q / q̇ / target / current proxy, last action, palm position + normal +
  finger axis, fingertips, noisy object pose + keypoints, goal, goal − object keypoints, shape, size, gravity scale;
  positions relative to the rectangle centre on the table); critic 239 (+ object velocity, contact forces incl.
  hand-table and arm-workcell, DR summary, ADR level, time). Physics DR (hand) and action delay as hand-only, L 25–50.
- Warp buffers: 48 contacts, 24 CCD, 300 constraint rows per world (random actions: ~3.5 contacts, ≤ 62 rows; 800
  rows ran the 16 GB GPU out of memory at 2048 worlds).

### P0 checks
- Throughput (2048 worlds, laptop 4090): env alone 44.7k steps/s; PPO training ~68k steps/s (≈ 4 h per 1B steps).
- Random actions (std 0.3): before the 3 cm start clearance most episodes ended in a crash (wrist_1 on the table:
  IK starts had wrist_1 0–2 cm above it); with it 1728 / 2753 episode ends are crashes (mostly wrist_1), the rest drops /
  timeouts. Palm-down grasps of low objects put wrist_1 close to the table: the fingers must reach ~10 cm below the
  palm (real red-block grasps: palm centre 15–18 cm above the table).
- Lift feasibility: a scripted "palm onto the object top" grasp is infeasible (wrist_1 into the table); not pursued
  further. This hand model lifted objects 15 cm in sim in task #1 and the real robot did these pinches; lifting at full
  gravity is checked by RL (`lift` at ADR ≥ 20).
- Smoke run (`out/rl/arm/smoke_s0`, 30M steps, ~7.5 min, still ADR 0 = zero gravity): training success 0.02 → 0.28,
  gate 0.79, lift 0.78, crash 0.03/ep. Eval (512 eps, ADR 0): success 0.375 (box 0.45 / cyl 0.31 / sph 0.28), drop 0.03,
  crash 0.02, e_kp 50 mm. Video: the hand descends, wraps the object (thumb 0.79) and carries it to the goal; no
  table-pushing exploit seen. Zero gravity makes lifting trivial, so the real check is past ADR 20.

### P1 (3 seeds x 200M, `out/rl/arm/p1_s*`)
- Seed 0: ADR 21 at 200M (full gravity from ADR 20), training success 0.43, lift 0.75, crash 0.07/ep, KL ~0.13 (as in
  hand-only pre4). Eval (1024 eps): ADR 0 success 0.58 / drop 0.09 / crash 0.05; ADR 20 success 0.44 (box 0.46 / cyl
  0.40 / sph 0.46), drop 0.03, crash 0.07, e_kp 36 mm. Video at ADR 20: objects held in the air at the goal; one world
  ends with the hand flat on the table next to the object.
- Crashes at ADR 20: wrist_1 58%, forearm 29%, wrist_2 13%, median force ~120 N; ~1% of episodes crash in the first
  5 steps. Cause: a few start-bank configs fold the wrist back and pass 0–4 mm from the stand, and the 0.02 rad reset
  noise pushes them into it (bank only rejected penetration). Fixed after P1 (`STAND_CLEAR` 2 cm to stand / wall):
  seed-0 policy, ADR 20: early crashes 8 → 1 / 1024, all crashes 69 → 66 (the rest are mid-episode, mostly wrist_1).
- Seed 1: ADR 27 at 200M, training success 0.34–0.39, lift 0.74, crash 0.06–0.09/ep; mean hand-table force rises with
  ADR (1.1 → 3.7 N; penalty starts at 5 N).
- Seed 2: ADR 28 at 200M, training success 0.34–0.41, lift 0.73, crash 0.04–0.06/ep, table force up to ~5 N.
- Gate passed 3/3: every seed grasps and lifts at full gravity (lift ≥ 0.73 past ADR 20) and climbs ADR at the same
  rate (ADR ~7 at 50M, 14–15 at 77M, 21–28 at 200M); training success hovers at the 0.4 level-up threshold.

### P2 (`out/rl/arm/pre`, seed 0, 4B steps, fixed start bank)
- `--ppo save_every=1500` (one checkpoint per ~100M steps).
- ADR pace: 15 at 100M, 20 at 157M, 25 at 213M (P1 pace), then slow: 27 at 294M, 28 at 590–785M, 30 at 872M.
  Over 300–870M: training success 0.35–0.40, lift 0.79 → 0.70, crash 0.05–0.11/ep, table force 3–5 N, KL 0.13 → 0.2–0.26
  (fixed LR 3e-4; hand-only pre4 was 0.1–0.16). Hand-only pre4 also sat at ADR 25 for 1.5B steps.
- Eval (1024 eps), 196M → 872M: ADR 20 success 0.47 → 0.48 (drop 0.04 → 0.09, crash 0.05 → 0.07); ADR 30 success
  0.29 → 0.35 (drop 0.05 → 0.10). Video at ADR 30: the wrist reorients for large goal rotations; failures are
  knocked-away objects with the hand then resting flat on the table (the table-force rise).
- 1.55B: ADR 35 (31 at 980M, 33 for 1.18–1.47B); KL back to 0.17–0.2, crash 0.05–0.09, drop 0.07–0.12, table force
  ~4.5 N. Eval: ADR 30 success 0.39 (196M 0.29, 872M 0.35), drop 0.09, crash 0.04; ADR 35 success 0.39.
- 1.85B (ADR 38): eval at ADR 38 success 0.40, drop 0.09, crash 0.06. Video: large goal rotations via the wrist
  (palm sideways / hand pointing down), little in-hand regrasping; thin cylinders still get knocked away.
- 2.11B: ADR 40 (37 at 1.67B, 39 at 1.83B), KL 0.13–0.16, crash ~0.03, table force 3–4.5 N.
- End (4B, 18.3 h, ~61k steps/s): ADR 46 (44 for 3.0–3.55B, 45 at 3.6B). Training success 0.37, lift 0.71, drop 0.09,
  crash 0.06, table force 3–5.6 N, KL 0.10, std 0.23 → 0.30 over 3–4B.
- Fair evals (1024 eps, deterministic; success / drop / crash / median e_kp mm):

  | ckpt | ADR 20 | ADR 30 | ADR 40 | ADR 46 |
  |---|---|---|---|---|
  | 196M | 0.47 / .04 / .05 / 34 | 0.29 / .05 / .06 / 51 | 0.17 / .06 / .07 / 57 | 0.13 / .09 / .08 / 60 |
  | 983M | 0.55 / .09 / .07 / 27 | 0.41 / .08 / .07 / 37 | 0.32 / .11 / .09 / 42 | 0.26 / .11 / .10 / 47 |
  | 1966M | 0.56 / .08 / .04 / 25 | 0.42 / .09 / .05 / 35 | 0.36 / .10 / .07 / 41 | 0.32 / .10 / .08 / 43 |
  | 2949M | 0.60 / .07 / .03 / 21 | 0.45 / .10 / .05 / 34 | 0.42 / .11 / .05 / 32 | 0.36 / .12 / .05 / 41 |
  | 4000M | 0.61 / .08 / .03 / 20 | 0.48 / .08 / .04 / 30 | 0.41 / .09 / .05 / 34 | 0.37 / .11 / .06 / 36 |

  Better at every level up to 3B; 3B → 4B is flat (±0.03), i.e. the plateau stop rule is met.
- Final at ADR 46: box 0.41 / cyl 0.32 / sph 0.33; thumb contact 0.67, palm 0.06 (fingertip grasps). Crashes 67/1024:
  wrist_1 87%, median 154 N, mid-episode (median step 61); early crashes 1. A real deployment needs a table-clearance
  guard on the arm command (wrist_1 is the body to watch).
- Videos (`out/rl/arm/pre/step_04000M_adr{30,40,46}.mp4`): large goal rotations are done by the wrist (hand sideways /
  pointing down) with little in-hand regrasping; the persistent failure is a thin cylinder (19 mm) knocked away, after
  which the hand rests on the table.

## Arm downstream: insert a cuboid into a free square frame (2026-11-25; `arm_insert_env.py`)
User (11-25): table top = the scene-camera real2sim estimate 0.72 m; downstream = insert a cuboid into a '口'-shaped part,
both free on the table, small clearance; arms scratch / naive FT / ADEPT only; real robot later. User choices: the red
cuboid 50 × 50 × 135 mm, final clearance 2 mm per side, success = fully inserted (the hand may still hold it).
- Table 0.71 → 0.72 (`TABLE_Z`): prior on its own task, 1024 eps: ADR 20 0.59 (0.61 at 0.71), ADR 46 0.36 (0.37); no
  retraining.
- Env (subclass of `ArmReposeEnv`, same obs / reward / termination, so the prior loads without BC): frame = 4 box walls,
  30 mm high, 15 mm thick, hole 50 mm + 2 × clearance, 0.1 kg, free joint; cuboid 600 kg/m³ (203 g) starts lying (random
  long face, random yaw); both in the 30 × 25 cm spawn rectangle, centres ≥ 14 cm apart, frame yaw random. Goal = the
  cuboid's inserted pose in the frame (upright, square axes along the frame, nearest of the 8 symmetric poses) from the
  current frame pose every step. ADR: L 0–25 goal 2 cm above the frame top; L 25–50 it descends to full depth while the
  clearance shrinks 8 → 2 mm; tol 40 → 10 mm, α 15 → 30. Physics DR off. Full gravity; scratch uses the pretraining
  0 → g ramp over L 0–20 (`--g_curriculum 1`). 300 steps (15 s). Frame > 0.45 m from W0 or tipped > 45° ends the episode
  (`ep_lost`, counted in drop). Fair metric `ins`: at the episode end bottom ≤ 5 mm above the table, centre inside the
  hole, tilt < 10°.
- Model detail: geoms created at the body origin get `geom_sameframe` and ignore later `geom_pos` edits; the frame walls
  are created off-origin. CPU drop test (arm parked): aligned or 3° yawed cuboid drops to the bottom at 2 and 8 mm, the
  frame stays (0.5 mm); on the wall it rests on top; 1 cm off pushes the frame 8–14 mm.
- Buffers: prior rollouts ≤ 29 contacts / world, nefc ≤ 245 → (48, 24, 320); (96, 32, 500) ran out of GPU memory.
  Training ~41–43k steps/s at 2048 envs (≈ 6.5 h per 1B).
- Zero-shot prior (1024 eps): L 0 success 0.54 (picks the cuboid, stands it up above the frame), lost 11%, crash 6%;
  L 25 0.37; L 50 0.00 (ins 0.001), lost 25%, crash 22% (the arm goes for the low goal and hits the table).
- Runs (`out/rl/insert/chain.sh`, 1B steps each, seeds 0 then 1, save every ~50M): `adept_s*` (prior → critic
  warm-up 20 → actor LR 1e-5, clip 0.05), `ft_s*` (prior, PPO defaults), `scratch_s*` (random init, g curriculum).
- Actual speed ~50k steps/s (5.5 h per 1B).

### Results (fair evals: 1024 eps, deterministic, fixed ADR; `<ckpt>_adr<L>_eval.json`)
| run | step | ADR reached | L 25 success | L 40 success | L 50 ins | L 50 lost | L 50 crash |
|---|---|---|---|---|---|---|---|
| prior (zero-shot) | – | – | 0.37 | – | 0.001 | 0.25 | 0.22 |
| adept_s0 | 245M | 38 | 0.61 | 0.29 | 0.003 | 0.22 | 0.16 |
| adept_s0 | 491M | 40 | 0.66 | 0.39 | 0.008 | 0.20 | 0.10 |
| adept_s0 | 737M | 42 | 0.69 | 0.45 | 0.005 | 0.12 | 0.08 |
| adept_s0 | 1000M | 43 | 0.70 | 0.49 | 0.013 | 0.10 | 0.08 |
| ft_s0 | 245M | 50 | 0.59 | 0.51 | 0.18 | 0.07 | 0.09 |
| ft_s0 | 491M | 50 | 0.29 | 0.14 | 0.62 | 0.05 | 0.04 |
| ft_s0 | 737M | 50 | 0.35 | 0.08 | 0.73 | 0.05 | 0.04 |
| ft_s0 | 1000M | 50 | 0.31 | 0.07 | **0.75** | 0.05 | 0.04 |
| scratch_s0 | 245M | 50 | 0.02 | 0.02 | 0.75 | 0.07 | 0.04 |
| scratch_s0 | 491M | 50 | 0.01 | 0.03 | 0.64 | 0.08 | 0.05 |
| scratch_s0 | 737M | 50 | 0.02 | 0.07 | 0.67 | 0.09 | 0.05 |
| scratch_s0 | 1000M | 50 | 0.01 | 0.02 | 0.65 | 0.10 | 0.05 |
| adept_s1 | 245M | 38 | 0.60 | 0.27 | 0.005 | 0.24 | 0.14 |
| adept_s1 | 491M | 40 | 0.66 | 0.39 | 0.001 | 0.14 | 0.09 |
| adept_s1 | 737M | 42 | 0.69 | 0.43 | 0.005 | 0.15 | 0.09 |
| adept_s1 | 1000M | 43 | 0.71 | 0.49 | 0.009 | 0.12 | 0.08 |
| ft_s1 | 245M | 45 | 0.64 | 0.52 | 0.06 | 0.08 | 0.08 |
| ft_s1 | 491M | 50 | 0.20 | 0.27 | 0.49 | 0.05 | 0.02 |
| ft_s1 | 737M | 50 | 0.17 | 0.14 | 0.68 | 0.05 | 0.03 |
| ft_s1 | 1000M | 50 | 0.24 | 0.13 | **0.72** | 0.05 | 0.05 |
| scratch_s1 | 245M | 50 | 0.06 | 0.22 | 0.30 | 0.09 | 0.04 |
| scratch_s1 | 491M | 50 | 0.06 | 0.10 | 0.41 | 0.11 | 0.04 |
| scratch_s1 | 737M | 50 | 0.06 | 0.07 | 0.36 | 0.11 | 0.03 |
| scratch_s1 | 1000M | 50 | 0.04 | 0.13 | 0.38 | 0.10 | 0.04 |

Sample efficiency, L 50 `ins` (1024 eps) at 49 / 98 / 147 / 196 / 245M: adept_s0 0 / 0 / 0 / 0 / 0; ft_s0 0 / 0 / 0.02 /
0.07 / 0.17; scratch_s0 0 / **0.62** / 0.68 / 0.72 / 0.75. First step at ADR ≥ 40 / 50: adept 389M / –, ft 79M / 275M,
scratch 62M / 77M (g curriculum: ADR 20 = full gravity at 43M).

- adept_s0: ADR 39 by 300M, then ~1 level / 150M (success 0.30–0.36 against the 0.4 threshold); 1B ends at ADR 43.
- Failure breakdown, adept_s0 1000M (final state of the first episode, scratchpad `ins_diag.py`): at L 50 (2 mm)
  inserted 0.02, frame lost 0.11, crash 0.06, upright over the hole but stuck 0.13, **tilted 0.67** (61% still held;
  85% of them centred over the hole; tilt median 24°, p10–p75 12–38°; lowest corner median 24 mm above the table, i.e.
  ~6 mm inside the 30 mm frame) → the cuboid jams tilted in the hole entrance. L 43 (3.7 mm): upright and partly in
  0.33, tilted 0.45. 40% of L 50 episodes get the cuboid upright over the hole, but the median deepest point is 24 mm
  (6 mm in). Video `adept_s0/step_01000M_adr50.mp4`.
- ft_s0 (PPO defaults, LR 3e-4): ADR 36 at 38M, 50 by ~240M; training ep_ins 0.66 at 654M, 0.80 at 1B. Forgets the
  intermediate goals (L 25 / 40 success 0.3 / 0.07: it inserts to the bottom whatever the goal height). L 50 breakdown
  (1000M): inserted 0.74–0.78 (run-to-run ±0.02), tilted 0.11, frame lost 0.04, crash 0.03. Real insertions: in the
  inserted episodes the cuboid's bottom first rises ≥ 43 mm (p10, walls 30 mm) and the frame rises ≤ 25 mm (not lifted
  over the cuboid), but the frame is pushed around: xy shift median 52 mm, p90 127 mm, max tilt median 9°, p90 19°.
  Video `ft_s0/step_01000M_adr50.mp4` (inserts with the hand low over the table, palm down).
- So far: ADEPT's conservative update (LR 1e-5, clip 0.05) cannot leave the prior's 'hold above the goal' behaviour
  for the contact-rich last stage; naive FT gets through.
- scratch_s0 (random init, g 0 → 1 over ADR 0–20): fastest by far (ins 0.62 at 98M), peak 0.75 at 245M, then 0.65 at
  1B with lost 0.07 → 0.10. Forgets the intermediate goals like ft. L 50 breakdown (1000M): inserted 0.68, tilted 0.14,
  frame lost 0.09, crash 0.05. Real insertions (cuboid bottom first lifted ≥ 83 mm p10, frame rise ≤ 46 mm) but after
  inserting it drags the frame + cuboid along the table: frame xy shift median 153 mm, p90 251 mm (ft 52 / 127 mm);
  the goal follows the frame, so nothing penalises it; the drag ends some episodes as frame lost (> 0.45 m from W0).
  Video `scratch_s0/step_01000M_adr50.mp4`.
- Seed 0 picture: the reposing prior does not speed up insertion (scratch with the g curriculum is ~3× faster to 0.6);
  naive FT ends highest (0.75 vs 0.65 at 1B); ADEPT's conservative update fails. Confound: scratch gets the gravity
  curriculum, FT / ADEPT start at full gravity (as agreed). Seed 1 running.
- ft_s1: ADR 50 at 361M (s0 275M); L 50 ins at 49 / 98 / 147 / 196 / 245M 0 / 0 / 0.01 / 0.02 / 0.06, 1B 0.72
  (s0 0.75). Breakdown (1000M): inserted 0.73, tilted 0.11, lost 0.05, crash 0.04; frame xy shift in inserted
  episodes median 63 mm, p90 128 mm (as s0); cuboid lifted ≥ 45 mm (p10) before going in.
- scratch_s1: much slower than s0 (ADR 40 / 50 at 88M / 281M vs 62M / 77M); L 50 ins 0.24 at 196M, peak 0.41 at 491M,
  0.38 at 1B. Breakdown (1000M): inserted 0.35, tilted 0.36 (jammed in the entrance, as adept), lost 0.10, crash 0.04;
  drags the frame (inserted episodes: xy shift median 109 mm, p90 188 mm).

### Summary (3 arms × 2 seeds × 1B, L 50 = fully inserted at 2 mm clearance)
L 50 `ins` per checkpoint (1024 eps):

| step | adept s0 | adept s1 | ft s0 | ft s1 | scratch s0 | scratch s1 |
|---|---|---|---|---|---|---|
| 98M | 0.004 | 0.001 | 0.004 | 0.002 | 0.62 | 0.002 |
| 196M | 0.001 | 0.006 | 0.07 | 0.02 | 0.72 | 0.24 |
| 245M | 0.003 | 0.005 | 0.18 | 0.06 | 0.75 | 0.30 |
| 491M | 0.008 | 0.001 | 0.62 | 0.49 | 0.64 | 0.41 |
| 737M | 0.005 | 0.005 | 0.73 | 0.68 | 0.67 | 0.36 |
| 1000M | 0.013 | 0.009 | **0.75** | **0.72** | 0.65 | 0.38 |

- ADEPT (critic warm-up, actor LR 1e-5, clip 0.05): fails on both seeds (ADR 43, ins ≈ 0.01): too small an update to
  leave the prior's hold-above-the-goal behaviour; ends with the cuboid tilted and jammed in the hole entrance.
- Naive FT: best and consistent at 1B (0.75 / 0.72), but slow (ins ≥ 0.5 only after ~450M).
- Scratch (with the g curriculum): seed-dependent (0.65 / 0.38 at 1B); s0 was the fastest of all (0.62 at 98M), s1
  not. Both scratch seeds drag the frame + cuboid along the table after inserting (no penalty: the goal follows the
  frame).
- All post-trained policies forget the intermediate (partial-depth) goals; irrelevant to the task.
- Prior value here: final level and seed robustness (FT), not sample efficiency. Its pretraining habit (hold the
  object in the air at the goal) is a local optimum for a contact-rich last stage.

### Round 2: random sizes + frame penalty (2026-11-27)
User (11-27): drop ADEPT; add a frame-disturbance penalty; a general policy over cuboid / frame sizes (no real parts
yet), the frame varies too; table 0.74 m (measured 11-26).
- Table 0.72 → 0.74: prior on its own task (1024 eps) ADR 20 0.60, ADR 46 0.37 (0.59 / 0.36 at 0.72); unaffected.
- Sizes per episode (`RANGES`): cuboid side 40–60 mm (square section), length 100–140 mm (inside the prior's box
  range: half extents ≤ 70 mm); frame height 20–40 mm, wall 10–20 mm, final clearance 2–4 mm per side (8 mm → final
  over L 25–50); frame density 800 kg/m³ (nominal 99 g), cuboid 600 (96–302 g). The policy sees the cuboid size (prior
  obs), not the frame's. `--fixed_size 1` = `NOMINAL` only.
- Frame penalty per step: 5 × (xy shift from the start − 1 cm)⁺ + 2 × (1 − cos tilt); new metrics `ep_fshift` (eval:
  `fshift_mm_p50/p90` over episodes that ran to the end) and `ep_nan`.
- CPU drop test at the size extremes (`out/rl/insert/scripts/drop_test.py`; needs `mjDSBL_MIDPHASE`, the compile-time
  BVH ignores runtime geom sizes): aligned / 3° yaw drops to the bottom everywhere, on a wall it rests on top; 1 cm off
  tips over or slides in pushing the frame (2 / 5 cases went NaN on CPU). GPU rollouts (1024 worlds × 300 steps, prior
  and ft / scratch policies): 0 NaN ends; contacts ≤ 28.6 / world (pool 48), nefc ≤ 255 (320): buffers unchanged.
- Single-size policies on the new env, L 50 `ins` (1024 eps), nominal / random sizes: ft_s0 0.70 / **0.53**,
  scratch_s0 0.64 / **0.16** (crash 0.23); prior L 0 success 0.54. The FT policy (prior trained on many sizes)
  transfers to unseen sizes far better than scratch.
- Runs (`out/rl/insert/chain2.sh`, 1B each): ft_var_s0, scratch_var_s0, ft_var_s1, scratch_var_s1, then ft_fix_s0
  (control: nominal size, same table / penalty). First FT iterations: value loss ~4800 (penalty → bigger critic
  mismatch), success dips (drop 0.3, crash 0.2 at it 20–30 of a smoke run).
- Size-set evals, L 50 `ins` at 1B (1024 eps; `out/rl/insert/scripts/sweep.sh`; var = training ranges, nom = 50 × 135 /
  30 / 15 / 2 mm, small = 40 × 100 and large = 60 × 140 with random frames, tight = 2 mm clearance, ood_s = 35 × 90,
  ood_l = 65 × 150; frame shift median / p90 mm on var):

| policy | var | nom | small | large | tight | ood_s | ood_l | lost (var) | crash (var) | fshift (var) |
|---|---|---|---|---|---|---|---|---|---|---|
| ft_s0 (round 1, single size, no penalty) | 0.54 | 0.69 | 0.29 | 0.62 | 0.50 | 0.12 | 0.43 | 0.06 | 0.08 | 55 / 139 |
| scratch_s0 (round 1, single size) | 0.17 | 0.64 | 0.04 | 0.08 | 0.16 | 0.00 | 0.01 | 0.19 | 0.24 | 113 / 300 |
| ft_var_s0 | **0.64** | 0.66 | 0.54 | 0.67 | 0.64 | 0.36 | 0.54 | 0.04 | 0.04 | 39 / 101 |
| scratch_var_s0 | 0.53 | 0.53 | 0.35 | 0.53 | 0.51 | 0.10 | 0.39 | 0.07 | 0.05 | 55 / 132 |
| ft_var_s1 | 0.63 | 0.65 | 0.45 | 0.66 | 0.59 | 0.27 | 0.54 | 0.05 | 0.06 | 38 / 112 |
| scratch_var_s1 | 0.56 | 0.61 | 0.33 | 0.56 | 0.51 | 0.13 | 0.40 | 0.08 | 0.06 | 43 / 111 |
| ft_fix_s0 (control: nominal only, table 0.74, penalty) | 0.62 | **0.72** | 0.29 | **0.71** | 0.57 | 0.14 | 0.57 | 0.04 | 0.03 | 46 / 113 |

- ft_var_s0: ADR 40 / 45 / 50 at 188 / 331 / 425M (ft_s0 79 / 216 / 275M); var `ins` 0.06 / 0.44 / 0.58 / 0.64 at
  245 / 491 / 737M / 1B. Smallest cuboids hardest; a little below the single-size policy at the nominal size.
- scratch_var_s0: stuck at ADR 0 (zero gravity, success 0.2–0.3, drop 0.3) until 154M, then ADR 20 / 40 / 50 at
  176 / 304 / 407M; var `ins` 0.01 / 0.43 / 0.49 / 0.53 at 245 / 491 / 737M / 1B (ft_var_s0 0.06 / 0.44 / 0.58 / 0.64).
  Below ft_var on every size set, most at the small / out-of-range sizes; pushes the frame more (55 vs 39 mm).
- ft_var_s1: ADR 40 / 45 / 50 at 212 / 447 / 577M (slower than s0); var `ins` 0.03 / 0.16 / 0.51 / 0.63 at
  245 / 491 / 737M / 1B, training `ins` still rising at the end (0.60 last 100M).
- scratch_var_s1: ADR 0 until 150M (as s0), ADR 50 at 497M; var `ins` 0.00 / 0.28 / 0.50 / 0.56 at 245 / 491 / 737M / 1B.
- Round 2 so far (2 seeds, var `ins` at 1B): FT 0.64 / 0.63 vs scratch 0.53 / 0.56. FT is ahead on every size set,
  most on the small (0.54 / 0.45 vs 0.35 / 0.33) and out-of-range sizes (ood_s 0.36 / 0.27 vs 0.10 / 0.13, ood_l 0.54 /
  0.54 vs 0.39 / 0.40). Not faster: var `ins` at 491M FT 0.44 / 0.16 vs scratch 0.43 / 0.28; both scratch seeds lose
  ~150M at ADR 0 (zero gravity), then climb fast. The prior's value here = final level + generalization over sizes.
- Size sets must give all five ranges: `--env` overrides only the given keys of the checkpoint's own ranges, so a
  fixed-size checkpoint with `{}` evaluates at the nominal size (sweep.sh now spells out the full ranges; `TAG=_f`).
- ft_fix_s0 (control): ADR 50 at 319M; training `ins` 0.73 at the end. Nominal 0.72 / large 0.71 (above ft_var's 0.66 /
  0.67) and random sizes 0.62 (ft_var 0.64 / 0.63): the prior's size knowledge transfers; the specialist loses on small
  cuboids (0.29 vs 0.54 / 0.45) and ood_s (0.14 vs 0.36 / 0.27).

### Round 2 summary (1B each; L 50 `ins`, 1024 eps)
- Prior FT vs scratch on random sizes (2 seeds): 0.64 / 0.63 vs 0.53 / 0.56; FT ahead on every size set, most on small
  and out-of-range sizes; no faster (both ~0.4 at 491M; scratch loses ~150M at ADR 0 = zero gravity, then catches up).
- Random-size vs nominal-only training (FT): +0.2 on small cuboids, +0.1–0.2 out of range, −0.05 on nominal / large.
  Even the nominal-only FT policy reaches 0.62 on random sizes (round-1 nominal-only scratch: 0.17).
- Frame penalty: frame shift median 38–55 mm (round 1: 51–132 mm), frame lost 4–8%, no loss in `ins`.
- Videos: `ft_var_s0/step_01000M_adr50_vid.mp4`, `ft_fix_s0/step_01000M_adr50_vid.mp4`.
