# GENISOM L1-W v2 locomotion deployment (570-dim history observation, no odometry)

Deployment runtime for the GENISOM (zsibot) **L1-W wheeled-legged quadruped**, driving an RL policy
trained in Isaac Lab (task config `genisom_l1w_v2`). The actor is an MLP on a 10-frame proprioceptive
history (570 = 57 x 10) producing 16 joint commands (12 leg positions + 4 wheel velocities) at 50 Hz —
base velocity is inferred **implicitly** from the history; **there is no state estimator on the deploy
path**. The full I/O contract lives in `OBS_CONTRACT_V2.md` (shipped in the deploy package; read it first).

## Why a self-built low-level loop

The vendor SDK (`genisom_L1_sdk`) exposes only a **high-level** UDP/JSON interface (velocity / pose
commands plus telemetry). **No joint-level low-level API (per-joint position/velocity/kp/kd/torque) is
exposed for the wheeled variant** — but the RL policy needs exactly that, per joint at 50 Hz with an
explicit PD profile. This runtime therefore bypasses the SDK and talks to the motor stack directly
through the on-board shared memory:

- `/dev/shm/spline_shm` — motor command/state block consumed by the vendor's 1 ms spline daemon
  (layout read out of `lowlevel.h` and field-verified on hardware; see `run_loco_v2.py`);
- `/dev/shm/imu_shm` — IMU block (timestamp, acc, gyro, quaternion).

The factory controller `mc_ctrl` writes the same block, so a live session must be the **only writer**:
`--live` automatically runs `robot-launch stop motion_control` first (and restores it on exit). The two
things the vendor stack does not document had to be established experimentally and are baked in here:

1. **Joint mapping** — SDK leg order `legs[0..3] = FR, FL, BR, BL` with per-leg motors
   `[abad, hip, knee, foot(wheel)]` (flattened: wheels at indices 3/7/11/15). Verified **16/16 on the
   physical robot** by the passive hand-swing probe (`--probe`, 2026-10-15); signs/zeros additionally
   validated against factory lie/stand pose snapshots (all 12 leg joints agree within 0.08 rad).
   See `runtime/joint_map_v2.py` (self-testing, torch-free) and the raw<->urdf sign/offset table
   `S16/C16` in `run_loco_v2.py`.
2. **IMU quaternion is `(x, y, z, w)`** — the `lowlevel.h` comment says wxyz and is **wrong** (measured
   live: as xyzw the quaternion gravity matches the accelerometer to 1.3°, as wxyz it is off by 104°).
   The runtime refuses to run if the first-step gravity-vs-accelerometer cross-check fails (gate #12).

The stand-up is a **replay of the factory stand-up trajectory** (recorded with `--record` while the
factory controller drives): tuck the feet under the body, settle onto them, then rise level. A naive
straight-line ramp to the standing pose collapses the rear of this rear-heavy machine (poor rear-leg
leverage from the sprawled pose) — that failure is why the replay exists.

## Repository layout

```
README.md                      this page
runtime/
  run_loco_v2.py               main control loop (r22): state machine, 500 Hz sender, e-stops,
                               stand-up replay, on-robot gates (--check), mapping helpers
                               (--probe/--inspect/--jog/--wheel_test/--snapshot/--record)
  loco_runtime_v2.py           observation/action math (single source of truth): history buffer,
                               gravity from quat, profiles, ONNX/TorchScript backends; self-testing
  joint_map_v2.py              SDK <-> policy order mapping; self-testing
policy/
  model_4999.pt                v2.0-stage1 — the checkpoint deployed on hardware (stage1 profile)
  model_9997.pt                v2.2 stage1c standing repair — current best, also a stage1-profile policy
test/                          no robot needed — runs on the training machine against a fake motor board
  fake_robot.py                fake /dev/shm/spline_shm + imu_shm (real layout; tracking / damping / released model)
  drive_r22.py                 pty driver: ten ways of stopping (x, Ctrl-C, SIGTERM, --max_s …) judged on the trace
  run_r22_tests.sh             bash test/run_r22_tests.sh -> VERDICT PASS/FAIL, log + traces on ssd2
```

`policy/` tracks the raw rsl_rl checkpoints (load them via the torch backend, or use the ONNX exports
from the deploy package built by `scripts/package_deploy_v2.py` — gates G1-G5 incl. ONNX==actor parity —
which also ships `OBS_CONTRACT_V2.md`). Friction randomization is identical across all v2 checkpoints
(static 0.4-1.0 / dynamic 0.3-0.9, never changed); no friction-retuned variant exists — the on-record mu
sweep was evaluation-only. The stand-up recording `logs/factory_traj_standup.npz` is produced per robot
with `--record` and is expected next to the runtime at run time.

## Where it runs

| | |
|---|---|
| Board | the robot's motion-control board ("dog"): firefly RK3588, aarch64, Ubuntu 22.04, PREEMPT_RT kernel |
| Inference | **onnxruntime** (CPU EP; no torch on the board) — use `policy/*.onnx` |
| Rates | 50 Hz policy / **500 Hz** command refresh (the 1 ms spline daemon drops commands refreshed slower than ~10 of its cycles, so a 50 Hz direct write does NOT work) |
| Scheduling | SCHED_FIFO 40 pinned to cores 5,6 — never core 7 (vendor daemons live there) |

## Checkpoint profiles (contract §4.1)

| | legs (12) | wheels (4) | a_prev fed back |
|---|---|---|---|
| **stage1** (first on robot) | `p_des = q_default + scale*a`, kp 20 / kd 0.7 | `v_des=0, kp=0, kd=5.0` — **deploy-side brake, policy wheel outputs discarded** | raw 16-dim |
| stage2 | same | `v_des = 5*a[12+k], kp=0, kd=0.7` | raw 16-dim |

**The policy does not lock the wheels itself.** The stage1 brake must be dispatched every tick by this
loop; before handover a hand-pushed wheel must feel viscously damped — if it spins freely the brake is
not being written and handover is forbidden.

⚠ `WHEEL_SIGN` in `run_loco_v2.py` is a `+1` placeholder until gate #10 (`--wheel_test` + simulation
cross-check) is completed. stage1 is sign-independent (v=0); **stage2 is forbidden until the measured
signs are filled in.** The hand-spin probe suggests `(-1, +1, -1, +1)` in SDK order FR, FL, BR, BL —
treat as a hypothesis, not a fact.

## Operating procedure

```bash
# 0) software gates C1-C10, both profiles, all must PASS (no shared memory touched):
python3 runtime/run_loco_v2.py --check --policy policy/policy_stage1_model_4999.onnx --profile stage1
# 1) module self-tests:
python3 runtime/joint_map_v2.py
python3 runtime/loco_runtime_v2.py --policy policy/policy_stage1_model_4999.onnx --profile stage1
# 2) dry-run (reads real sensors, writes nothing; also measures the sender rate):
python3 runtime/run_loco_v2.py --policy policy/policy_stage1_model_4999.onnx --profile stage1
# 3) live (hoisted first; e-stop within reach; factory controller auto-stopped/restored):
sudo python3 runtime/run_loco_v2.py --live --policy policy/policy_stage1_model_4999.onnx --profile stage1
```

## Keys — read this before every live session（键位 — 每次上机前先看）

The program starts in **DAMPING** (motors limp with kd 9, the robot lies). States: DAMPING → STAND (stand-up
replay) → HOLD (standing still) → POLICY (walking). Every key is a single press in the terminal that runs the
program (no Enter). **Since r22 nothing — no key, no Ctrl-C — stops the program from a standing robot: every way
out passes through DAMPING first.**

| key | works in | what it does | 作用 |
|---|---|---|---|
| `1` | DAMPING | stand up: replay of the recorded factory stand-up (blend-in 1.2 s + 8.2 s + blend-out 0.5 s ≈ 10 s), ends in HOLD; "standing complete" is printed | **起身**（回放原厂起身轨迹，约 10 s），完成后进入 HOLD，终端打印 standing complete |
| `2` | HOLD | enter POLICY (refused if any leg is > 0.2 rad from the stance — stay in HOLD) | **进入策略**（有腿离站姿 > 0.2 rad 则拒绝，留在 HOLD） |
| `w` / `s` | POLICY | hold: forward / backward 1.0 m/s | **按住**前进 / 后退 |
| `a` / `d` | POLICY | hold: strafe left / right 0.4 m/s | **按住**左 / 右平移 |
| `q` / `e` | POLICY | hold: turn left / right 0.75 rad/s | **按住**左转 / 右转 |
| (release) | POLICY | no key for 0.6 s → command zero → stands in place (the slew brakes at 2 m/s², no step) | 松开 0.6 s 自动归零 → 原地站立 |
| `c` | any | command zero now | 指令立即归零 |
| `SPACE` | any | **e-stop → DAMPING**: kp 0, legs kd 9, wheels braked; the robot lies down; `1` stands it up again | **急停进阻尼**：机器狗趴下；再按 `1` 可重新起身 |
| `x` | **DAMPING only** | exit: keeps the damping refreshed until every leg is still (\|qd\| < 0.2 rad/s for 0.5 s, max 6 s), then stops and runs `robot-launch start motion_control` | **只在阻尼态生效**：等腿静止后退出并恢复原厂控制 |
| `x` | STAND / HOLD / POLICY | **= SPACE**: damping first, the program keeps running and prints "press x again once it lies still"; the second `x`, once it lies, exits | 站立 / 行走中按 = 急停进阻尼，**不退出**；趴稳后再按一次 `x` 才退出 |
| `r` | any | save the last 200 frames (ring buffer) to `logs/` | 保存最近 200 帧 |
| Ctrl-C | any | exactly like `x` (3 × Ctrl-C in one run force the exit path — still the damped lie-down wait); at the "Type YES" prompt it cancels | 等同 `x`（连按 3 次 = 强制退出，仍先阻尼趴下） |

**Standard session（标准流程）:** hoist / clear the area → `sudo python3 … --live` → type `YES` → `1` → wait for
"standing complete" → push a wheel (viscous = brake OK) → `2` → drive with `w a s d q e` → `SPACE` → wait until
it lies still → `x`.（起身 → 确认轮子有阻尼感 → 进策略 → 行走 → 空格趴下 → 趴稳 → `x` 退出）

**How a run can end（各种退出方式机器狗会怎样）:**

| how the run ends | what the robot does |
|---|---|
| `x` / Ctrl-C in DAMPING | the 500 Hz refresh keeps the damping until every leg is still (max 6 s) → sender stops → factory `motion_control` restarted (it may stand the robot up — keep clear) |
| `x` / Ctrl-C while standing / walking | **does not exit** (r22): = SPACE, damping first; then `x` again |
| `SIGTERM` / `SIGHUP` (`kill`, terminal closed, SSH dropped — nobody at the keys) | exit path at once: damping → wait for the lie-down → restore |
| `--max_s` elapsed | same exit path |
| Ctrl-Z, Ctrl-\\ | disarmed (ignored / mapped to the exit path): a suspended or dumped process stops the refresh |
| `kill -9`, power loss, board crash | **no damping possible** — the spline daemon drops the command ~10 ms after the last refresh and the robot falls free. Never `kill -9` a standing robot. |

Damping (r21): DAMPING / e-stops / sender watchdog use kp 0, kd **9.0** on the legs (r20 5.0; r19 and the
vendor's L1 example 3.0 — the L1-W is 1.35x heavier plus the nav kit and still dropped too fast at 5; under
damping the descent speed is gravity torque / kd, so 9 is ~1.8x slower than 5, lie-down ~2~3 s). `--damp_kd`
overrides (3~12; above 10 a note: an e-stop catching a joint at 3 rad/s asks for kd×3 N·m against the
motor's 28 N·m continuous rating). Under stage1 the wheels keep the brake value 5.0 whatever the leg kd;
under stage2 they keep kd 3.0 (a rolling stage2 e-stop needs a wheel ramp — pending, stage2 is gated
anyway). On every exit the 500 Hz refresh keeps the damping until every leg joint is still (|qd| < 0.2
rad/s for 0.5 s, at most 6 s) and only then stops and restores `mc_ctrl` (r20) — in r19 the refresh stopped at
once, and the spline daemon drops the motor command ~10 ms later, so an exit from standing was un-damped.
r22 closes the operator side of the same hole: `x` / Ctrl-C from STAND / HOLD / POLICY no longer exit at all,
they damp first (gate C10). The voluntary lie-down (SPACE) is still damping-only; a controlled descent (the
stand-up in reverse, with kp) is planned together with the stand-up rework.

⚠ **r20–r22 have only run against the fake robot (`test/`), not on hardware.** The package pushed to the dog on
2026-11-13 is r19 (`~/genisom-l1w-deploy → genisom-l1w-deploy_20261113_130812_cf3604f`), where `x` / Ctrl-C from
standing dropped the robot un-damped. Push the current runtime (`tools/push_dog.sh` on the training machine) and
check that `python3 runtime/run_loco_v2.py --check …` on the dog prints `C10` before the next live session; first
live run on the hoist.

Safety chain (all automatic): tip-over (projected gravity z > -0.5, ≈60°); sender watchdog (targets
>100 ms stale -> damping, refresh continues); IMU stream-stall detection (500 ms); torque e-stop with
**motor-protection semantics** (instant stop above `--tau_impact` 40 N·m; one joint above
`--tau_overload` 32 N·m for 600 ms continuous — normal walking/standing peaks of 28~30 pass); command
slew `--cmd_slew` 2 m/s² (a 1 m/s brake takes 0.5 s — step commands at speed pitch the nose down).

Standing behavior note: leg actions |a| ≈ 1.2-1.5 while standing are **normal** (gravity compensation
under kp=20, quantitatively matched to the measured knee loads). Judge the stand by joint **positions**
staying near `q_default`, never by |a|.

## When something looks wrong

Record 600 frames (`dump.npy`: 570-dim network input + 16-dim raw action, written automatically on the
first policy entry, or `r` on demand), copy it to the training machine and run
`scripts/verify_dump_v2.py` — one run separates "wiring wrong" from "network wrong" (obs-assembly
asserts + bit-level replay parity, expected ~1e-6). Record a dump on the FIRST live session, not after
something has already fallen over. Every automatic e-stop also writes `estop_*.json` with the trigger
frame (why/state/tau16/qd16/gravity/cmd).

Calibration tolerances (beyond these is outside the training distribution): gyro residual bias
< 0.03 rad/s; IMU attitude error < ~1.1°; joint zero offset < 0.29°; joint velocity scale error < 5%.

## Policy lineage (training side)

| version | checkpoint | status |
|---|---|---|
| v2.0-stage1 (StepFirst, wheels braked) | `model_4999.pt` | **deployed on hardware** (stand-up, 1 m/s walking) |
| v2.0-stage2 (Rolling, wheels by policy) | `model_9998.pt` | simulation-recommended; blocked on WHEEL_SIGN (gate #10) |
| v2.1 (attitude + livelier gait finetune) | `model_7498.pt` | motion-domain best; standing pose regressed |
| v2.2 (standing repair on v2.1) | `model_9997.pt` | standing best-ever (settled 0.282); next on-robot candidate |

Training configs, evaluations and every on-robot verdict are recorded in the project training ledger
(`钢镚L1W-v2训练台账`) and `docs/TRAINING_REDESIGN_V2.md` on the training machine.

Known limits (by design, documented for downstream users): pure-rolling top speed ≈1.97 m/s (wheel
actuator saturates at 28 rad/s); a hard brake dips the nose — that is trained behavior (the attitude
cost was deliberately off in v2.0), mitigated on hardware by the command slew; sim does not reproduce
the real near-flip (payload/CoM/friction all excluded experimentally — the residual gap is actuator
saturation transients, wheel-contact modeling and ZOH latency).
