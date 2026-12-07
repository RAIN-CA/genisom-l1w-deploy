#!/usr/bin/env bash
# genisom-l1w-deploy: fake-robot tests of the r22 exit rule (no robot needed). Runs run_loco_v2.py --live against
# test/fake_robot.py (fake /dev/shm/spline_shm + imu_shm with the real layout) through a pty and judges every way of
# stopping: x / Ctrl-C from POLICY, HOLD and mid-STAND damp first and do not exit; x from DAMPING exits after the
# lie-down; 3x Ctrl-C, SIGTERM and --max_s take the damped exit path; Ctrl-C at the YES prompt cancels.
#
#   bash /home/dion/workplace/genisom-l1w-deploy/test/run_r22_tests.sh
#   SCENARIOS="x_policy ctrlc_policy" bash /home/dion/workplace/genisom-l1w-deploy/test/run_r22_tests.sh
#
# Variables: REPO (/home/dion/workplace/genisom-l1w-deploy), PY (python with numpy + onnxruntime: the zsl1w_loco venv; runs the runtime, the driver and the fake robot),
# POLICY (an exported stage1 ONNX: the last pushed package on ssd2), TRAJ (the 3090 copy of the factory stand-up
# recording), DATA (/home/dion/ssd2/genisom-l1w-deploy: logs/ and test_out/), SCENARIOS (default: all ten).
# Output: $DATA/logs/fake_robot_<date_time>.log (this transcript) and $DATA/test_out/<date_time>/<scenario>.{out,trace.json}.
# Never run this on the dog: it overwrites /dev/shm/spline_shm and imu_shm (refused when mc_ctrl / spline_daemon run).
set -uo pipefail

REPO=${REPO:-/home/dion/workplace/genisom-l1w-deploy}
PY=${PY:-/isaac-sim/workplace/zsl1w_loco/IsaacLab/.venv/bin/python}
POLICY=${POLICY:-/home/dion/ssd2/genisom-l1w-deploy/pkg/genisom-l1w-deploy_20261113_130812_cf3604f/policy/policy_stage1_model_4999.onnx}
TRAJ=${TRAJ:-/isaac-sim/workplace/zsl1w_loco/_legacy/outputs/factory_traj_standup.npz}
DATA=${DATA:-/home/dion/ssd2/genisom-l1w-deploy}
SCENARIOS=${SCENARIOS:-x_policy x_hold x_stand_midway xx_fast_policy ctrlc_policy ctrlc_x3_policy sigterm_policy space_then_x ctrlc_at_yes max_s}
TEST=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TS=$(date +%Y%m%d_%H%M%S)
mkdir -p "$DATA/logs" "$DATA/test_out/$TS" || { echo "cannot create $DATA/logs, $DATA/test_out/$TS"; exit 1; }
LOG=$DATA/logs/fake_robot_$TS.log
OUT=$DATA/test_out/$TS
exec > >(tee -a "$LOG") 2>&1
export PYTHONDONTWRITEBYTECODE=1
echo "[r22test] $(date '+%F %T')  repo: $REPO  py: $PY  out: $OUT  log: $LOG"

if pgrep -x mc_ctrl >/dev/null 2>&1 || pgrep -x spline_daemon >/dev/null 2>&1; then
  echo "[r22test] FAIL: mc_ctrl / spline_daemon is running — this looks like the robot. The fake robot overwrites /dev/shm/spline_shm; refusing."; exit 1
fi
for f in "$REPO/runtime/run_loco_v2.py" "$TEST/fake_robot.py" "$TEST/drive_r22.py" "$POLICY" "$TRAJ"; do
  [ -f "$f" ] || { echo "[r22test] FAIL: missing $f"; exit 1; }
done
[ -x "$PY" ] || { echo "[r22test] FAIL: PY=$PY is not executable"; exit 1; }
"$PY" -c "import numpy, onnxruntime; print('[r22test] runtime python: numpy', numpy.__version__, 'onnxruntime', onnxruntime.__version__)" \
  || { echo "[r22test] FAIL: $PY lacks numpy / onnxruntime"; exit 1; }
echo "[r22test] runtime md5 $(md5sum "$REPO/runtime/run_loco_v2.py" | cut -d' ' -f1)"
echo "[r22test] gates C1-C10 with the test policy:"
"$PY" "$REPO/runtime/run_loco_v2.py" --check --policy "$POLICY" --profile stage1 --standup_traj "$TRAJ" 2>&1 | grep -E '^\[(FAIL|skip|check)\]|C10'

bad=0
for sc in $SCENARIOS; do
  echo; echo "===== $sc"
  "$PY" "$TEST/drive_r22.py" --runtime "$REPO/runtime" --python "$PY" --policy "$POLICY" --traj "$TRAJ" --scenario "$sc" --out "$OUT" 2>&1 | grep -v '^\[fake\]'
  r=${PIPESTATUS[0]}
  [ "$r" = 0 ] || bad=$((bad + 1))
done
echo
echo "[r22test] scenarios: $SCENARIOS"
echo "[r22test] VERDICT $([ "$bad" = 0 ] && echo PASS || echo "FAIL ($bad scenario(s))")  transcripts + traces: $OUT  log: $LOG"
[ "$bad" = 0 ]
