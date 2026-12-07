#!/usr/bin/env python3
"""Fake L1-W motor board for run_loco_v2.py tests: /dev/shm/spline_shm + /dev/shm/imu_shm with the real layout.

Reads the 344 B command block every 1 ms, clears the gain fields after reading (so a stopped 500 Hz refresh is
seen within ~10 ms, like the spline daemon dropping the command), simulates the joints, writes the state block
and a 100 Hz level IMU. Joint model (raw space):
  kp > 0           : first-order tracking of p (50 ms), qd = (p - q) / tau
  kp == 0, kd > 0  : "damping": the leg collapses toward the lying pose at qd = tau_g / kd (gravity / viscous)
  no refresh >10 ms: "released": free fall toward the lying pose at 15 rad/s
Trace (20 ms rows) -> --trace JSON: t, mode, kd_leg, kd_wheel, kp_leg, max |qd| legs, q of joint 2 (FR knee).
Stops on SIGTERM / SIGINT.
"""
import argparse
import json
import os
import signal
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime"))
sys.path.insert(0, os.environ.get("RUNTIME_DIR", ""))
from joint_map_v2 import WHEEL_SDK_INDICES, policy_to_sdk  # noqa: E402
from run_loco_v2 import CMD_CF_OFF, SHM_SIZE, STATE_OFF, urdf_to_raw16  # noqa: E402

LIE_LEGS = [0.49, 1.02, -2.72, -0.49, 1.02, -2.72, 0.49, 1.02, -2.72, -0.49, 1.02, -2.72]  # ledger §5.10 factory prone pose
TAU_G = np.array([8.0, 5.0, 6.0, 0.0] * 4, np.float32)                                     # gravity torque per SDK joint, lying direction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--start", default="lie", choices=("lie", "stand"))
    a = ap.parse_args()
    lie_raw = urdf_to_raw16(np.asarray(policy_to_sdk(LIE_LEGS, [0.0] * 4), np.float32))
    stand_raw = urdf_to_raw16(np.asarray(policy_to_sdk([0.0, 0.8, -1.5] * 4, [0.0] * 4), np.float32))
    q = (lie_raw if a.start == "lie" else stand_raw).copy()
    qd = np.zeros(16, np.float32)
    for path, size in (("/dev/shm/spline_shm", SHM_SIZE), ("/dev/shm/imu_shm", 1024)):
        with open(path, "wb") as f:
            f.write(b"\0" * size)
    sp = np.memmap("/dev/shm/spline_shm", dtype=np.uint8, mode="r+", shape=(SHM_SIZE,))
    imu = np.memmap("/dev/shm/imu_shm", dtype=np.uint8, mode="r+", shape=(1024,))
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    rows = []
    t0 = time.monotonic()
    last_cmd_t = None
    mode = "released"
    ts = 0
    nxt = t0
    last_row = t0
    kp16 = np.zeros(16, np.float32)
    kd16 = np.zeros(16, np.float32)
    p16 = q.copy()
    v16 = np.zeros(16, np.float32)
    while not stop:
        now = time.monotonic()
        # --- read the command block and clear the gains (a stopped refresh shows up within ~10 ms)
        buf = bytes(sp[0:344])
        cf = struct.unpack_from("<II", buf, CMD_CF_OFF)
        fresh = False
        for leg in range(4):
            for j in range(4):
                k = leg * 4 + j
                p, v, kp, kd, _tff = struct.unpack_from("<fffff", buf, leg * 84 + j * 20)
                if kp != 0.0 or kd != 0.0:
                    fresh = True
                    p16[k], v16[k], kp16[k], kd16[k] = p, v, kp, kd
        if fresh and cf[0] == 1:
            last_cmd_t = now
            for leg in range(4):
                for j in range(4):
                    struct.pack_into("<ff", sp, leg * 84 + j * 20 + 8, 0.0, 0.0)   # clear kp, kd fields only
        if last_cmd_t is None or now - last_cmd_t > 0.010:
            mode = "released"
        elif float(kp16[:].max()) > 0.0:
            mode = "tracking"
        else:
            mode = "damping"
        # --- joints
        dt = 0.001
        for k in range(16):
            if mode == "released":
                tgt_q = lie_raw[k] if k not in WHEEL_SDK_INDICES else q[k]
                step = np.sign(tgt_q - q[k]) * 15.0 * dt
                qd[k] = 0.0 if abs(tgt_q - q[k]) < abs(step) else np.sign(tgt_q - q[k]) * 15.0
                q[k] = tgt_q if abs(tgt_q - q[k]) < abs(step) else q[k] + step
            elif kp16[k] > 0.0:
                qd[k] = (p16[k] - q[k]) / 0.05
                q[k] += qd[k] * dt
            elif kd16[k] > 0.0:
                if k in WHEEL_SDK_INDICES:
                    qd[k] = 0.0
                    continue
                tgt_q = lie_raw[k]
                speed = TAU_G[k] / kd16[k]
                step = np.sign(tgt_q - q[k]) * speed * dt
                if abs(tgt_q - q[k]) < abs(step):
                    q[k], qd[k] = tgt_q, 0.0
                else:
                    q[k] += step
                    qd[k] = np.sign(tgt_q - q[k]) * speed
            else:
                qd[k] = 0.0
        tau = np.clip(kp16 * (p16 - q) + kd16 * (v16 - qd), -28.0, 28.0)
        for leg in range(4):
            for j in range(4):
                k = leg * 4 + j
                struct.pack_into("<ifff", sp, STATE_OFF + leg * 64 + j * 16, 1, float(q[k]), float(qd[k]), float(tau[k]))
        # --- IMU 100 Hz: level, xyzw quaternion
        if int((now - t0) * 100) != ts:
            ts = int((now - t0) * 100)
            blk = struct.pack("<Qffffffffff", ts, 0.0, 0.0, 9.81, 1e-4 * np.sin(ts), 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
            imu[0:len(blk)] = np.frombuffer(blk, np.uint8)      # one memcpy (r22 fixture: a field-by-field write tore a quaternion read once)
        if now - last_row >= 0.02:
            last_row = now
            legs = [k for k in range(16) if k not in WHEEL_SDK_INDICES]
            rows.append({"t": round(now - t0, 3), "mode": mode, "kd_leg": float(kd16[0]), "kd_wheel": float(kd16[3]),
                         "kp_leg": float(kp16[0]), "qd_max": float(max(abs(qd[k]) for k in legs)), "q_knee": float(q[2])})
        nxt += dt
        d = nxt - time.monotonic()
        if d > 0:
            time.sleep(d)
        else:
            nxt = time.monotonic()
    with open(a.trace, "w") as f:
        json.dump(rows, f)
    print("[fake] %d rows -> %s" % (len(rows), a.trace))


if __name__ == "__main__":
    main()
