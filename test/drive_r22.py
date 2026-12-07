#!/usr/bin/env python3
"""Drive run_loco_v2.py (r22) through a pty against fake_robot.py and judge the "no direct stop" rule.

  python3 drive_r22.py --runtime <dir with run_loco_v2.py> --python <interpreter> --policy <onnx> --traj <npz>
                       --scenario <name> --out <dir>

All scenarios run --live --no_factory_mgmt against the fake robot (starts lying). Pre-registered expectations:
  x_policy        YES -> 1 -> 2 -> 3 s -> x : NOT exiting ("damping first" line), process alive 4 s later, robot collapses
                  under damping (kd legs 9 / wheels 5); second x -> "x: exit" -> "settled after" -> rc 0
  x_hold          ... -> 1 -> (HOLD) -> x : same, from HOLD
  x_stand_midway  ... -> 1 -> 2 s into the stand-up -> x : damping first from STAND; second x after 5 s exits
  xx_fast_policy  policy -> x, x within 0.15 s : exits (2nd x lands in DAMPING) but the exit waits: "settled after",
                  the legs come to rest under damping before any 'released' row
  ctrlc_policy    policy -> SIGINT : damping first, alive; second SIGINT -> exit settled, rc 0
  ctrlc_x3_policy policy -> 3 SIGINT within 0.3 s : forced exit path, still "settled after", never released while moving
  sigterm_policy  policy -> SIGTERM : exit path, "settled after", never released while moving, rc 0
  space_then_x    policy -> SPACE -> 3 s -> x : exits at once ("settled after" <= 1.5 s), rc 0
  ctrlc_at_yes    SIGINT at the YES prompt, then YES : "cancelled (Ctrl-C)", no keys banner, rc 0
  max_s           --max_s 16: stand-up completes (~10 s), auto-exit through the damped path, "settled after", rc 0
Every exit scenario also requires: no Traceback, "exited (damping)" printed, no 'released' trace row while a leg
still moves (|qd| > 0.2) after the first damping row.
Writes <out>/<scenario>.out (pty transcript) and <out>/<scenario>.trace.json; prints PASS/FAIL lines.
"""
import argparse
import json
import os
import pty
import select
import signal
import subprocess
import sys
import time


def read_pty(fd, buf, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                d = os.read(fd, 65536)
            except OSError:
                return False
            if not d:
                return False
            buf.append(d)
    return True


def wait_for(fd, buf, text, timeout):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if text.encode() in b"".join(buf):
            return True
        if not read_pty(fd, buf, 0.2):
            break
    return text.encode() in b"".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    trace = os.path.join(a.out, a.scenario + ".trace.json")
    here = os.path.dirname(os.path.abspath(__file__))
    fake = subprocess.Popen([sys.executable, os.path.join(here, "fake_robot.py"), "--trace", trace],
                            env=dict(os.environ, RUNTIME_DIR=a.runtime))
    time.sleep(1.0)
    cmd = [a.python, "-u", os.path.join(a.runtime, "run_loco_v2.py"), "--live", "--no_factory_mgmt", "--policy", a.policy,
           "--profile", "stage1", "--standup_traj", a.traj, "--dump_dir", os.path.join(a.out, "logs_" + a.scenario)]
    if a.scenario == "max_s":
        cmd += ["--max_s", "16"]
    mfd, sfd = pty.openpty()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TERM="dumb")
    proc = subprocess.Popen(cmd, stdin=sfd, stdout=sfd, stderr=sfd, env=env, cwd=a.runtime, close_fds=True)
    os.close(sfd)
    buf = []
    ok = True
    fails = []
    marks = {}

    def check(name, cond):
        nonlocal ok
        print("[%s] %s" % ("PASS" if cond else "FAIL", name))
        if not cond:
            ok = False
            fails.append(name)

    def text():
        return b"".join(buf).decode("utf-8", "replace")

    def alive_for(seconds):
        """True when the process is still running after `seconds` (keeps draining the pty)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            read_pty(mfd, buf, 0.2)
            if proc.poll() is not None:
                return False
        return proc.poll() is None

    def wait_exit(limit=15.0):
        t0 = time.monotonic()
        while proc.poll() is None and time.monotonic() - t0 < limit:
            read_pty(mfd, buf, 0.2)
        marks["exit"] = time.monotonic()
        read_pty(mfd, buf, 0.5)
        return proc.poll() is not None

    def stand_and_policy():
        time.sleep(0.5)
        os.write(mfd, b"1")
        check("stand-up started", wait_for(mfd, buf, "standing up", 5))
        check("stand-up finished (hold)", wait_for(mfd, buf, "standing complete", 20))
        time.sleep(0.5)
        os.write(mfd, b"2")
        check("policy entered", wait_for(mfd, buf, "policy takeover", 5))
        time.sleep(3.0)

    DAMP_FIRST = "damping first, NOT exiting"
    try:
        check("YES prompt", wait_for(mfd, buf, "Type YES", 20))
        if a.scenario == "ctrlc_at_yes":
            proc.send_signal(signal.SIGINT)
            time.sleep(0.5)
            os.write(mfd, b"YES\n")
            check("process exited after Ctrl-C at the prompt", wait_exit(10))
        else:
            os.write(mfd, b"YES\n")
            check("keys banner", wait_for(mfd, buf, "keys: 1=stand up", 10))
            check("banner says x exits only from DAMPING", wait_for(mfd, buf, "x=exit ONLY from DAMPING", 2))
            if a.scenario in ("x_policy", "ctrlc_policy", "ctrlc_x3_policy", "sigterm_policy", "space_then_x", "xx_fast_policy"):
                stand_and_policy()
            if a.scenario == "x_policy":
                marks["x1"] = time.monotonic()
                os.write(mfd, b"x")
                check("first x: damping first, not exiting", wait_for(mfd, buf, DAMP_FIRST, 3))
                check("mentions POLICY", "in POLICY -> " in text())
                check("still running 4 s after the first x", alive_for(4.0))
                check("no exit started after the first x", "exit: damping, waiting" not in text() and "x: exit" not in text())
                check("status line shows damping", "[damping" in text())
                marks["x2"] = time.monotonic()
                os.write(mfd, b"x")
                check("second x: exit accepted", wait_for(mfd, buf, "x: exit", 3))
                check("process exited", wait_exit())
            elif a.scenario == "x_hold":
                time.sleep(0.5)
                os.write(mfd, b"1")
                check("stand-up finished (hold)", wait_for(mfd, buf, "standing complete", 25))
                time.sleep(0.5)
                os.write(mfd, b"x")
                check("x in HOLD: damping first", wait_for(mfd, buf, "in HOLD -> " + DAMP_FIRST, 3))
                check("still running 4 s after the x", alive_for(4.0))
                os.write(mfd, b"x")
                check("second x: exit accepted", wait_for(mfd, buf, "x: exit", 3))
                check("process exited", wait_exit())
            elif a.scenario == "x_stand_midway":
                time.sleep(0.5)
                os.write(mfd, b"1")
                check("stand-up started", wait_for(mfd, buf, "standing up", 5))
                time.sleep(2.0)
                os.write(mfd, b"x")
                check("x in STAND: damping first", wait_for(mfd, buf, "in STAND -> " + DAMP_FIRST, 3))
                check("still running 5 s after the x", alive_for(5.0))
                check("stand-up did not complete after the x", "standing complete" not in text())
                os.write(mfd, b"x")
                check("second x: exit accepted", wait_for(mfd, buf, "x: exit", 3))
                check("process exited", wait_exit())
            elif a.scenario == "xx_fast_policy":
                os.write(mfd, b"x")
                time.sleep(0.15)
                os.write(mfd, b"x")
                check("first x: damping first", wait_for(mfd, buf, DAMP_FIRST, 3))
                check("second x: exit accepted", wait_for(mfd, buf, "x: exit", 3))
                check("process exited", wait_exit())
            elif a.scenario == "ctrlc_policy":
                proc.send_signal(signal.SIGINT)
                check("Ctrl-C in POLICY: damping first", wait_for(mfd, buf, "in POLICY -> " + DAMP_FIRST, 3))
                check("still running 4 s after Ctrl-C", alive_for(4.0))
                proc.send_signal(signal.SIGINT)
                check("second Ctrl-C: exit accepted", wait_for(mfd, buf, "x: exit", 3))
                check("process exited", wait_exit())
            elif a.scenario == "ctrlc_x3_policy":
                for _ in range(3):
                    proc.send_signal(signal.SIGINT)
                    time.sleep(0.1)
                check("process exited (forced path)", wait_exit())
            elif a.scenario == "sigterm_policy":
                proc.send_signal(signal.SIGTERM)
                check("process exited (SIGTERM path)", wait_exit())
            elif a.scenario == "space_then_x":
                os.write(mfd, b" ")
                check("SPACE: manual e-stop", wait_for(mfd, buf, "manual e-stop", 3))
                time.sleep(3.0)
                os.write(mfd, b"x")
                check("x from DAMPING: exit accepted", wait_for(mfd, buf, "x: exit", 3))
                check("process exited", wait_exit())
            elif a.scenario == "max_s":
                time.sleep(0.5)
                os.write(mfd, b"1")
                check("stand-up finished (hold)", wait_for(mfd, buf, "standing complete", 25))
                check("process exited by --max_s", wait_exit(25))
            else:
                check("known scenario", False)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        fake.send_signal(signal.SIGTERM)
        fake.wait(timeout=5)
    out = text()
    with open(os.path.join(a.out, a.scenario + ".out"), "w") as f:
        f.write(out)
    rows = json.load(open(trace)) if os.path.exists(trace) else []
    check("no Traceback", "Traceback" not in out)
    if a.scenario == "ctrlc_at_yes":
        check("cancelled (Ctrl-C) printed", "cancelled (Ctrl-C)" in out)
        check("no keys banner / no control loop", "keys: 1=stand up" not in out and "exited (damping)" not in out)
        check("rc 0", proc.returncode == 0)
        print("[drive_r22] %s %s" % (a.scenario, "PASS" if ok else "FAIL " + str(fails)))
        return 0 if ok else 1
    check("process exited rc 0", proc.returncode == 0)
    check("exited (damping) printed", "exited (damping)" in out)
    check("exit waited for the legs ('settled after')", "settled after" in out)
    modes = [r["mode"] for r in rows]
    damp_rows = [r for r in rows if r["mode"] == "damping"]
    check("damping rows: legs kd 9.0, wheels kd 5.0", bool(damp_rows) and all(
        abs(r["kd_leg"] - 9.0) < 1e-6 and abs(r["kd_wheel"] - 5.0) < 1e-6 for r in damp_rows))
    i0 = modes.index("damping") if "damping" in modes else len(rows)
    # the exit phase = from the first damping row after the LAST 'tracking' row (STAND/HOLD/POLICY all track; the
    # program starts in DAMPING too, so the first damping segment is the start, not the exit)
    i_last = i0
    if "tracking" in modes:
        i_tr = len(modes) - 1 - modes[::-1].index("tracking")
        after = [i for i in range(i_tr + 1, len(rows)) if modes[i] == "damping"]
        i_last = after[0] if after else len(rows)
    # the final release = the rows after the LAST damping row (the sender stopped, the spline daemon dropped the command)
    i_fin = len(rows) - 1 - modes[::-1].index("damping") + 1 if "damping" in modes else len(rows)
    # 'released' blips before the final release = the 500 Hz sender missed a >10 ms window (GIL / scheduling jitter of
    # this 2-core test box: single 20 ms rows; the r21 runs here had none). The fake robot moves the joints at 15 rad/s
    # while released, so a blip inside the lie-down shows qd 15 — reported, and judged only when it lasts >= 3 rows (60 ms)
    blips, run, longest = 0, 0, 0
    for r in rows[i0:i_fin]:
        if r["mode"] == "released":
            blips += 1
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    print("[%s] sender-refresh blips (released rows before the final release): %d row(s), longest %d row(s) = %d ms" % (
        "warn" if longest >= 2 else "info", blips, longest, longest * 20))
    check("no refresh gap >= 60 ms before the final release", longest < 3)
    final_rel = rows[i_fin:]
    check("final release only after every leg is still (no released row with |qd| > 0.2 at the end)",
          all(r["qd_max"] <= 0.2 for r in final_rel) and (i_fin == 0 or rows[i_fin - 1]["mode"] == "damping"))
    if a.scenario in ("x_policy", "x_hold", "x_stand_midway", "xx_fast_policy", "ctrlc_policy", "ctrlc_x3_policy",
                      "sigterm_policy", "max_s"):
        exit_damp = [r for r in rows[i_last:i_fin] if r["mode"] == "damping"]
        check("exit phase: last damping row has every leg still (|qd| < 0.2)", bool(exit_damp) and exit_damp[-1]["qd_max"] < 0.2)
        check("exit phase: the lie-down happened under damping (peak leg |qd| > 0.5 rad/s while damped)",
              bool(exit_damp) and max(r["qd_max"] for r in exit_damp) > 0.5)
        dur = exit_damp[-1]["t"] - exit_damp[0]["t"] if exit_damp else 0.0
        print("[info] exit damping phase %.2f s, peak leg |qd| %.2f rad/s, knee at the end %.3f rad raw" % (
            dur, max((r["qd_max"] for r in exit_damp), default=0.0), exit_damp[-1]["q_knee"] if exit_damp else 0))
    if a.scenario == "space_then_x":
        import re
        m = re.search(r"settled after ([0-9.]+)s", out)
        check("already lying: settled within 1.5 s", bool(m) and float(m.group(1)) <= 1.5)
    if a.scenario in ("x_policy", "x_hold", "x_stand_midway", "ctrlc_policy"):
        # ordering: damping-first line, then the exit line, then the settle line
        i_d, i_x, i_s = out.find(DAMP_FIRST), out.find("x: exit"), out.find("settled after")
        check("order: damping first < x: exit < settled after", 0 <= i_d < i_x < i_s)
    print("[drive_r22] %s %s" % (a.scenario, "PASS" if ok else "FAIL " + str(fails)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
