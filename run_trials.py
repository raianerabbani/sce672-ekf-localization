"""Run measured trials on the robot. Each trial: place the robot on the start mark, it drives 1 m past the
tag while the EKF runs, then you type the tape-measured position. Results go to results/summary.json.

  python3 run_trials.py            # keeps adding trials until you type q
"""
import csv
import json
import math
import os
import time

import numpy as np

from analysis import load_config, make_filter
from ekf import wrap
from robot import Robot, TagCamera

OUT = "results"
COLUMNS = ["step_idx", "elapsed_s", "dt_s", "is_moving", "delta_d_m", "delta_n_m", "delta_theta_rad",
           "odo_x_m", "odo_y_m", "odo_theta_rad", "ekf_x_m", "ekf_y_m", "ekf_theta_rad",
           "sigma_x_m", "sigma_y_m", "sigma_theta_rad", "tag_detected", "measurement_accepted",
           "reading_number", "measured_bearing_rad", "predicted_bearing_rad", "innovation_rad", "K_x", "K_y", "K_theta"]


def speed_profile(p, remaining, v, dt):
    """Cruise, slow down along a cosine over the last part, limit acceleration. Returns None when it is time to stop."""
    if remaining <= 0.006 + p["brake_lead"] * v:      # stop early: the robot coasts a little after 0 RPM
        return None
    target = p["v_cruise"]
    if remaining < p["slow_down"]:
        target = p["v_min"] + (p["v_cruise"] - p["v_min"]) * 0.5 * (1 - math.cos(math.pi * remaining / p["slow_down"]))
    return v + float(np.clip(target - v, -p["accel"] * dt, p["accel"] * dt))


def drive_trial(cfg, bot, cam, ekf):
    p = cfg["path"]
    bot.zero()
    ekf.reset((0.0, 0.0, 0.0))
    prev, used, v, rows = bot.odometry(), cam.count, 0.0, []
    t0 = last = time.time()
    stop_at = None
    while stop_at is None or time.time() < stop_at:
        now = time.time()
        dt, last = min(max(now - last, 0.005), 0.08), now
        x, y, th = bot.odometry()
        c, s = math.cos(prev[2]), math.sin(prev[2])
        dd = c * (x - prev[0]) + s * (y - prev[1])
        dn = -s * (x - prev[0]) + c * (y - prev[1])
        dth = wrap(th - prev[2])
        prev = (x, y, th)
        moving = stop_at is None or abs(dd) + abs(dn) > 1e-6 or abs(dth) > 1e-6
        ekf.predict(dd, dn, dth, dt, moving)

        new = cam.count != used
        used, b = cam.count, cam.bearing
        accepted = new and ekf.update(b)

        if stop_at is None:
            v = speed_profile(p, p["length"] - ekf.x[0], v, dt)
            if v is None or now - t0 > p["timeout"]:
                bot.stop()
                stop_at = now + p["settle"]          # keep filtering while it coasts to rest
            else:
                bot.drive(v)

        sig = np.sqrt(np.diag(ekf.P))
        z = f"{b:.6f}" if new else ""
        h, inn = (f"{a:.6f}" for a in ekf.last[1:]) if accepted else ("", "")
        k = ekf.K if accepted else (0.0, 0.0, 0.0)
        rows.append([len(rows), f"{now - t0:.4f}", f"{dt:.5f}", int(moving), f"{dd:.7f}", f"{dn:.7f}", f"{dth:.7f}",
                     f"{x:.5f}", f"{y:.5f}", f"{th:.5f}", *(f"{a:.5f}" for a in ekf.x), *(f"{a:.5f}" for a in sig),
                     int(new), int(accepted), ekf.readings, z, h, inn, *(f"{a:.6f}" for a in k)])
        time.sleep(max(0.0, 0.02 - (time.time() - now)))
    bot.stop()
    return rows, bot.odometry()


def ask_tape():
    while True:
        a = input("Tape-measured bumper position: x y in cm (or r to discard this trial): ").strip()
        if a == "r":
            return None
        try:
            x, y = (float(v) for v in a.replace(",", " ").split())
        except ValueError:
            continue
        if input(f"  x = {x:.1f} cm, y = {y:+.1f} cm. Correct? [y/n] ").strip().lower() == "y":
            return x / 100, y / 100


def main():
    cfg = load_config()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "summary.json")
    summary = json.load(open(path)) if os.path.exists(path) else {"reference": "tape", "fx": cfg["camera"]["fx"], "trials": []}
    bot = Robot()
    cam = TagCamera(bot, cfg["camera"]["fx"], cfg["camera"]["width"], cfg["tag"]["ids"])
    ekf = make_filter(cfg)
    try:
        while True:
            n = len(summary["trials"]) + 1
            if input(f"\nTrial {n}: put the robot on the start mark, Enter to go (q to quit) ").strip() == "q":
                break
            rows, odo = drive_trial(cfg, bot, cam, ekf)
            sig = np.sqrt(np.diag(ekf.P))
            print(f"  odometry ({100 * odo[0]:.1f}, {100 * odo[1]:+.1f}) cm   EKF ({100 * ekf.x[0]:.1f}, "
                  f"{100 * ekf.x[1]:+.1f}) cm   sigma ({100 * sig[0]:.2f}, {100 * sig[1]:.2f}) cm   readings {ekf.readings}")
            tape = ask_tape()
            if tape is None:
                continue
            log = f"trial_{n:02d}.csv"
            with open(os.path.join(OUT, log), "w", newline="") as f:
                csv.writer(f).writerows([COLUMNS] + rows)
            summary["trials"].append(dict(
                trial=n, start=[0.0, 0.0, 0.0], tape=list(tape),
                odometry=[odo[0], odo[1], math.degrees(odo[2])],
                ekf=[ekf.x[0], ekf.x[1], math.degrees(ekf.x[2])],
                sigma=[sig[0], sig[1], math.degrees(sig[2])], readings=ekf.readings, log=log))
            json.dump(summary, open(path, "w"), indent=1)
            print(f"  saved trial {n}")
    finally:
        cam.stop()
        bot.close()


if __name__ == "__main__":
    main()
