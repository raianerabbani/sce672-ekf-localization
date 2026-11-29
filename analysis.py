"""Results table, plots and the optional investigation for the Phase 4 trials.

Usage: python3 analysis.py [results_folder] [trial_for_optional_investigation]
"""
import csv
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from ekf import BearingEKF

ODO, EKF_C, REF = "#d95f02", "#1b6ca8", "black"
GAIN = 0   # Kalman gain component plotted in the optional investigation (0 = x)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 200})


def load_config(path="config.yaml"):
    return yaml.safe_load(open(path))


def make_filter(cfg, propagate=True):
    e = cfg["ekf"]
    return BearingEKF(cfg["tag"]["xy"], cfg["camera"]["offset"], e["q"], e["r"], e["p0"],
                      gate=e["gate"], align=e["align"], propagate=propagate)


def load_trials(folder):
    data = json.load(open(os.path.join(folder, "summary.json")))
    return data, data["trials"]


def read_log(folder, name):
    return list(csv.DictReader(open(os.path.join(folder, name))))


def replay(cfg, rows, start, propagate=True):
    """Run the filter on a recorded log. Returns the filter, the gain after every correction and the path."""
    f = make_filter(cfg, propagate)
    f.reset((start[0], start[1], math.radians(start[2])))
    gains, path = [], []
    for r in rows:
        dd, dn, dth = float(r["delta_d_m"]), float(r["delta_n_m"]), float(r["delta_theta_rad"])
        moving = r["is_moving"] == "1" or abs(dd) + abs(dn) > 1e-6 or abs(dth) > 1e-6
        f.predict(dd, dn, dth, float(r["dt_s"]), moving)
        if r["tag_detected"] == "1" and r["measured_bearing_rad"] and f.update(float(r["measured_bearing_rad"])):
            gains.append(f.K.copy())
        path.append(f.x[:2].copy())
    return f, np.array(gains), np.array(path)


def errors(trials, ref="tape"):
    out = []
    for t in trials:
        ax, ay = t[ref]
        ex, ey = t["ekf"][0] - ax, t["ekf"][1] - ay
        ox, oy = t["odometry"][0] - ax, t["odometry"][1] - ay
        out.append(dict(trial=t["trial"], odo=math.hypot(ox, oy), ekf=math.hypot(ex, ey),
                        ox=ox, oy=oy, ex=ex, ey=ey, sx=t["sigma"][0], sy=t["sigma"][1]))
    return out


def summary_stats(err):
    n = len(err)
    return dict(
        n=n,
        odo=np.mean([e["odo"] for e in err]), ekf=np.mean([e["ekf"] for e in err]),
        odo_sd=np.std([e["odo"] for e in err], ddof=1), ekf_sd=np.std([e["ekf"] for e in err], ddof=1),
        ox_sd=np.std([e["ox"] for e in err], ddof=1), oy_sd=np.std([e["oy"] for e in err], ddof=1),
        ex_sd=np.std([e["ex"] for e in err], ddof=1), ey_sd=np.std([e["ey"] for e in err], ddof=1),
        ex=np.mean([e["ex"] for e in err]), ey=np.mean([e["ey"] for e in err]),
        sx=np.mean([e["sx"] for e in err]), sy=np.mean([e["sy"] for e in err]),
        in1x=sum(abs(e["ex"]) <= e["sx"] for e in err), in1y=sum(abs(e["ey"]) <= e["sy"] for e in err),
        in2x=sum(abs(e["ex"]) <= 2 * e["sx"] for e in err), in2y=sum(abs(e["ey"]) <= 2 * e["sy"] for e in err),
    )


def plot_paths(cfg, folder, trial, out, ref="tape"):
    rows = read_log(folder, trial["log"])
    _, _, path = replay(cfg, rows, trial["start"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.axhline(0, color="grey", ls=":", lw=1, label="planned path")
    ax.plot([float(r["odo_x_m"]) for r in rows], [100 * float(r["odo_y_m"]) for r in rows], color=ODO, lw=1.6,
            label="odometry only")
    ax.plot(path[:, 0], 100 * path[:, 1], color=EKF_C, lw=1.6, label="EKF")
    ax.plot(trial[ref][0], 100 * trial[ref][1], "kx", ms=9, mew=2, label="measured final position")
    ax.set_xlabel("x, distance along the path (m)")
    ax.set_ylabel("y, sideways (cm)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def optional_investigation(cfg, folder, trial, out_png):
    rows = read_log(folder, trial["log"])
    full, k_full, _ = replay(cfg, rows, trial["start"], propagate=True)
    frozen, k_frozen, _ = replay(cfg, rows, trial["start"], propagate=False)
    n = np.arange(1, len(k_full) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(n, k_full[:, GAIN], color=EKF_C, label="complete EKF")
    ax.plot(n, k_frozen[:, GAIN], "--", color=ODO, label="covariance propagation omitted")
    ax.set_xlabel("bearing reading number")
    ax.set_ylabel(f"$K_{'xy'[GAIN]}$ (m/rad)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

    def final(f, k):
        return dict(x=f.x[0], y=f.x[1], sx=math.sqrt(f.P[0, 0]), sy=math.sqrt(f.P[1, 1]),
                    kx_first=k[0, 0], kx_last=k[-1, 0], kx_max=k[:, 0].max(), ky_first=k[0, 1], ky_last=k[-1, 1])
    return dict(trial=trial["trial"], readings=len(k_full), full=final(full, k_full), frozen=final(frozen, k_frozen))


def run(folder="results", opt_trial=1, ref="tape", cfg_path="config.yaml"):
    cfg = load_config(cfg_path)
    data, trials = load_trials(folder)
    for t in trials:          # EKF estimates are computed from the logged odometry and bearings
        f, k, _ = replay(cfg, read_log(folder, t["log"]), t["start"])
        t.update(ekf=[f.x[0], f.x[1], math.degrees(f.x[2])], readings=len(k), align_readings=len(f.offsets),
                 camera_offset=math.degrees(f.offset),
                 sigma=[math.sqrt(f.P[0, 0]), math.sqrt(f.P[1, 1]), math.degrees(math.sqrt(f.P[2, 2]))])
    plots = os.path.join(folder, "plots")
    os.makedirs(plots, exist_ok=True)
    err = errors(trials, ref)
    stats = summary_stats(err)
    t_opt = next(t for t in trials if t["trial"] == opt_trial)
    plot_paths(cfg, folder, t_opt, os.path.join(plots, "paths.pdf"), ref)
    opt = optional_investigation(cfg, folder, t_opt, os.path.join(plots, "gain.pdf"))
    json.dump(dict(stats=stats, trials=trials, optional=opt), open(os.path.join(folder, "analysis.json"), "w"), indent=2, default=float)
    print(f"{'trial':>5} {'odo err':>8} {'EKF err':>8} {'ex':>7} {'ey':>7} {'sx':>6} {'sy':>6}   (cm)")
    for e in err:
        print(f"{e['trial']:5d} {100*e['odo']:8.2f} {100*e['ekf']:8.2f} {100*e['ex']:+7.2f} {100*e['ey']:+7.2f} "
              f"{100*e['sx']:6.2f} {100*e['sy']:6.2f}")
    print(f" mean {100*stats['odo']:8.2f} {100*stats['ekf']:8.2f}")
    return cfg, data, trials, err, stats, opt


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "results", int(sys.argv[2]) if len(sys.argv) > 2 else 1)
