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
from matplotlib.patches import Ellipse

from ekf import BearingEKF

ODO, EKF_C, REF, CAM = "#d95f02", "#1b6ca8", "black", "#7f7f7f"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 200})


def load_config(path="config.yaml"):
    return yaml.safe_load(open(path))


def make_filter(cfg, propagate=True):
    e = cfg["ekf"]
    return BearingEKF(cfg["tag"]["xy"], cfg["camera"]["offset"], e["q"], e["r"], e["p0"],
                      gate=e["gate"], propagate=propagate)


def load_trials(folder):
    data = json.load(open(os.path.join(folder, "summary.json")))
    return data, data["trials"]


def read_log(folder, name):
    return list(csv.DictReader(open(os.path.join(folder, name))))


def replay(cfg, rows, start, propagate=True):
    """Run the filter again on a recorded log. Returns the filter and the gain after every bearing reading."""
    f = make_filter(cfg, propagate)
    f.reset((start[0], start[1], math.radians(start[2])))
    gains = []
    for r in rows:
        dd, dn, dth = float(r["delta_d_m"]), float(r["delta_n_m"]), float(r["delta_theta_rad"])
        moving = r["is_moving"] == "1" or abs(dd) + abs(dn) > 1e-6 or abs(dth) > 1e-6
        f.predict(dd, dn, dth, float(r["dt_s"]), moving)
        if r["measurement_accepted"] == "1" and r["measured_bearing_rad"]:
            f.update(float(r["measured_bearing_rad"]), use_gate=False)
            gains.append(f.K.copy())
    return f, np.array(gains)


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


def plot_paths(cfg, folder, trials, out, ref="tape"):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    for i, t in enumerate(trials):
        rows = read_log(folder, t["log"])
        a.plot([float(r["odo_x_m"]) for r in rows], [100 * float(r["odo_y_m"]) for r in rows],
               color=ODO, lw=0.8, alpha=0.7, label="odometry only" if i == 0 else None)
        a.plot([float(r["ekf_x_m"]) for r in rows], [100 * float(r["ekf_y_m"]) for r in rows],
               color=EKF_C, lw=0.8, alpha=0.7, label="EKF" if i == 0 else None)
    a.axhline(0, color="k", ls="--", lw=0.8, label="planned path")
    a.set_xlabel("x (m)")
    a.set_ylabel("y (cm)")
    a.set_title("(a) Estimated paths, all trials (y stretched)")
    a.legend(loc="upper left", fontsize=7.5)
    for i, t in enumerate(trials):
        b.add_patch(Ellipse((100 * t["ekf"][0], 100 * t["ekf"][1]), 200 * t["sigma"][0], 200 * t["sigma"][1],
                            fc=EKF_C, alpha=0.06, ec=EKF_C, lw=0.4))
        b.plot(100 * t["odometry"][0], 100 * t["odometry"][1], "s", color=ODO, ms=4, label="odometry" if i == 0 else None)
        b.plot(100 * t["ekf"][0], 100 * t["ekf"][1], "o", color=EKF_C, ms=4, label="EKF (±1σ ellipse)" if i == 0 else None)
        b.plot(100 * t[ref][0], 100 * t[ref][1], "*", color=REF, ms=7, label="measured actual" if i == 0 else None)
        b.annotate(str(t["trial"]), (100 * t[ref][0], 100 * t[ref][1]), fontsize=6, xytext=(3, 2), textcoords="offset points")
    b.set_xlabel("x (cm)")
    b.set_ylabel("y (cm)")
    b.set_title("(b) Final positions")
    b.set_aspect("equal", "datalim")
    b.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def optional_investigation(cfg, folder, trial, out_png):
    rows = read_log(folder, trial["log"])
    full, k_full = replay(cfg, rows, trial["start"], propagate=True)
    frozen, k_frozen = replay(cfg, rows, trial["start"], propagate=False)
    n = np.arange(1, len(k_full) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.0))
    for ax, j, name in ((a, 0, "$K_x$"), (b, 1, "$K_y$")):
        ax.plot(n, k_full[:, j], color=EKF_C, label="complete EKF")
        ax.plot(n, k_frozen[:, j], "--", color="#e6550d", label="covariance propagation omitted")
        ax.set_xlabel("bearing reading number")
        ax.set_ylabel(f"{name} (m/rad)")
        ax.legend(fontsize=7.5)
    a.set_title("(a) Gain for x")
    b.set_title("(b) Gain for y")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

    def final(f, k):
        return dict(x=f.x[0], y=f.x[1], sx=math.sqrt(f.P[0, 0]), sy=math.sqrt(f.P[1, 1]),
                    kx_first=k[0, 0], kx_last=k[-1, 0], kx_max=k[:, 0].max(), ky_first=k[0, 1], ky_last=k[-1, 1])
    return dict(trial=trial["trial"], readings=len(k_full), full=final(full, k_full), frozen=final(frozen, k_frozen),
                live_ekf=trial["ekf"][:2])


def run(folder="results", opt_trial=1, ref="tape", cfg_path="config.yaml"):
    cfg = load_config(cfg_path)
    data, trials = load_trials(folder)
    plots = os.path.join(folder, "plots")
    os.makedirs(plots, exist_ok=True)
    err = errors(trials, ref)
    stats = summary_stats(err)
    plot_paths(cfg, folder, trials, os.path.join(plots, "paths.pdf"), ref)
    t_opt = next(t for t in trials if t["trial"] == opt_trial)
    opt = optional_investigation(cfg, folder, t_opt, os.path.join(plots, "gain.pdf"))
    json.dump(dict(stats=stats, optional=opt), open(os.path.join(folder, "analysis.json"), "w"), indent=2, default=float)
    print(f"{'trial':>5} {'odo err':>8} {'EKF err':>8} {'ex':>7} {'ey':>7} {'sx':>6} {'sy':>6}   (cm)")
    for e in err:
        print(f"{e['trial']:5d} {100*e['odo']:8.2f} {100*e['ekf']:8.2f} {100*e['ex']:+7.2f} {100*e['ey']:+7.2f} "
              f"{100*e['sx']:6.2f} {100*e['sy']:6.2f}")
    print(f" mean {100*stats['odo']:8.2f} {100*stats['ekf']:8.2f}")
    return cfg, data, trials, err, stats, opt


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "results", int(sys.argv[2]) if len(sys.argv) > 2 else 1)
