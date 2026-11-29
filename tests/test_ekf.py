import math
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.modules.setdefault("robomaster", types.SimpleNamespace(camera=None, conn=None, robot=None))

from analysis import load_config, make_filter, replay   # noqa: E402
from ekf import wrap                                    # noqa: E402
import run_trials                                       # noqa: E402

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = load_config()


def test_bearing_jacobian_matches_finite_difference():
    f = make_filter(CFG)
    s = np.array([0.4, -0.03, 0.1])
    _, H = f.expected_bearing(s)
    num = [(f.expected_bearing(s + d)[0] - f.expected_bearing(s - d)[0]) / 2e-7 for d in np.eye(3) * 1e-7]
    assert np.allclose(H, num, atol=1e-6)


def test_covariance_grows_in_prediction_and_shrinks_in_correction():
    f = make_filter(CFG)
    f.align = 0.0
    p0 = np.trace(f.P)
    f.predict(0.005, 0.0, 0.0, 0.02)
    p1 = np.trace(f.P)
    h, _ = f.expected_bearing(f.x)
    f.update(h + 0.002)
    assert p1 > p0 and np.trace(f.P) < p1
    assert np.allclose(f.P, f.P.T) and np.all(np.linalg.eigvalsh(f.P) > 0)


class FakeRobot:
    """Moves at the commanded speed with a slight turn, so the trial loop can run without hardware."""

    def __init__(self):
        self.pose, self.v, self.t = np.zeros(3), 0.0, None

    def zero(self):
        self.pose[:] = 0

    def odometry(self):
        now = time.time()
        if self.t is not None:
            d = self.v * (now - self.t)
            self.pose += [d * math.cos(self.pose[2]), d * math.sin(self.pose[2]), 0.002 * d]
        self.t = now
        return tuple(self.pose)

    def drive(self, v):
        self.v = v

    def stop(self):
        self.v = 0.0


class FakeCamera:
    """Gives a new bearing from the robot's pose every second time it is asked, with the camera turned by 3 deg."""

    def __init__(self, bot):
        self.bot, self.asked, self.bearing = bot, 0, None

    @property
    def count(self):
        x, y, th = self.bot.pose
        l, (tx, ty) = CFG["camera"]["offset"], CFG["tag"]["xy"]
        self.bearing = wrap(math.atan2(ty - (y - l * math.sin(th)), tx - (x - l * math.cos(th))) - th + math.radians(3))
        self.asked += 1
        return self.asked // 2


def test_live_trial_is_reproduced_by_replay():
    bot = FakeRobot()
    ekf = make_filter(CFG)
    rows, odo = run_trials.drive_trial(CFG, bot, FakeCamera(bot), ekf)
    log = [dict(zip(run_trials.COLUMNS, map(str, r))) for r in rows]
    f, gains, _ = replay(CFG, log, (0, 0, 0))
    assert abs(math.degrees(ekf.offset) - 3) < 0.1 and abs(ekf.x[1]) < 0.005
    assert abs(ekf.x[0] - CFG["path"]["length"]) < 0.05
    assert np.allclose(f.x, ekf.x, atol=1e-5) and np.allclose(f.P, ekf.P, rtol=1e-3)   # log is rounded
    assert len(gains) == ekf.readings > 20
