import math

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class BearingEKF:
    """State [x, y, theta] of the front bumper. Prediction from odometry, correction from tag bearing."""

    def __init__(self, tag, cam_offset, q, r, p0, dt=0.02, gate=16.0, align=0.0, propagate=True):
        self.tag = np.array(tag, float)
        self.cam = cam_offset          # camera distance behind the bumper (m)
        self.Q = np.diag(q)
        self.R = r
        self.P0 = np.diag(p0)
        self.dt = dt
        self.gate = gate
        self.align = align             # camera yaw offset is measured over this first stretch of the run (m)
        self.propagate = propagate
        self.reset((0.0, 0.0, 0.0))

    def reset(self, pose):
        self.x = np.array(pose, float)
        self.P = self.P0.copy()
        self.K = np.zeros(3)
        self.readings = 0
        self.travel, self.offsets, self.offset = 0.0, [], 0.0

    def predict(self, dd, dn, dth, dt, moving=True):
        x, y, th = self.x
        c, s = math.cos(th), math.sin(th)
        self.travel += math.hypot(dd, dn)
        self.x = np.array([x + dd * c - dn * s, y + dd * s + dn * c, wrap(th + dth)])
        if self.propagate and moving:
            F = np.array([[1, 0, -dd * s - dn * c],
                          [0, 1, dd * c - dn * s],
                          [0, 0, 1]])
            P = F @ self.P @ F.T + self.Q * (dt / self.dt)          # (13B.3)
            self.P = 0.5 * (P + P.T)

    def expected_bearing(self, state):
        x, y, th = state
        c, s = math.cos(th), math.sin(th)
        dx = self.tag[0] - (x - self.cam * c)
        dy = self.tag[1] - (y - self.cam * s)
        r2 = dx * dx + dy * dy
        h = wrap(math.atan2(dy, dx) - th)
        H = np.array([dy / r2, -dx / r2, self.cam * (dx * c + dy * s) / r2 - 1])
        return h, H

    def update(self, z, use_gate=True):
        h, H = self.expected_bearing(self.x)
        if self.travel < self.align:   # near the start mark odometry has hardly drifted, so z - h is the camera's yaw offset
            self.offsets.append(wrap(z - h))
            self.offset = float(np.mean(self.offsets))
            return False
        z = wrap(z - self.offset)
        v = wrap(z - h)
        S = H @ self.P @ H + self.R
        if use_gate and self.gate > 0 and v * v / S > self.gate and abs(v) > math.radians(12):
            return False
        K = self.P @ H / S                                          # (13A.4)
        self.x = self.x + K * v
        self.x[2] = wrap(self.x[2])
        P = (np.eye(3) - np.outer(K, H)) @ self.P                   # (13A.5)
        self.P = 0.5 * (P + P.T)
        self.K = K
        self.readings += 1
        self.last = (z, h, v)
        return True
