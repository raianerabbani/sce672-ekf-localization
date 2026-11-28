import math
import threading
import time

import cv2
import numpy as np
from robomaster import camera, conn, robot

RPM_PER_MPS = 1000 / 3.5   # drive_wheels: 1000 RPM = 3.5 m/s


class Robot:
    """RoboMaster EP Core: wheel commands, odometry (x forward, y left, theta anticlockwise) and camera frames."""

    def __init__(self):
        self.ep = robot.Robot()
        self.ep.initialize(conn_type=conn.CONNECTION_WIFI_AP)   # the SDK camera needs this exact constant
        self.pos, self.yaw = (0.0, 0.0), None
        self.ep.chassis.sub_attitude(freq=50, callback=self._on_attitude)
        while self.yaw is None:
            time.sleep(0.02)
        self.yaw_sub = self.yaw          # sub_position reports in the chassis frame at subscription time
        self.ep.chassis.sub_position(cs=0, freq=50, callback=self._on_position)
        self.ep.camera.start_video_stream(display=False, resolution=camera.STREAM_720P)
        time.sleep(1.0)
        self.zero()

    def _on_attitude(self, a):
        self.yaw = -math.radians(a[0])   # IMU yaw is clockwise-positive

    def _on_position(self, p):
        self.pos = (p[0], -p[1])         # SDK y points right

    def zero(self):
        self.pos0, self.yaw0 = self.pos, self.yaw

    def odometry(self):
        """Pose since the last zero(); the third value of sub_position is z, so heading comes from the IMU."""
        dx, dy = self.pos[0] - self.pos0[0], self.pos[1] - self.pos0[1]
        a = self.yaw0 - self.yaw_sub
        x = math.cos(a) * dx + math.sin(a) * dy
        y = -math.sin(a) * dx + math.cos(a) * dy
        th = (self.yaw - self.yaw0 + math.pi) % (2 * math.pi) - math.pi
        return x, y, th

    def drive(self, v):
        """All four wheels at the same speed (m/s), so the robot goes straight without steering."""
        w = int(round(v * RPM_PER_MPS))
        self.ep.chassis.drive_wheels(w1=w, w2=w, w3=w, w4=w)

    def stop(self):
        for _ in range(3):
            self.ep.chassis.drive_wheels(w1=0, w2=0, w3=0, w4=0)
            time.sleep(0.01)

    def frame(self):
        try:
            return self.ep.camera.read_cv2_image(strategy="newest", timeout=0.4)
        except Exception:
            return None

    def close(self):
        self.stop()
        self.ep.camera.stop_video_stream()
        self.ep.close()


class TagCamera:
    """Reads frames in a background thread and keeps the newest tag bearing (rad, anticlockwise positive)."""

    def __init__(self, robot, fx, width, ids):
        self.robot, self.fx, self.width, self.ids = robot, fx, width, set(ids)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        tags = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        self.detector = cv2.aruco.ArucoDetector(tags, params)
        self.bearing, self.count, self.running = None, 0, True
        threading.Thread(target=self._loop, daemon=True).start()

    def detect(self, img):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        for c, i in zip(corners, [] if ids is None else ids.flatten()):
            if int(i) in self.ids:
                u = float(np.mean(c.reshape(4, 2)[:, 0]))
                fx = self.fx * img.shape[1] / self.width        # focal length at this image size
                return math.atan2(img.shape[1] / 2 - u, fx)
        return None

    def _loop(self):
        last = None
        while self.running:
            img = self.robot.frame()
            if img is None or img is last:
                time.sleep(0.005)
                continue
            last = img
            b = self.detect(img)
            if b is not None:
                self.bearing, self.count = b, self.count + 1

    def stop(self):
        self.running = False
