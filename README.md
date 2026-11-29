# EKF localization with a tag bearing (SCE-672, Project Phase 4)

A RoboMaster EP Core drives 1 m in a straight line past an AprilTag that stands beside the path.
An Extended Kalman Filter estimates the robot's pose `[x, y, theta]` (front-bumper centre):

- **prediction** from wheel odometry and the IMU heading, with `P = F P F^T + Q` (13B.3)
- **correction** from the camera bearing to the tag, with `K = P H^T (H P H^T + R)^-1` (13A.4) and `P = (I - K H) P` (13A.5)
- **camera alignment**: bearings from the first 15 cm of each run only measure the camera's yaw offset, which is then subtracted from later bearings
- **focal length**: estimated from the logged runs (`analysis.fit_fx`), since the camera was not calibrated beforehand

## Files

| file | what it does |
|---|---|
| `config.yaml` | tag position, camera, path and filter settings (Q, R, P0) |
| `ekf.py` | the filter |
| `robot.py` | robot connection, wheel commands, odometry, tag bearing from the camera |
| `run_trials.py` | runs one trial at a time and asks for the tape-measured final position |
| `analysis.py` | runs the EKF on every logged trial, then the results table, trajectory plot and the optional investigation (no covariance propagation) |
| `results/` | `summary.json` and one log per trial |

## Running

Tested on Ubuntu 24.04 with Python 3.12.

```bash
pip install -r requirements.txt
python3 run_trials.py          # robot on Wi-Fi (AP mode); place it on the start mark for each trial
python3 analysis.py results    # table + plots in results/plots
python3 -m pytest tests
```

Coordinates: origin at the start mark, `x` along the path, `y` to the left, heading anticlockwise.
The tag is at (1.50, 0.50) m.
