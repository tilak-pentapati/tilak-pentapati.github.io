"""First-principles physics, sensor kinematics, sequence models, and 2D room
simulator for the SCITOS G5 wall-following mobile robot study.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

CLASSES: List[str] = [
    "Move-Forward",
    "Sharp-Right-Turn",
    "Slight-Right-Turn",
    "Slight-Left-Turn",
]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {i: c for i, c in enumerate(CLASSES)}

FS_HZ: float = 9.0
DT_SEC: float = 1.0 / FS_HZ
SONAR_MAX_M: float = 5.0
SONAR_MIN_M: float = 0.15


def speed_of_sound(temp_celsius: float = 20.0) -> float:
    """Acoustic speed of sound in dry air (m/s) via linear Laplace approximation."""
    return 331.3 + 0.606 * temp_celsius


def extract_physics_features(seq_xy: np.ndarray, dt: float = DT_SEC) -> np.ndarray:
    """Compute strictly causal kinematic features from raw (T, 2) [front, left] ranges.

    Returns (T, 5) array:
      0: d_front (m)
      1: d_left  (m)
      2: v_front = (d_front[t] - d_front[t-1]) / dt  (m/s, clipped to [-4, 4])
      3: v_left  = (d_left[t]  - d_left[t-1])  / dt  (m/s, clipped to [-4, 4])
      4: ittc_front = max(0, -v_front / max(d_front, 0.25))  (1/s, inverse time-to-collision)
    """
    d_f = seq_xy[:, 0].astype(np.float64)
    d_l = seq_xy[:, 1].astype(np.float64)

    v_f = np.zeros_like(d_f)
    v_l = np.zeros_like(d_l)
    v_f[1:] = np.clip((d_f[1:] - d_f[:-1]) / dt, -4.0, 4.0)
    v_l[1:] = np.clip((d_l[1:] - d_l[:-1]) / dt, -4.0, 4.0)

    ittc_f = np.clip(np.maximum(0.0, -v_f / np.maximum(d_f, 0.25)), 0.0, 6.0)
    return np.column_stack([d_f, d_l, v_f, v_l, ittc_f]).astype(np.float32)


@dataclass
class GeometricCorridorParams:
    """Three-threshold physical safety corridor for clockwise left-wall following."""

    d_front_crit: float = 0.9005
    d_left_min: float = 0.4945
    d_left_max: float = 0.9010


class AnalyticalCorridorController:
    """Memoryless piecewise-geometric wall-following controller fitted from training data."""

    def __init__(self) -> None:
        self.params = GeometricCorridorParams()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AnalyticalCorridorController":
        """Estimate the 3 geometric corridor thresholds strictly from training data."""
        d_f = X[:, 0]
        d_l = X[:, 1]

        sr_mask = y == CLASS_TO_IDX["Sharp-Right-Turn"]
        non_sr = ~sr_mask
        if np.any(sr_mask) and np.any(non_sr):
            # Midpoint between max front range in Sharp-Right and min front range elsewhere
            self.params.d_front_crit = 0.5 * (
                float(np.max(d_f[sr_mask])) + float(np.min(d_f[non_sr]))
            )

        slight_r = y == CLASS_TO_IDX["Slight-Right-Turn"]
        fwd = y == CLASS_TO_IDX["Move-Forward"]
        slight_l = y == CLASS_TO_IDX["Slight-Left-Turn"]

        if np.any(slight_r) and np.any(fwd):
            self.params.d_left_min = 0.5 * (
                float(np.max(d_l[slight_r])) + float(np.min(d_l[fwd]))
            )
        if np.any(fwd) and np.any(slight_l):
            self.params.d_left_max = 0.5 * (
                float(np.max(d_l[fwd])) + float(np.min(d_l[slight_l]))
            )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        d_f = X[:, 0]
        d_l = X[:, 1]
        p = self.params
        out = np.full(len(X), CLASS_TO_IDX["Move-Forward"], dtype=np.int64)
        out[d_l > p.d_left_max] = CLASS_TO_IDX["Slight-Left-Turn"]
        out[d_l < p.d_left_min] = CLASS_TO_IDX["Slight-Right-Turn"]
        out[d_f <= p.d_front_crit] = CLASS_TO_IDX["Sharp-Right-Turn"]
        return out


def causal_kalman_filter_1d(
    z: np.ndarray,
    dt: float = DT_SEC,
    process_var: float = 0.18,
    meas_var: float = 0.005,
) -> np.ndarray:
    """Strictly causal 1D constant-velocity Kalman filter for an ultrasonic range signal."""
    n = len(z)
    out = np.empty(n, dtype=np.float64)
    # State x = [d, d_dot]^T
    x = np.array([float(z[0]), 0.0], dtype=np.float64)
    P = np.array([[meas_var, 0.0], [0.0, 0.5]], dtype=np.float64)
    F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    Q = process_var * np.array(
        [[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]], dtype=np.float64
    )
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    R = float(meas_var)
    I2 = np.eye(2, dtype=np.float64)

    out[0] = x[0]
    for k in range(1, n):
        # Predict
        x = F @ x
        P = F @ P @ F.T + Q
        # Update
        innov = float(z[k]) - x[0]
        S = P[0, 0] + R
        K = P[:, 0] / S
        x = x + K * innov
        P = (I2 - np.outer(K, H[0])) @ P
        out[k] = x[0]
    return out


class KalmanCorridorController:
    """Causal constant-velocity Kalman filter cascaded with the geometric corridor."""

    def __init__(self, process_var: float = 0.35) -> None:
        self.base = AnalyticalCorridorController()
        self.process_var = process_var

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KalmanCorridorController":
        self.base.fit(X, y)
        return self

    def predict_sequence(
        self, seq_xy: np.ndarray, meas_sigma: float = 0.05
    ) -> np.ndarray:
        r = max(meas_sigma**2, 1e-5)
        f_hat = causal_kalman_filter_1d(
            seq_xy[:, 0], dt=DT_SEC, process_var=self.process_var, meas_var=r
        )
        l_hat = causal_kalman_filter_1d(
            seq_xy[:, 1], dt=DT_SEC, process_var=self.process_var, meas_var=r
        )
        return self.base.predict(np.column_stack([f_hat, l_hat]))


class SequenceLSTMClassifier(nn.Module):
    """Sequence-to-sequence LSTM or BiLSTM matching MATLAB's RobotExperiment.mlx."""

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 100,
        num_classes: int = 4,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        hc: Tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        out, hc_new = self.lstm(x, hc)
        logits = self.fc(out)
        return logits, hc_new


# ---------------------------------------------------------------------------
# 2D Differential-Drive Unicycle Room Simulator (SCITOS G5 Geometry)
# ---------------------------------------------------------------------------

def build_l_room_segments() -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Non-convex L-shaped room (10 m x 8 m with an inner 4 m x 4 m corner & pillar).

    Includes both concave 90-deg corners (requiring Sharp-Right-Turn) and a convex
    outer corner (requiring Slight-Left-Turn to re-acquire the left wall), mirroring
    the SCITOS G5 experimental room in Freire et al. (2009).
    """
    poly = [
        (0.0, 0.0),
        (0.0, 8.0),
        (10.0, 8.0),
        (10.0, 3.6),
        (5.6, 3.6),
        (5.6, 0.0),
    ]
    segs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for i in range(len(poly)):
        segs.append((poly[i], poly[(i + 1) % len(poly)]))
    # Add a small interior rectangular column near the wide corridor to test clearance
    pillar = [(3.4, 5.2), (4.4, 5.2), (4.4, 6.0), (3.4, 6.0)]
    for i in range(len(pillar)):
        segs.append((pillar[i], pillar[(i + 1) % len(pillar)]))
    return segs


def ray_segment_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> float:
    """Exact 2D ray-segment intersection distance t >= 0 (or inf if no hit)."""
    sx = x2 - x1
    sy = y2 - y1
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-12:
        return math.inf
    qpx = x1 - ox
    qpy = y1 - oy
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * dy - qpy * dx) / denom
    if t >= 0.0 and 0.0 <= u <= 1.0:
        return t
    return math.inf


def point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    """Exact Euclidean distance from point (px, py) to segment [(x1,y1), (x2,y2)]."""
    vx = x2 - x1
    vy = y2 - y1
    wx = px - x1
    wy = py - y1
    c1 = vx * wx + vy * wy
    if c1 <= 0.0:
        return math.hypot(px - x1, py - y1)
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return math.hypot(px - x2, py - y2)
    b = c1 / c2
    return math.hypot(px - (x1 + b * vx), py - (y1 + b * vy))


def sense_scitos_g5(
    x: float,
    y: float,
    theta: float,
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    rng: np.random.Generator,
    noise_sigma: float = 0.0,
    robot_radius: float = 0.25,
) -> Tuple[float, float, float]:
    """Simulate the SCITOS G5 24-sensor ultrasonic ring (15-deg spacing).

    Aggregates the minimum reading within the 60-deg front arc ([-30, +30] deg)
    and 60-deg left arc ([+60, +120] deg), matching Freire et al. (2009), and
    returns (d_front, d_left, true_min_wall_clearance).
    """
    angles_deg = np.arange(0.0, 360.0, 15.0)
    readings = np.full(len(angles_deg), SONAR_MAX_M, dtype=np.float64)
    for i, deg in enumerate(angles_deg):
        ang = theta + math.radians(deg)
        dx = math.cos(ang)
        dy = math.sin(ang)
        best = SONAR_MAX_M + robot_radius
        for (x1, y1), (x2, y2) in segments:
            d = ray_segment_distance(x, y, dx, dy, x1, y1, x2, y2)
            if d < best:
                best = d
        # Surface-to-wall distance from robot perimeter
        r_surf = max(0.05, min(SONAR_MAX_M, best - robot_radius))
        readings[i] = r_surf

    # 60-deg front arc: 330, 345, 0, 15, 30 deg -> indices [22, 23, 0, 1, 2]
    front_idx = [22, 23, 0, 1, 2]
    # 60-deg left arc: 60, 75, 90, 105, 120 deg -> indices [4, 5, 6, 7, 8]
    left_idx = [4, 5, 6, 7, 8]

    d_front = float(np.min(readings[front_idx]))
    d_left = float(np.min(readings[left_idx]))

    if noise_sigma > 0.0:
        d_front = float(np.clip(d_front + rng.normal(0.0, noise_sigma), SONAR_MIN_M, SONAR_MAX_M))
        d_left = float(np.clip(d_left + rng.normal(0.0, noise_sigma), SONAR_MIN_M, SONAR_MAX_M))

    min_clear = min(
        point_to_segment_distance(x, y, x1, y1, x2, y2) - robot_radius
        for (x1, y1), (x2, y2) in segments
    )
    return d_front, d_left, min_clear


# Discrete action -> unicycle (v [m/s], omega [rad/s]) velocity mapping
ACTION_CONTROLS: Dict[int, Tuple[float, float]] = {
    CLASS_TO_IDX["Move-Forward"]: (0.35, 0.00),
    CLASS_TO_IDX["Sharp-Right-Turn"]: (0.10, -1.25),
    CLASS_TO_IDX["Slight-Right-Turn"]: (0.28, -0.45),
    CLASS_TO_IDX["Slight-Left-Turn"]: (0.28, +0.45),
}


def simulate_closed_loop(
    controller_fn,
    segments: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    n_steps: int = 900,
    noise_sigma: float = 0.0,
    seed: int = 42,
    start_pose: Tuple[float, float, float] = (0.95, 1.2, math.pi / 2.0),
) -> Dict[str, object]:
    """Run closed-loop 2D unicycle integration with RK2 midpoint stepping at 9 Hz."""
    rng = np.random.default_rng(seed)
    x, y, theta = start_pose
    xs, ys, thetas, actions, d_fronts, d_lefts, clears = [], [], [], [], [], [], []

    collided = False
    collision_step = None
    total_dist = 0.0
    prev_omega = 0.0
    chatter_sum = 0.0
    action_switches = 0
    prev_action = None

    for step in range(n_steps):
        d_f, d_l, clear = sense_scitos_g5(x, y, theta, segments, rng, noise_sigma=noise_sigma)
        if clear <= 0.02:
            collided = True
            collision_step = step
            xs.append(x)
            ys.append(y)
            thetas.append(theta)
            d_fronts.append(d_f)
            d_lefts.append(d_l)
            clears.append(clear)
            break

        act = int(controller_fn(d_f, d_l, step))
        v, omega = ACTION_CONTROLS[act]

        xs.append(x)
        ys.append(y)
        thetas.append(theta)
        actions.append(act)
        d_fronts.append(d_f)
        d_lefts.append(d_l)
        clears.append(clear)

        if step > 0:
            chatter_sum += abs(omega - prev_omega)
            if act != prev_action:
                action_switches += 1
        prev_omega = omega
        prev_action = act

        # Midpoint (RK2) unicycle kinematics integration
        theta_mid = theta + 0.5 * omega * DT_SEC
        nx = x + v * math.cos(theta_mid) * DT_SEC
        ny = y + v * math.sin(theta_mid) * DT_SEC
        ntheta = (theta + omega * DT_SEC + math.pi) % (2.0 * math.pi) - math.pi
        total_dist += math.hypot(nx - x, ny - y)
        x, y, theta = nx, ny, ntheta

    d_left_arr = np.asarray(d_lefts, dtype=np.float64)
    target_band_mid = 0.6975  # midpoint of [0.495, 0.900] m nominal corridor
    in_corridor_pct = float(np.mean((d_left_arr >= 0.495) & (d_left_arr <= 0.900)) * 100.0) if len(d_left_arr) else 0.0
    wall_rmse = float(np.sqrt(np.mean((np.minimum(d_left_arr, 2.0) - target_band_mid) ** 2))) if len(d_left_arr) else math.nan

    return {
        "collided": collided,
        "collision_step": collision_step,
        "steps_survived": len(actions),
        "duration_s": round(len(actions) * DT_SEC, 2),
        "distance_m": round(total_dist, 2),
        "min_clearance_m": round(float(np.min(clears)) if clears else 0.0, 3),
        "in_corridor_pct": round(in_corridor_pct, 2),
        "wall_rmse_m": round(wall_rmse, 3),
        "action_switches": int(action_switches),
        "switch_rate_pct": round(100.0 * action_switches / max(1, len(actions) - 1), 2),
        "chatter_rad_s_per_step": round(chatter_sum / max(1, len(actions) - 1), 4),
        "traj_x": [round(v, 3) for v in xs[::2]],
        "traj_y": [round(v, 3) for v in ys[::2]],
        "traj_act": [int(a) for a in actions[::2]],
    }
