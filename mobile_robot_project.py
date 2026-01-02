"""
mobile_robot_project.py

Implements:
- Task 1: Differential-drive kinematics + odometry integration + open-loop square demo + drift metrics + plots
- Task 2: 10x10 grid map + A* planning + waypoint tracking (pure pursuit-ish) + optional dynamic obstacle replan
- Task 3: EKF localization with range-bearing landmarks + optional EKF-SLAM + uncertainty ellipses + plots

Author: Bilal Tariq, Abdul Moiz, Sarmad Tipu"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional


# -----------------------------
# Utilities
# -----------------------------
def wrap_angle(theta: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (theta + np.pi) % (2 * np.pi) - np.pi


def rot2d(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


def cov_ellipse_points(mu_xy: np.ndarray, cov_xy: np.ndarray, n_std: float = 2.0, n_pts: int = 60) -> np.ndarray:
    """Return Nx2 ellipse points for covariance ellipse (2D)."""
    # Eigen-decomposition
    vals, vecs = np.linalg.eigh(cov_xy)
    vals = np.maximum(vals, 1e-12)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]

    t = np.linspace(0, 2 * np.pi, n_pts)
    circle = np.stack([np.cos(t), np.sin(t)], axis=0)  # 2 x n_pts
    radii = n_std * np.sqrt(vals)
    ell = (vecs @ (radii[:, None] * circle)).T + mu_xy[None, :]
    return ell


# -----------------------------
# Task 1: Kinematics + Odometry
# -----------------------------
@dataclass
class DiffDriveParams:
    wheel_radius: float = 0.036  # meters (as from https://github.com/turtlebot/turtlebot4-hardware)
    wheel_base: float = 0.235     # meters (as from https://iroboteducation.github.io/create3_docs/hw/mechanical/)
    # NOTE: I got them from the CAD step file.


@dataclass
class NoiseParams:
    # Motion noise (used for "ground-truth" vs odometry drift simulation)
    wheel_sigma: float = 0.02  # rad/s noise on each wheel speed (for ground-truth actuation)


class DifferentialDrive:
    def __init__(self, params: DiffDriveParams):
        self.p = params

    def wheel_speeds_to_body_twist(self, w_l: float, w_r: float) -> Tuple[float, float]:
        """
        Forward kinematics for differential drive:
          v = r/2 * (w_r + w_l)
          omega = r/L * (w_r - w_l)
        """
        r, L = self.p.wheel_radius, self.p.wheel_base
        v = 0.5 * r * (w_r + w_l)
        omega = (r / L) * (w_r - w_l)
        return v, omega

    def integrate_pose(self, x: float, y: float, th: float, v: float, omega: float, dt: float) -> Tuple[float, float, float]:
        """
        Nonholonomic integration (unicycle model):
          x += v cos(th) dt
          y += v sin(th) dt
          th += omega dt
        """
        x_new = x + v * math.cos(th) * dt
        y_new = y + v * math.sin(th) * dt
        th_new = wrap_angle(th + omega * dt)
        return x_new, y_new, th_new


class KinematicsOdometrySim:
    """
    Simulates:
    - "Ground-truth" robot motion with wheel-speed noise
    - "Odometry" estimate integrating commanded wheel speeds (no external reference)
    """
    def __init__(self, dd: DifferentialDrive, noise: NoiseParams):
        self.dd = dd
        self.noise = noise

    def run(self, x0: np.ndarray, wheel_cmds: List[Tuple[float, float, float]]) -> Dict[str, np.ndarray]:
        """
        wheel_cmds: list of (w_l_cmd, w_r_cmd, duration_s) segments
        Returns trajectories for gt and odom:
          gt: Nx3, odom: Nx3, time: N
        """
        dt = 0.02
        gt = [x0.copy()]
        od = [x0.copy()]
        t = [0.0]

        xg, yg, thg = float(x0[0]), float(x0[1]), float(x0[2])
        xo, yo, tho = float(x0[0]), float(x0[1]), float(x0[2])

        for (wlc, wrc, dur) in wheel_cmds:
            steps = int(max(1, round(dur / dt)))
            for _ in range(steps):
                # Ground-truth uses noisy wheel speeds
                wl_gt = wlc + np.random.randn() * self.noise.wheel_sigma
                wr_gt = wrc + np.random.randn() * self.noise.wheel_sigma
                v_gt, om_gt = self.dd.wheel_speeds_to_body_twist(wl_gt, wr_gt)
                xg, yg, thg = self.dd.integrate_pose(xg, yg, thg, v_gt, om_gt, dt)

                # Odometry integrates commanded wheel speeds (no noise)
                v_o, om_o = self.dd.wheel_speeds_to_body_twist(wlc, wrc)
                xo, yo, tho = self.dd.integrate_pose(xo, yo, tho, v_o, om_o, dt)

                gt.append(np.array([xg, yg, thg], dtype=float))
                od.append(np.array([xo, yo, tho], dtype=float))
                t.append(t[-1] + dt)

        return {
            "time": np.array(t),
            "gt": np.vstack(gt),
            "odom": np.vstack(od),
        }

    def square_open_loop_commands(
        self, side_m: float = 1.0, v_mps: float = 0.2, turn_rate_rps: float = 0.7
    ) -> List[Tuple[float, float, float]]:
        """
        Open-loop: drive straight for side_m, then rotate ~90deg, repeated 4 times.
        We command via wheel angular speeds.
        """
        r, L = self.dd.p.wheel_radius, self.dd.p.wheel_base

        # Straight: v desired -> wl=wr = v/r
        w_straight = v_mps / r
        t_straight = side_m / max(1e-6, v_mps)

        # Turn in place: omega desired -> (r/L)(wr - wl) = omega, with v=0 => wr = -wl
        # Choose wr = +w_turn, wl = -w_turn => omega = (r/L)(w_turn - (-w_turn)) = 2r w_turn / L
        w_turn = (turn_rate_rps * L) / (2 * r)
        t_turn = (np.pi / 2) / max(1e-6, turn_rate_rps)

        cmds = []
        for _ in range(4):
            cmds.append((w_straight, w_straight, t_straight))
            cmds.append((-w_turn, +w_turn, t_turn))
        return cmds


# -----------------------------
# Task 2: Map + A* + Control
# -----------------------------
class GridMap:
    """
    2D occupancy grid in world coords [0, size] x [0, size].
    """
    def __init__(self, size_m: float = 10.0, res_m: float = 0.2):
        self.size_m = size_m
        self.res_m = res_m
        self.n = int(round(size_m / res_m))
        self.occ = np.zeros((self.n, self.n), dtype=np.uint8)

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        i = int(np.clip(y / self.res_m, 0, self.n - 1))
        j = int(np.clip(x / self.res_m, 0, self.n - 1))
        return i, j

    def cell_to_world(self, i: int, j: int) -> Tuple[float, float]:
        x = (j + 0.5) * self.res_m
        y = (i + 0.5) * self.res_m
        return x, y

    def add_rect_obstacle(self, x0: float, y0: float, x1: float, y1: float):
        """Axis-aligned rectangle obstacle in world coords."""
        x0, x1 = sorted([x0, x1])
        y0, y1 = sorted([y0, y1])
        i0, j0 = self.world_to_cell(x0, y0)
        i1, j1 = self.world_to_cell(x1, y1)
        self.occ[i0:i1 + 1, j0:j1 + 1] = 1

    def inflate(self, radius_m: float) -> np.ndarray:
        """Inflate obstacles by radius (robot size) in cells."""
        r = int(np.ceil(radius_m / self.res_m))
        inflated = self.occ.copy()
        if r <= 0:
            return inflated
        occ_idx = np.argwhere(self.occ == 1)
        for (i, j) in occ_idx:
            i0, i1 = max(0, i - r), min(self.n - 1, i + r)
            j0, j1 = max(0, j - r), min(self.n - 1, j + r)
            inflated[i0:i1 + 1, j0:j1 + 1] = 1
        return inflated


def astar(grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    """
    A* on 4-connected grid.
    grid: 0 free, 1 occupied
    """
    n, m = grid.shape
    si, sj = start
    gi, gj = goal
    if grid[si, sj] == 1 or grid[gi, gj] == 1:
        return None

    def h(a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    import heapq
    pq = []
    heapq.heappush(pq, (h(start, goal), 0.0, start))
    came = {start: None}
    gscore = {start: 0.0}

    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while pq:
        _, g, cur = heapq.heappop(pq)
        if cur == goal:
            path = []
            c = cur
            while c is not None:
                path.append(c)
                c = came[c]
            path.reverse()
            return path

        for di, dj in nbrs:
            ni, nj = cur[0] + di, cur[1] + dj
            if not (0 <= ni < n and 0 <= nj < m):
                continue
            if grid[ni, nj] == 1:
                continue
            ng = g + 1.0
            nxt = (ni, nj)
            if nxt not in gscore or ng < gscore[nxt]:
                gscore[nxt] = ng
                came[nxt] = cur
                f = ng + h(nxt, goal)
                heapq.heappush(pq, (f, ng, nxt))
    return None


class WaypointFollower:
    """
    Simple waypoint tracking for differential drive (go-to-goal / pure-pursuit-ish).
    Produces (v, omega) then converted to wheel speeds.
    """
    def __init__(self, dd: DifferentialDrive, v_max: float = 0.35, omega_max: float = 1.5):
        self.dd = dd
        self.v_max = v_max
        self.omega_max = omega_max

    def control(self, pose: np.ndarray, target_xy: np.ndarray) -> Tuple[float, float]:
        x, y, th = float(pose[0]), float(pose[1]), float(pose[2])
        dx, dy = float(target_xy[0] - x), float(target_xy[1] - y)
        dist = math.hypot(dx, dy)
        desired_heading = math.atan2(dy, dx)
        heading_err = wrap_angle(desired_heading - th)

        # Proportional control
        k_v = 0.8
        k_w = 2.0
        v = np.clip(k_v * dist, 0.0, self.v_max)

        # Slow down when large heading error
        v *= max(0.0, math.cos(heading_err))

        omega = np.clip(k_w * heading_err, -self.omega_max, self.omega_max)
        return v, omega

    def vomega_to_wheels(self, v: float, omega: float) -> Tuple[float, float]:
        r, L = self.dd.p.wheel_radius, self.dd.p.wheel_base
        # v = r/2 (wr + wl), omega = r/L (wr - wl)
        wr = (v / r) + (omega * L / (2 * r))
        wl = (v / r) - (omega * L / (2 * r))
        return wl, wr


# -----------------------------
# Task 3: EKF Localization + EKF-SLAM (Landmark-based)
# -----------------------------
@dataclass
class EKFParams:
    # Process noise (on v, omega)
    sigma_v: float = 0.05
    sigma_omega: float = 0.10
    # Measurement noise (range, bearing)
    sigma_r: float = 0.10
    sigma_b: float = math.radians(2.0)


def ekf_predict(mu: np.ndarray, Sigma: np.ndarray, u: np.ndarray, dt: float, ekfp: EKFParams) -> Tuple[np.ndarray, np.ndarray]:
    """
    EKF predict for robot pose [x,y,theta] using control u=[v,omega].
    """
    x, y, th = float(mu[0]), float(mu[1]), float(mu[2])
    v, om = float(u[0]), float(u[1])

    # Motion model
    x2 = x + v * math.cos(th) * dt
    y2 = y + v * math.sin(th) * dt
    th2 = wrap_angle(th + om * dt)
    mu2 = mu.copy()
    mu2[0], mu2[1], mu2[2] = x2, y2, th2

    # Jacobian wrt state
    G = np.eye(3)
    G[0, 2] = -v * math.sin(th) * dt
    G[1, 2] =  v * math.cos(th) * dt

    # Jacobian wrt noise on controls (v, omega)
    V = np.zeros((3, 2))
    V[0, 0] = math.cos(th) * dt
    V[1, 0] = math.sin(th) * dt
    V[2, 1] = dt

    M = np.diag([ekfp.sigma_v**2, ekfp.sigma_omega**2])  # control noise covariance
    Sigma2 = G @ Sigma @ G.T + V @ M @ V.T
    Sigma2 = 0.5 * (Sigma2 + Sigma2.T)
    return mu2, Sigma2


def ekf_update_landmarks(
    mu: np.ndarray, Sigma: np.ndarray,
    z_list: List[Tuple[int, float, float]],
    landmarks: Dict[int, Tuple[float, float]],
    ekfp: EKFParams
) -> Tuple[np.ndarray, np.ndarray]:
    """
    EKF update for known landmark positions.
    Each measurement z: (id, range, bearing) in robot frame bearing relative to robot heading.
    """
    R = np.diag([ekfp.sigma_r**2, ekfp.sigma_b**2])

    for (lid, rng, brg) in z_list:
        if lid not in landmarks:
            continue
        lx, ly = landmarks[lid]
        x, y, th = float(mu[0]), float(mu[1]), float(mu[2])

        dx, dy = lx - x, ly - y
        q = dx*dx + dy*dy
        if q < 1e-9:
            continue
        r_hat = math.sqrt(q)
        b_hat = wrap_angle(math.atan2(dy, dx) - th)
        z_hat = np.array([r_hat, b_hat], dtype=float)
        z = np.array([rng, brg], dtype=float)
        innov = z - z_hat
        innov[1] = wrap_angle(innov[1])

        # H: 2x3
        H = np.zeros((2, 3))
        H[0, 0] = -dx / r_hat
        H[0, 1] = -dy / r_hat
        H[1, 0] =  dy / q
        H[1, 1] = -dx / q
        H[1, 2] = -1.0

        S = H @ Sigma @ H.T + R
        K = Sigma @ H.T @ np.linalg.inv(S)

        mu = mu + K @ innov
        mu[2] = wrap_angle(mu[2])
        Sigma = (np.eye(3) - K @ H) @ Sigma
        Sigma = 0.5 * (Sigma + Sigma.T)

    return mu, Sigma


# --- EKF-SLAM (optional): state = [x,y,th, l1x,l1y, l2x,l2y, ...]
def ekf_slam_predict(mu: np.ndarray, Sigma: np.ndarray, u: np.ndarray, dt: float, ekfp: EKFParams) -> Tuple[np.ndarray, np.ndarray]:
    n = mu.shape[0]
    x, y, th = float(mu[0]), float(mu[1]), float(mu[2])
    v, om = float(u[0]), float(u[1])

    mu2 = mu.copy()
    mu2[0] = x + v * math.cos(th) * dt
    mu2[1] = y + v * math.sin(th) * dt
    mu2[2] = wrap_angle(th + om * dt)

    # G is NxN, only top-left depends on theta
    G = np.eye(n)
    G[0, 2] = -v * math.sin(th) * dt
    G[1, 2] =  v * math.cos(th) * dt

    V = np.zeros((n, 2))
    V[0, 0] = math.cos(th) * dt
    V[1, 0] = math.sin(th) * dt
    V[2, 1] = dt

    M = np.diag([ekfp.sigma_v**2, ekfp.sigma_omega**2])
    Sigma2 = G @ Sigma @ G.T + V @ M @ V.T
    Sigma2 = 0.5 * (Sigma2 + Sigma2.T)
    return mu2, Sigma2


def ekf_slam_update(
    mu: np.ndarray, Sigma: np.ndarray,
    z_list: List[Tuple[int, float, float]],
    landmark_ids: List[int],
    ekfp: EKFParams
) -> Tuple[np.ndarray, np.ndarray]:
    """
    EKF-SLAM update with known data association (IDs given).
    Landmark i stored at indices: 3 + 2*k, 3 + 2*k + 1, where k = landmark_ids.index(id)
    If a landmark is "uninitialized" (NaN), initialize from current pose + measurement.
    """
    R = np.diag([ekfp.sigma_r**2, ekfp.sigma_b**2])

    for (lid, rng, brg) in z_list:
        if lid not in landmark_ids:
            continue
        k = landmark_ids.index(lid)
        ix = 3 + 2*k
        iy = ix + 1

        x, y, th = float(mu[0]), float(mu[1]), float(mu[2])

        # Initialize landmark if needed
        if np.isnan(mu[ix]) or np.isnan(mu[iy]):
            # landmark in world: [x,y] + R(th) * [rng*cos(brg), rng*sin(brg)]
            local = np.array([rng * math.cos(brg), rng * math.sin(brg)], dtype=float)
            world = np.array([x, y], dtype=float) + rot2d(th) @ local
            mu[ix], mu[iy] = float(world[0]), float(world[1])
            # give it large initial covariance (still allow filter to settle)
            Sigma[ix:iy+1, ix:iy+1] += np.eye(2) * 5.0

        lx, ly = float(mu[ix]), float(mu[iy])
        dx, dy = lx - x, ly - y
        q = dx*dx + dy*dy
        if q < 1e-9:
            continue
        r_hat = math.sqrt(q)
        b_hat = wrap_angle(math.atan2(dy, dx) - th)
        z_hat = np.array([r_hat, b_hat], dtype=float)
        z = np.array([rng, brg], dtype=float)
        innov = z - z_hat
        innov[1] = wrap_angle(innov[1])

        n = mu.shape[0]
        H = np.zeros((2, n))

        # Derivatives wrt robot pose
        H[0, 0] = -dx / r_hat
        H[0, 1] = -dy / r_hat
        H[1, 0] =  dy / q
        H[1, 1] = -dx / q
        H[1, 2] = -1.0

        # Derivatives wrt landmark position
        H[0, ix] =  dx / r_hat
        H[0, iy] =  dy / r_hat
        H[1, ix] = -dy / q
        H[1, iy] =  dx / q

        S = H @ Sigma @ H.T + R
        K = Sigma @ H.T @ np.linalg.inv(S)

        mu = mu + K @ innov
        mu[2] = wrap_angle(mu[2])
        Sigma = (np.eye(n) - K @ H) @ Sigma
        Sigma = 0.5 * (Sigma + Sigma.T)

    return mu, Sigma


# -----------------------------
# Sensor simulation (range-bearing landmarks)
# -----------------------------
def sense_landmarks(
    gt_pose: np.ndarray,
    landmarks: Dict[int, Tuple[float, float]],
    max_range: float = 6.0,
    ekfp: Optional[EKFParams] = None
) -> List[Tuple[int, float, float]]:
    """
    Simulate range/bearing observations to landmarks within max_range.
    If ekfp given, add Gaussian noise.
    """
    x, y, th = float(gt_pose[0]), float(gt_pose[1]), float(gt_pose[2])
    out = []
    for lid, (lx, ly) in landmarks.items():
        dx, dy = lx - x, ly - y
        rng = math.hypot(dx, dy)
        if rng > max_range:
            continue
        brg = wrap_angle(math.atan2(dy, dx) - th)
        if ekfp is not None:
            rng += np.random.randn() * ekfp.sigma_r
            brg = wrap_angle(brg + np.random.randn() * ekfp.sigma_b)
        out.append((lid, float(rng), float(brg)))
    return out


# -----------------------------
# Demo pipelines for Task 1/2/3
# -----------------------------
def task1_demo():
    dd = DifferentialDrive(DiffDriveParams())
    sim = KinematicsOdometrySim(dd, NoiseParams(wheel_sigma=0.03))

    cmds = sim.square_open_loop_commands(side_m=1.0, v_mps=0.22, turn_rate_rps=0.9)
    x0 = np.array([1.0, 1.0, 0.0], dtype=float)

    data = sim.run(x0, cmds)
    gt, od = data["gt"], data["odom"]

    drift_xy = np.linalg.norm(gt[-1, :2] - od[-1, :2])
    drift_th = abs(wrap_angle(gt[-1, 2] - od[-1, 2]))

    plt.figure()
    plt.plot(gt[:, 0], gt[:, 1], label="Ground-truth")
    plt.plot(od[:, 0], od[:, 1], label="Odometry (predicted)")
    plt.axis("equal")
    plt.grid(True)
    plt.title(f"Task 1: Square Path (Drift: {drift_xy:.3f} m, Heading err: {math.degrees(drift_th):.2f} deg)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend()

    plt.figure()
    plt.plot(data["time"], np.linalg.norm(gt[:, :2] - od[:, :2], axis=1))
    plt.grid(True)
    plt.title("Task 1: Position Error vs Time (Odometry drift accumulation)")
    plt.xlabel("time (s)")
    plt.ylabel("pos error (m)")

    return data


def build_default_map() -> GridMap:
    gm = GridMap(size_m=10.0, res_m=0.2)
    # Some static obstacles (rectangles)
    gm.add_rect_obstacle(2.0, 2.0, 3.0, 7.5)
    gm.add_rect_obstacle(5.0, 0.5, 5.6, 4.0)
    gm.add_rect_obstacle(6.5, 5.5, 9.0, 6.2)
    gm.add_rect_obstacle(7.2, 2.0, 9.0, 3.0)
    return gm


def task2_plan_and_follow(dynamic: bool = True):
    dd = DifferentialDrive(DiffDriveParams())
    follower = WaypointFollower(dd)

    gm = build_default_map()
    inflated = gm.inflate(radius_m=0.25)  # robot radius approx

    start_pose = np.array([0.8, 0.8, 0.0], dtype=float)
    goal_xy = np.array([9.2, 9.2], dtype=float)

    start_cell = gm.world_to_cell(start_pose[0], start_pose[1])
    goal_cell = gm.world_to_cell(goal_xy[0], goal_xy[1])

    path_cells = astar(inflated, start_cell, goal_cell)
    if path_cells is None:
        raise RuntimeError("No path found. Try adjusting obstacles/resolution.")

    waypoints = np.array([gm.cell_to_world(i, j) for (i, j) in path_cells], dtype=float)

    # Simulate following in continuous time
    dt = 0.05
    pose = start_pose.copy()
    traj = [pose.copy()]

    # Optional dynamic obstacle: introduce a moving block and replan occasionally
    moving_block_center = np.array([4.2, 7.8], dtype=float)
    moving_block_vel = np.array([0.02, -0.03], dtype=float)

    wp_idx = 0
    reached = False
    total_t = 0.0
    replans = 0

    def replan_if_needed(pose_xy: np.ndarray) -> np.ndarray:
        nonlocal replans
        start_c = gm.world_to_cell(pose_xy[0], pose_xy[1])
        g_c = goal_cell
        p = astar(inflated, start_c, g_c)
        if p is None:
            return waypoints
        replans += 1
        return np.array([gm.cell_to_world(i, j) for (i, j) in p], dtype=float)

    # Follow until goal reached or max steps
    for step in range(4000):
        total_t += dt

        # Dynamic obstacle motion + reinflate map
        if dynamic:
            moving_block_center[:] = moving_block_center + moving_block_vel
            # bounce in bounds
            for k in range(2):
                if moving_block_center[k] < 1.0 or moving_block_center[k] > 9.0:
                    moving_block_vel[k] *= -1.0

            # rebuild inflated occupancy with moving obstacle
            gm_dyn = build_default_map()
            cx, cy = float(moving_block_center[0]), float(moving_block_center[1])
            gm_dyn.add_rect_obstacle(cx - 0.4, cy - 0.4, cx + 0.4, cy + 0.4)
            inflated = gm_dyn.inflate(radius_m=0.25)

            # replan periodically (simple strategy)
            if step % 60 == 0:
                waypoints = replan_if_needed(pose[:2])
                wp_idx = 0

        # Advance waypoint index if close
        while wp_idx < len(waypoints) - 1 and np.linalg.norm(waypoints[wp_idx] - pose[:2]) < 0.25:
            wp_idx += 1

        target = waypoints[wp_idx]
        v, omega = follower.control(pose, target)
        wl, wr = follower.vomega_to_wheels(v, omega)
        v2, om2 = dd.wheel_speeds_to_body_twist(wl, wr)

        pose[0], pose[1], pose[2] = dd.integrate_pose(pose[0], pose[1], pose[2], v2, om2, dt)
        traj.append(pose.copy())

        if np.linalg.norm(pose[:2] - goal_xy) < 0.25:
            reached = True
            break

    traj = np.array(traj, dtype=float)

    # Plot map + planned path + executed trajectory
    plt.figure()
    plt.imshow(inflated, origin="lower", extent=[0, gm.size_m, 0, gm.size_m], interpolation="nearest")
    plt.plot(waypoints[:, 0], waypoints[:, 1], linewidth=2, label="Planned path (waypoints)")
    plt.plot(traj[:, 0], traj[:, 1], linewidth=2, label="Executed trajectory")
    plt.scatter([start_pose[0], goal_xy[0]], [start_pose[1], goal_xy[1]], marker="o")
    plt.title(f"Task 2: Navigation (reached={reached}, time={total_t:.1f}s, replans={replans})")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.grid(False)
    plt.legend()

    # Basic metrics
    path_length = float(np.sum(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1)))
    straight = float(np.linalg.norm(goal_xy - start_pose[:2]))

    print("\n[Task 2 Metrics]")
    print(f"Reached goal: {reached}")
    print(f"Time taken: {total_t:.2f} s")
    print(f"Executed path length: {path_length:.2f} m")
    print(f"Straight-line distance: {straight:.2f} m")
    print(f"Suboptimality ratio (len/straight): {path_length/straight:.2f}")
    return gm, inflated, waypoints, traj


def task3_ekf_localization_demo():
    # Ground-truth simulation using Task2-like motion: follow a planned path
    dd = DifferentialDrive(DiffDriveParams())
    follower = WaypointFollower(dd)
    gm = build_default_map()
    inflated = gm.inflate(radius_m=0.25)

    start_pose = np.array([0.8, 0.8, 0.0], dtype=float)
    goal_xy = np.array([9.2, 9.2], dtype=float)
    start_cell = gm.world_to_cell(start_pose[0], start_pose[1])
    goal_cell = gm.world_to_cell(goal_xy[0], goal_xy[1])
    path_cells = astar(inflated, start_cell, goal_cell)
    if path_cells is None:
        raise RuntimeError("No path found for Task 3 demo.")
    waypoints = np.array([gm.cell_to_world(i, j) for (i, j) in path_cells], dtype=float)

    # Landmarks (IDs fixed; data association is given as per spec)
    landmarks = {
        1: (1.5, 8.5),
        2: (3.8, 5.0),
        3: (6.5, 8.0),
        4: (8.5, 4.5),
        5: (9.0, 1.2),
    }

    ekfp = EKFParams()
    dt = 0.05

    # Ground-truth pose
    gt = start_pose.copy()
    gt_traj = [gt.copy()]

    # Odometry-only pose (dead reckoning)
    odom = start_pose.copy()
    od_traj = [odom.copy()]

    # EKF pose estimate
    mu = start_pose.copy()
    Sigma = np.diag([0.05**2, 0.05**2, math.radians(5.0)**2])
    ekf_traj = [mu.copy()]
    Sigmas = [Sigma.copy()]

    # Control loop
    wp_idx = 0
    for step in range(3500):
        # waypoint progression based on EKF estimate (typical closed-loop use)
        while wp_idx < len(waypoints) - 1 and np.linalg.norm(waypoints[wp_idx] - mu[:2]) < 0.25:
            wp_idx += 1
        target = waypoints[wp_idx]

        # Compute command based on estimated pose (feedback)
        v_cmd, om_cmd = follower.control(mu, target)
        u = np.array([v_cmd, om_cmd], dtype=float)

        # Ground-truth evolves with process noise on controls
        v_gt = v_cmd + np.random.randn() * ekfp.sigma_v
        om_gt = om_cmd + np.random.randn() * ekfp.sigma_omega
        gt[0], gt[1], gt[2] = dd.integrate_pose(gt[0], gt[1], gt[2], v_gt, om_gt, dt)
        gt_traj.append(gt.copy())

        # Odometry-only integrates the *commanded* control (drifts vs gt)
        odom[0], odom[1], odom[2] = dd.integrate_pose(odom[0], odom[1], odom[2], v_cmd, om_cmd, dt)
        od_traj.append(odom.copy())

        # Measurements from landmarks + EKF update
        z = sense_landmarks(gt, landmarks, max_range=6.0, ekfp=ekfp)

        # Predict
        mu, Sigma = ekf_predict(mu, Sigma, u, dt, ekfp)
        # Update
        mu, Sigma = ekf_update_landmarks(mu, Sigma, z, landmarks, ekfp)

        ekf_traj.append(mu.copy())
        Sigmas.append(Sigma.copy())

        if np.linalg.norm(gt[:2] - goal_xy) < 0.25:
            break

    gt_traj = np.array(gt_traj, dtype=float)
    od_traj = np.array(od_traj, dtype=float)
    ekf_traj = np.array(ekf_traj, dtype=float)

    # Plot trajectories
    plt.figure()
    plt.imshow(inflated, origin="lower", extent=[0, gm.size_m, 0, gm.size_m], interpolation="nearest")
    plt.plot(gt_traj[:, 0], gt_traj[:, 1], linewidth=2, label="Ground-truth")
    plt.plot(od_traj[:, 0], od_traj[:, 1], linewidth=2, label="Odometry only")
    plt.plot(ekf_traj[:, 0], ekf_traj[:, 1], linewidth=2, label="EKF localized")
    # Landmarks
    lxy = np.array(list(landmarks.values()), dtype=float)
    plt.scatter(lxy[:, 0], lxy[:, 1], marker="x")
    plt.title("Task 3: EKF Localization (drift correction vs odometry)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend()

    # Uncertainty ellipses (every ~N steps)
    plt.figure()
    plt.plot(ekf_traj[:, 0], ekf_traj[:, 1], linewidth=2)
    for k in range(0, len(Sigmas), max(1, len(Sigmas)//15)):
        S = Sigmas[k]
        ell = cov_ellipse_points(ekf_traj[k, :2], S[:2, :2], n_std=2.0)
        plt.plot(ell[:, 0], ell[:, 1], linewidth=1)
    plt.title("Task 3: EKF Pose Uncertainty Ellipses (2σ)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.axis("equal")
    plt.grid(True)

    # Metrics
    final_odom_err = float(np.linalg.norm(gt_traj[-1, :2] - od_traj[-1, :2]))
    final_ekf_err = float(np.linalg.norm(gt_traj[-1, :2] - ekf_traj[-1, :2]))
    print("\n[Task 3 Metrics]")
    print(f"Final position error (odometry): {final_odom_err:.3f} m")
    print(f"Final position error (EKF):      {final_ekf_err:.3f} m")
    return gt_traj, od_traj, ekf_traj, Sigmas, landmarks


def task3_ekf_slam_demo():
    """
    Optional EKF-SLAM demonstration using known IDs and unknown landmark positions.
    Uses same landmark IDs but state includes them and initializes on first sighting.
    """
    dd = DifferentialDrive(DiffDriveParams())
    follower = WaypointFollower(dd)
    gm = build_default_map()
    inflated = gm.inflate(radius_m=0.25)

    start_pose = np.array([0.8, 0.8, 0.0], dtype=float)
    goal_xy = np.array([9.2, 9.2], dtype=float)

    # True landmark positions (unknown to SLAM)
    true_landmarks = {
        1: (1.5, 8.5),
        2: (3.8, 5.0),
        3: (6.5, 8.0),
        4: (8.5, 4.5),
        5: (9.0, 1.2),
    }
    landmark_ids = sorted(list(true_landmarks.keys()))
    nL = len(landmark_ids)

    start_cell = gm.world_to_cell(start_pose[0], start_pose[1])
    goal_cell = gm.world_to_cell(goal_xy[0], goal_xy[1])
    path_cells = astar(inflated, start_cell, goal_cell)
    if path_cells is None:
        raise RuntimeError("No path found for Task 3 SLAM demo.")
    waypoints = np.array([gm.cell_to_world(i, j) for (i, j) in path_cells], dtype=float)

    ekfp = EKFParams()
    dt = 0.05

    # Ground-truth
    gt = start_pose.copy()
    gt_traj = [gt.copy()]

    # SLAM state
    mu = np.zeros(3 + 2*nL, dtype=float)
    mu[:3] = start_pose
    mu[3:] = np.nan  # uninitialized landmarks
    Sigma = np.eye(3 + 2*nL, dtype=float) * 0.01
    Sigma[0, 0] = Sigma[1, 1] = 0.05**2
    Sigma[2, 2] = math.radians(5.0)**2
    Sigma[3:, 3:] = np.eye(2*nL) * 50.0

    mu_hist = [mu.copy()]
    Sigma_hist = [Sigma.copy()]

    wp_idx = 0
    for step in range(3500):
        while wp_idx < len(waypoints) - 1 and np.linalg.norm(waypoints[wp_idx] - mu[:2]) < 0.25:
            wp_idx += 1
        target = waypoints[wp_idx]
        v_cmd, om_cmd = follower.control(mu[:3], target)
        u = np.array([v_cmd, om_cmd], dtype=float)

        # Ground-truth evolves with noise
        v_gt = v_cmd + np.random.randn() * ekfp.sigma_v
        om_gt = om_cmd + np.random.randn() * ekfp.sigma_omega
        gt[0], gt[1], gt[2] = dd.integrate_pose(gt[0], gt[1], gt[2], v_gt, om_gt, dt)
        gt_traj.append(gt.copy())

        # Measurements
        z = sense_landmarks(gt, true_landmarks, max_range=6.0, ekfp=ekfp)

        # SLAM predict/update
        mu, Sigma = ekf_slam_predict(mu, Sigma, u, dt, ekfp)
        mu, Sigma = ekf_slam_update(mu, Sigma, z, landmark_ids, ekfp)

        mu_hist.append(mu.copy())
        Sigma_hist.append(Sigma.copy())

        if np.linalg.norm(gt[:2] - goal_xy) < 0.25:
            break

    gt_traj = np.array(gt_traj, dtype=float)
    mu_hist = np.array(mu_hist, dtype=float)

    # Plot SLAM result
    plt.figure()
    plt.imshow(inflated, origin="lower", extent=[0, gm.size_m, 0, gm.size_m], interpolation="nearest")
    plt.plot(gt_traj[:, 0], gt_traj[:, 1], linewidth=2, label="Ground-truth")
    plt.plot(mu_hist[:, 0], mu_hist[:, 1], linewidth=2, label="EKF-SLAM pose estimate")
    # True landmarks vs estimated landmarks
    true_xy = np.array([true_landmarks[i] for i in landmark_ids], dtype=float)
    est_xy = np.array([[mu_hist[-1, 3+2*k], mu_hist[-1, 3+2*k+1]] for k in range(nL)], dtype=float)
    plt.scatter(true_xy[:, 0], true_xy[:, 1], marker="x", label="True landmarks")
    plt.scatter(est_xy[:, 0], est_xy[:, 1], marker="o", label="Estimated landmarks")
    plt.title("Task 3: EKF-SLAM (landmarks + pose)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend()

    # Print landmark table
    print("\n[Task 3 SLAM Landmark Estimates]")
    for k, lid in enumerate(landmark_ids):
        lx_t, ly_t = true_landmarks[lid]
        lx_e, ly_e = est_xy[k]
        print(f"Landmark {lid}: true=({lx_t:.2f},{ly_t:.2f})  est=({lx_e:.2f},{ly_e:.2f})")

    return gt_traj, mu_hist, Sigma_hist, landmark_ids, true_landmarks


def main():
    np.random.seed(7)

    # ---- Task 1
    task1_demo()

    # ---- Task 2 (dynamic=True adds moving obstacle + periodic replan)
    task2_plan_and_follow(dynamic=True)

    # ---- Task 3 (EKF localization)
    task3_ekf_localization_demo()

    # ---- Task 3 optional: EKF-SLAM
    task3_ekf_slam_demo()

    plt.show()


if __name__ == "__main__":
    main()
