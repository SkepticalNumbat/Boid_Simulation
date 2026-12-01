import numpy as np


def limit_rows(vectors: np.ndarray, max_norm: float) -> np.ndarray:
    """Limita la norma euclidiana de cada fila (vector 2D) en un arreglo (N, 2)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(norms, 1e-12))
    return vectors * scale


class VectorizedFlock:
    """Parvada vectorizada con reglas locales de Reynolds y decisión por umbral de quórum."""

    def __init__(self, n_boids: int, bounds: tuple[float, float], params: dict, seed: int = 42):
        self.n = n_boids
        self.width, self.height = bounds
        self.params = params
        self.rng = np.random.default_rng(seed)

        self.obstacles: list[tuple[np.ndarray, float]] = []
        self.goal_direction: np.ndarray | None = None

        # Heterogeneidad individual (±10% en pesos) para movimiento orgánico
        self.w_sep = params["w_sep"] * self.rng.normal(1.0, 0.1, size=(n_boids, 1))
        self.w_align = params["w_align"] * self.rng.normal(1.0, 0.1, size=(n_boids, 1))
        self.w_coh = params["w_coh"] * self.rng.normal(1.0, 0.1, size=(n_boids, 1))

        self.committed = np.zeros(n_boids, dtype=bool)
        self.pos, self.vel = self._init_organic_state()

        self.history = {
            "mean_committed_neighbors": [],
            "max_committed_neighbors": [],
            "commitment_rate": [],
            "polarization": [],
        }

    def _init_organic_state(self) -> tuple[np.ndarray, np.ndarray]:
        center = np.array([self.width * 0.25, self.height * 0.5])
        pos = self.rng.normal(loc=center, scale=35.0, size=(self.n, 2))

        theta_base = 0.0
        angles = theta_base + self.rng.normal(loc=0.0, scale=0.35, size=self.n)
        speeds = self.rng.uniform(
            low=0.75 * self.params["v_max"],
            high=self.params["v_max"],
            size=(self.n, 1),
        )
        vel = speeds * np.column_stack((np.cos(angles), np.sin(angles)))
        return pos, vel

    def add_obstacle(self, x: float, y: float, radius: float) -> None:
        self.obstacles.append((np.array([x, y], dtype=float), radius))

    def trigger_directional_cue(self, new_angle_rad: float, informed_fraction: float = 0.15) -> None:
        self.goal_direction = np.array([np.cos(new_angle_rad), np.sin(new_angle_rad)])
        n_informed = max(1, int(self.n * informed_fraction))
        informed_idx = self.rng.choice(self.n, size=n_informed, replace=False)
        self.committed[informed_idx] = True

    def apply_disruption(self, epicenter: tuple[float, float], blast_radius: float, strength: float = 25.0) -> None:
        epi = np.array(epicenter, dtype=float)
        diff = self.pos - epi
        dist = np.linalg.norm(diff, axis=1, keepdims=True)
        mask = (dist > 1e-6) & (dist < blast_radius)
        safe_dist = np.where(dist > 1e-6, dist, 1.0)
        self.vel = np.where(mask, self.vel + (diff / safe_dist) * strength, self.vel)
        self.vel = limit_rows(self.vel, self.params["v_max"] * 1.5)

    def _compute_distance_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        diff = self.pos[:, np.newaxis, :] - self.pos[np.newaxis, :, :]
        dist = np.linalg.norm(diff, axis=2)
        return diff, dist

    def _separation(self, diff: np.ndarray, dist: np.ndarray) -> np.ndarray:
        r_sep = self.params["r_sep"]
        mask = (dist > 1e-6) & (dist < r_sep)
        inv_sq = np.where(mask, 1.0 / np.maximum(dist**2, 1e-12), 0.0)[..., np.newaxis]
        return np.sum(diff * inv_sq, axis=1)

    def _alignment(self, dist: np.ndarray) -> np.ndarray:
        r_align = self.params["r_align"]
        mask = (dist > 1e-6) & (dist < r_align)
        counts = np.sum(mask, axis=1, keepdims=True)
        vel_sum = mask.astype(float) @ self.vel
        avg_vel = np.where(counts > 0, vel_sum / np.maximum(counts, 1), self.vel)
        return np.where(counts > 0, avg_vel - self.vel, 0.0)

    def _cohesion(self, dist: np.ndarray) -> np.ndarray:
        r_coh = self.params["r_coh"]
        mask = (dist > 1e-6) & (dist < r_coh)
        counts = np.sum(mask, axis=1, keepdims=True)
        pos_sum = mask.astype(float) @ self.pos
        com = np.where(counts > 0, pos_sum / np.maximum(counts, 1), self.pos)
        return np.where(counts > 0, com - self.pos, 0.0)

    def _quorum_force(self, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_align = self.params["r_align"]
        neighbor_mask = (dist > 1e-6) & (dist < r_align)
        committed_neighbors = neighbor_mask @ self.committed.astype(int)

        if self.goal_direction is None:
            self.committed[:] = False
            return np.zeros((self.n, 2), dtype=float), committed_neighbors

        T = self.params["quorum_T"]
        eligible = (~self.committed) & (committed_neighbors >= T)
        if np.any(eligible):
            excess = np.maximum(committed_neighbors - T + 1, 0)
            prob_commit = 1.0 - np.exp(-0.5 * excess)
            draws = self.rng.random(self.n)
            self.committed = self.committed | (eligible & (draws < prob_commit))

        desired_vel = self.goal_direction * self.params["v_max"]
        steering = desired_vel - self.vel
        return np.where(self.committed[:, np.newaxis], steering, 0.0), committed_neighbors

    def _obstacle_force(self) -> np.ndarray:
        f_obs = np.zeros((self.n, 2), dtype=float)
        safe_base = self.params["r_sep"]
        for obs_pos, obs_radius in self.obstacles:
            diff = self.pos - obs_pos
            dist = np.linalg.norm(diff, axis=1, keepdims=True)
            safe_dist = obs_radius + safe_base
            mask = (dist > 1e-6) & (dist < safe_dist)
            safe_d = np.where(dist > 1e-6, dist, 1.0)
            mag = ((safe_dist - dist) / safe_dist) * 15.0
            f_obs += np.where(mask, (diff / safe_d) * mag, 0.0)
        return f_obs

    def get_polarization(self) -> float:
        norms = np.linalg.norm(self.vel, axis=1, keepdims=True)
        unit_vels = np.where(norms > 1e-12, self.vel / np.maximum(norms, 1e-12), 0.0)
        return float(np.linalg.norm(np.mean(unit_vels, axis=0)))

    def update(self, dt: float = 0.1, record: bool = True) -> None:
        diff, dist = self._compute_distance_matrix()

        f_sep = self._separation(diff, dist)
        f_align = self._alignment(dist)
        f_coh = self._cohesion(dist)
        f_quorum, committed_neighbors = self._quorum_force(dist)
        f_obs = self._obstacle_force()

        total_force = (
            self.w_sep * f_sep
            + self.w_align * f_align
            + self.w_coh * f_coh
            + self.params["w_goal"] * f_quorum
            + f_obs
        )
        total_force = limit_rows(total_force, self.params["f_max"])

        self.vel = limit_rows(self.vel + total_force * dt, self.params["v_max"])
        self.pos = (self.pos + self.vel * dt) % np.array([self.width, self.height])

        if record:
            self.history["mean_committed_neighbors"].append(float(np.mean(committed_neighbors)))
            self.history["max_committed_neighbors"].append(float(np.max(committed_neighbors)))
            self.history["commitment_rate"].append(float(np.mean(self.committed)))
            self.history["polarization"].append(self.get_polarization())
