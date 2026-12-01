import numpy as np
from src import VectorizedFlock, animate_vectorized_flock_quorum


def main() -> None:
    params = {
        "r_sep": 25.0,
        "r_align": 65.0,
        "r_coh": 85.0,
        "w_sep": 35.0,
        "w_align": 1.2,
        "w_coh": 0.9,
        "w_goal": 1.6,
        "v_max": 12.0,
        "f_max": 8.0,
        "quorum_T": 2,
    }

    flock = VectorizedFlock(n_boids=60, bounds=(800.0, 600.0), params=params, seed=42)
    flock.add_obstacle(x=450.0, y=300.0, radius=40.0)

    # Warm-up inicial para estabilizar el movimiento antes de grabar
    for _ in range(30):
        flock.update(dt=0.15, record=False)

    animate_vectorized_flock_quorum(
        flock,
        save_path="assets/boids_quorum.gif",
        total_frames=240,
        steps_per_frame=1,
        dt=0.15,
        fps=20,
        show_live=False,
    )


if __name__ == "__main__":
    main()
