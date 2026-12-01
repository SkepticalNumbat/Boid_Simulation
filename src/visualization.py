import os
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import numpy as np

from .flock import VectorizedFlock


def plot_flock_quorum_metrics(flock: VectorizedFlock, save_path: str | None = None) -> None:
    steps = np.arange(len(flock.history["commitment_rate"]))
    mean_n = np.array(flock.history["mean_committed_neighbors"])
    max_n = np.array(flock.history["max_committed_neighbors"])
    comm_rate = np.array(flock.history["commitment_rate"])
    pol = np.array(flock.history["polarization"])
    threshold = flock.params["quorum_T"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8.8, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]}
    )

    ax_top.plot(steps, mean_n, color="tab:blue", lw=2.0, label="Mean committed neighbors ($\bar{n}$)")
    ax_top.plot(
        steps,
        max_n,
        color="tab:cyan",
        lw=1.3,
        linestyle="-.",
        alpha=0.85,
        label="Max committed neighbors ($n_{\max}$)",
    )
    ax_top.axhline(
        threshold,
        color="tab:red",
        linestyle="--",
        lw=1.8,
        label=f"Quorum threshold ($T = {threshold}$)",
    )
    ax_top.fill_between(
        steps,
        mean_n,
        threshold,
        where=(mean_n >= threshold),
        color="tab:orange",
        alpha=0.25,
        interpolate=True,
        label="Mean above threshold ($\bar{n} \ge T$)",
    )
    ax_top.set_ylabel("Committed neighbors")
    ax_top.set_title(f"Quorum Neighbors & Commitment Rate (N={flock.n})")
    ax_top.grid(True, linestyle=":", alpha=0.5)
    ax_top.legend(loc="upper left", fontsize=8.5)

    ax_bot.plot(steps, comm_rate, color="tab:orange", lw=2.2, label="Commitment rate")
    ax_bot.plot(steps, pol, color="tab:green", lw=1.6, alpha=0.85, label="Polarization")
    ax_bot.fill_between(steps, 0.0, comm_rate, color="tab:orange", alpha=0.16)
    ax_bot.set_ylim(-0.05, 1.08)
    ax_bot.set_xlabel("Simulation step (t)")
    ax_bot.set_ylabel("Fraction / Level [0, 1]")
    ax_bot.grid(True, linestyle=":", alpha=0.5)
    ax_bot.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        plt.savefig(save_path, dpi=150)

    plt.show()


def animate_vectorized_flock_quorum(
    flock: VectorizedFlock,
    save_path: str | None = None,
    total_frames: int = 240,
    steps_per_frame: int = 1,
    dt: float = 0.15,
    fps: int = 20,
    show_live: bool = True,
):
    fig, (ax_sim, ax_metrics) = plt.subplots(
        1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.05]}
    )

    ax_sim.set_xlim(0, flock.width)
    ax_sim.set_ylim(0, flock.height)
    ax_sim.set_aspect("equal")
    ax_sim.set_title(f"Flock Dynamics (N={flock.n}, T={flock.params['quorum_T']})")
    ax_sim.set_xlabel("X")
    ax_sim.set_ylabel("Y")

    for obs_pos, obs_radius in flock.obstacles:
        circle = plt.Circle(obs_pos, obs_radius, color="tomato", alpha=0.35)
        ax_sim.add_patch(circle)

    colors = np.where(flock.committed, "tab:orange", "tab:blue")
    scatter = ax_sim.scatter(flock.pos[:, 0], flock.pos[:, 1], c=colors, s=75, zorder=3)
    quiver = ax_sim.quiver(
        flock.pos[:, 0],
        flock.pos[:, 1],
        flock.vel[:, 0],
        flock.vel[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1.5,
        color="black",
        width=0.006,
        zorder=4,
    )
    status_text = ax_sim.text(
        0.02, 0.96, "", transform=ax_sim.transAxes, verticalalignment="top", fontsize=9
    )

    threshold = flock.params["quorum_T"]
    ax_metrics.set_xlim(0, total_frames)
    ax_metrics.set_ylim(-0.05, 1.08)
    ax_metrics.set_title("Commitment Rate & Mean Committed Neighbors")
    ax_metrics.set_xlabel("Frame")
    ax_metrics.set_ylabel("Commitment rate [0, 1]")
    ax_metrics.grid(True, linestyle="--", alpha=0.4)

    (line_rate,) = ax_metrics.plot(
        [], [], color="tab:orange", lw=2.2, label="Commitment rate (fraction)"
    )

    ax_neighbors = ax_metrics.twinx()
    ax_neighbors.set_ylabel("Mean committed neighbors (n_bar)")
    ax_neighbors.grid(False)

    (line_mean_n,) = ax_neighbors.plot(
        [], [], color="tab:blue", lw=2.0, label="Mean committed neighbors (n_bar)"
    )
    line_thresh = ax_neighbors.axhline(
        threshold,
        color="tab:red",
        linestyle="--",
        lw=1.6,
        label=f"Quorum threshold (T = {threshold})",
    )

    current_max_n = max(float(threshold) + 1.0, 2.0)
    ax_neighbors.set_ylim(-0.2, current_max_n)

    handles = [line_rate, line_mean_n, line_thresh]
    ax_metrics.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=8.2)

    frames_hist: list[int] = []
    rate_hist: list[float] = []
    mean_n_hist: list[float] = []

    def update_frame(frame_idx: int):
        nonlocal current_max_n

        for _ in range(steps_per_frame):
            if frame_idx == 70:
                flock.trigger_directional_cue(new_angle_rad=-np.pi / 4, informed_fraction=0.15)
            if frame_idx == 160:
                flock.apply_disruption(
                    epicenter=(flock.width * 0.5, flock.height * 0.5),
                    blast_radius=130.0,
                )
            flock.update(dt=dt, record=True)

        scatter.set_offsets(flock.pos)
        scatter.set_color(np.where(flock.committed, "tab:orange", "tab:blue"))
        quiver.set_offsets(flock.pos)
        quiver.set_UVC(flock.vel[:, 0], flock.vel[:, 1])

        comm_rate = (
            flock.history["commitment_rate"][-1]
            if flock.history["commitment_rate"]
            else float(np.mean(flock.committed))
        )
        mean_n = (
            flock.history["mean_committed_neighbors"][-1]
            if flock.history["mean_committed_neighbors"]
            else 0.0
        )
        n_comm = int(np.sum(flock.committed))

        status_text.set_text(
            f"Frame: {frame_idx}/{total_frames} | Committed: {n_comm}/{flock.n} | n_bar: {mean_n:.2f}"
        )

        frames_hist.append(frame_idx)
        rate_hist.append(comm_rate)
        mean_n_hist.append(mean_n)

        line_rate.set_data(frames_hist, rate_hist)
        line_mean_n.set_data(frames_hist, mean_n_hist)

        if mean_n * 1.25 > current_max_n:
            current_max_n = mean_n * 1.25
            ax_neighbors.set_ylim(-0.2, current_max_n)

        return scatter, quiver, status_text, line_rate, line_mean_n

    anim = FuncAnimation(
        fig,
        update_frame,
        frames=total_frames,
        interval=1000 / fps,
        blit=False,
        repeat=show_live,
    )

    plt.tight_layout()

    if save_path:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        if save_path.lower().endswith(".gif"):
            anim.save(save_path, writer=PillowWriter(fps=fps), dpi=110)
            print(f"GIF guardado en: {save_path}")
        elif save_path.lower().endswith(".mp4"):
            anim.save(save_path, writer=FFMpegWriter(fps=fps, bitrate=1800), dpi=150)
            print(f"MP4 guardado en: {save_path}")
        else:
            raise ValueError("La extensión de save_path debe ser .gif o .mp4")

    if show_live:
        plt.show()
    else:
        plt.close(fig)

    return anim
