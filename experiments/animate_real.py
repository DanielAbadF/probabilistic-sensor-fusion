
import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter

from src.mrclam import load_mrclam
from src.real_data import synchronize, calibrate_noise
from src.simulation import simulate_trajectory

from src.filters.ekf import run_ekf
from src.filters.ukf import run_ukf
from src.filters.particle import run_particle_filter


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="datasets/MRCLAM_Dataset1"
    )

    parser.add_argument(
        "--robot", type=int, default=1
    )

    parser.add_argument(
        "--particles", type=int, default=2000
    )

    args = parser.parse_args()

    dt = 0.1
    calibration_duration = 300.0

    # Load and synchronize real data
    ground_truth, odometry, measurements, landmarks = (
        load_mrclam(args.dataset, args.robot)
    )

    time, states, controls, observations, _ = synchronize(
        ground_truth,
        odometry,
        measurements,
        landmarks,
        dt
    )

    split = int(round(calibration_duration / dt))

    if not 0 < split < len(states) - 1:
        parser.error("Invalid calibration interval")

    # Calibrate noise
    Q, R, _, _ = calibrate_noise(
        states[:split + 1],
        controls[:split],
        observations[:split + 1],
        landmarks,
        dt
    )

    # Evaluation interval
    eval_time = time[split:] - time[split]

    truth = states[split:]
    eval_controls = controls[split:]
    eval_observations = observations[split:].copy()

    eval_observations[0] = np.nan

    initial_state = truth[0].copy()
    initial_cov = np.zeros((3, 3))

    # Dead reckoning
    nominal = simulate_trajectory(
        initial_state,
        eval_controls,
        dt
    )

    filter_args = (
        initial_state,
        initial_cov,
        eval_controls,
        eval_observations,
        landmarks,
        dt,
        Q,
        R
    )

    print("Running EKF...", flush=True)

    ekf, _ = run_ekf(*filter_args)

    print("Running UKF...", flush=True)

    ukf, _ = run_ukf(*filter_args)

    print("Running Particle Filter...", flush=True)

    pf, _ = run_particle_filter(
        *filter_args,
        n_particles=args.particles,
        seed=456
    )

    # Trajectories and visualization styles
    trajectories = {
        "Ground truth": (truth, "tab:orange", "-"),
        "Dead reckoning": (nominal, "tab:blue", "--"),
        "EKF": (ekf, "green", "-"),
        "UKF": (ukf, "red", "--"),
        "Particle Filter": (pf, "purple", ":")
    }

    # Position errors
    errors = {
        name: np.linalg.norm(
            trajectory[:, :2] - truth[:, :2],
            axis=1
        )
        for name, (trajectory, _, _) in trajectories.items()
        if name != "Ground truth"
    }

    # Create animation figure
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 6)
    )

    title = fig.suptitle(
        "Real-world probabilistic localization",
        fontsize=15
    )

    # Use identical spatial limits
    positions = np.vstack([
        trajectory[:, :2]
        for trajectory, _, _ in trajectories.values()
    ] + [landmarks])

    lower = positions.min(axis=0) - 0.5
    upper = positions.max(axis=0) + 0.5

    for ax in axes:

        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])

        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        ax.scatter(
            landmarks[:, 0],
            landmarks[:, 1],
            color="tab:blue",
            marker="s",
            s=35,
            label="Landmarks"
        )

        ax.grid(alpha=0.2)

    axes[0].set_title("Dead reckoning")
    axes[1].set_title("Probabilistic localization")

    panels = [
        ["Ground truth", "Dead reckoning"],
        ["Ground truth", "EKF", "UKF", "Particle Filter"]
    ]

    artists = []

    for ax, names in zip(axes, panels):

        for name in names:

            trajectory, color, style = trajectories[name]

            line, = ax.plot(
                [], [],
                linestyle=style,
                color=color,
                linewidth=1.5,
                label=name
            )

            marker, = ax.plot(
                [], [],
                marker=(
                    "x" if name == "Ground truth"
                    else "o"
                ),
                linestyle="none",
                color=color,
                markersize=5
            )

            artists.append(
                (line, marker, trajectory)
            )

        ax.legend(
            loc="upper right",
            fontsize=8
        )

    # Display instantaneous errors
    nominal_text = axes[0].text(
        0.03, 0.03,
        "",
        transform=axes[0].transAxes,
        fontsize=9,
        bbox={
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "lightgray"
        }
    )

    filter_text = axes[1].text(
        0.03, 0.03,
        "",
        transform=axes[1].transAxes,
        fontsize=9,
        bbox={
            "facecolor": "white",
            "alpha": 0.9,
            "edgecolor": "lightgray"
        }
    )

    # Update animation frame
    def update(t):

        for line, marker, trajectory in artists:

            line.set_data(
                trajectory[:t + 1, 0],
                trajectory[:t + 1, 1]
            )

            marker.set_data(
                [trajectory[t, 0]],
                [trajectory[t, 1]]
            )

        title.set_text(
            f"UTIAS MR.CLAM - Robot {args.robot} | "
            f"Time: {eval_time[t]:.1f} s"
        )

        nominal_text.set_text(
            f"Position error: "
            f"{errors['Dead reckoning'][t]:.2f} m"
        )

        filter_text.set_text(
            f"EKF: {errors['EKF'][t]:.3f} m\n"
            f"UKF: {errors['UKF'][t]:.3f} m\n"
            f"PF:  {errors['Particle Filter'][t]:.3f} m"
        )

    fig.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    # Sample the entire evaluation interval
    frames = np.linspace(
        0,
        len(truth) - 1,
        150,
        dtype=int
    ).tolist()

    # Hold the last frame for one second
    frames += [len(truth) - 1] * 10

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=100,
        blit=False
    )

    # Export GIF
    output_dir = Path("results/animations")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / f"real_localization_robot{args.robot}.gif"
    )

    print("Rendering animation...", flush=True)

    animation.save(
        output_path,
        writer=PillowWriter(fps=10),
        dpi=100
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
