
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation, PillowWriter

from src.filters.ekf import run_ekf
from src.filters.ukf import run_ukf
from src.filters.particle import (
    run_particle_filter,
    estimate_state
)

from src.motion import normalize_angle
from src.sensors import simulate_observations
from src.simulation import simulate_trajectory

from experiments.multimodal_localization import mode_probability


def main():

    dt = 0.1
    steps = 200
    reveal = 100
    n_particles = 5000

    time = np.arange(steps + 1) * dt

    # Initial hypotheses
    modes = np.array([
        [4.0, 0.0, 0.0],
        [0.0, 4.0, np.pi / 2]
    ])

    within_cov = np.diag([
        0.2**2,
        0.2**2,
        np.deg2rad(5)**2
    ])

    initial_state, between_cov = estimate_state(
        modes, np.array([0.5, 0.5])
    )

    initial_cov = within_cov + between_cov

    controls = np.tile([1.0, 0.3], (steps, 1))

    landmarks = np.array([
        [0.0, 0.0],
        [6.0, 4.0]
    ])

    process_cov = np.diag([
        0.02**2,
        0.02**2,
        0.01**2
    ])

    observation_cov = np.diag([
        0.15**2,
        np.deg2rad(3)**2
    ])

    # Reproduce the first multimodal trial
    rng = np.random.default_rng(789)

    true_mode = 0

    true_initial = rng.multivariate_normal(
        modes[true_mode], within_cov
    )

    true_initial[2] = normalize_angle(
        true_initial[2]
    )

    ground_truth = simulate_trajectory(
        true_initial,
        controls,
        dt,
        process_cov=process_cov,
        seed=42
    )

    observations = simulate_observations(
        ground_truth,
        landmarks,
        observation_cov,
        seed=123
    )

    # Hide the second landmark until t = 10 s
    observations[:reveal, 1] = np.nan

    initial_particles = np.vstack([
        rng.multivariate_normal(
            mode,
            within_cov,
            size=n_particles // 2
        )
        for mode in modes
    ])

    filter_args = (
        initial_state,
        initial_cov,
        controls,
        observations,
        landmarks,
        dt,
        process_cov,
        observation_cov
    )

    # Run filters
    print("Running EKF...", flush=True)

    ekf, _ = run_ekf(*filter_args)

    print("Running UKF...", flush=True)

    ukf, _ = run_ukf(*filter_args)

    print("Running Particle Filter...", flush=True)

    pf, _, history = run_particle_filter(
        *filter_args,
        n_particles=n_particles,
        seed=456,
        return_history=True,
        initial_particles=initial_particles
    )

    probabilities = mode_probability(
        history, ground_truth, true_mode
    )

    # Create animation figure
    fig, (ax_map, ax_prob) = plt.subplots(
        1, 2,
        figsize=(11, 5),
        gridspec_kw={
            "width_ratios": [1.3, 1]
        }
    )

    fig.suptitle(
        "Multimodal Bayesian Localization",
        fontsize=15
    )

    # Fixed spatial limits
    all_positions = np.vstack(
        [
            ground_truth[:, :2],
            ekf[:, :2],
            ukf[:, :2],
            pf[:, :2],
            landmarks
        ] + [
            particles[:, :2]
            for particles, _ in history
        ]
    )

    lower = all_positions.min(axis=0) - 0.5
    upper = all_positions.max(axis=0) + 0.5

    ax_map.set_xlim(lower[0], upper[0])
    ax_map.set_ylim(lower[1], upper[1])

    ax_map.set_aspect("equal")
    ax_map.set_xlabel("X (m)")
    ax_map.set_ylabel("Y (m)")
    ax_map.grid(alpha=0.2)

    # Particle distribution
    particle_plot = ax_map.scatter(
        [], [],
        s=6,
        color="purple",
        edgecolors="none",
        label="Particles"
    )

    # Ground truth trajectory
    truth_path, = ax_map.plot(
        [], [],
        color="tab:orange",
        linewidth=1,
        alpha=0.5
    )

    truth_marker, = ax_map.plot(
        [], [],
        marker="x",
        linestyle="none",
        color="tab:orange",
        markersize=9,
        markeredgewidth=2,
        label="Ground truth"
    )

    # Filter estimates
    ekf_marker, = ax_map.plot(
        [], [],
        marker="+",
        linestyle="none",
        color="green",
        markersize=11,
        markeredgewidth=2,
        label="EKF mean"
    )

    ukf_marker, = ax_map.plot(
        [], [],
        marker="+",
        linestyle="none",
        color="red",
        markersize=11,
        markeredgewidth=2,
        label="UKF mean"
    )

    pf_marker, = ax_map.plot(
        [], [],
        marker="+",
        linestyle="none",
        color="purple",
        markersize=11,
        markeredgewidth=2,
        label="PF mean"
    )

    # Landmarks
    ax_map.scatter(
        *landmarks[0],
        marker="s",
        color="tab:blue",
        s=60
    )

    second_landmark = ax_map.scatter(
        *landmarks[1],
        marker="s",
        facecolors="none",
        edgecolors="tab:blue",
        s=60
    )

    for i, landmark in enumerate(landmarks):

        ax_map.annotate(
            f"L{i}",
            landmark,
            xytext=(5, 5),
            textcoords="offset points"
        )

    ax_map.legend(
        loc="lower left",
        fontsize=8
    )

    map_title = ax_map.set_title("")

    # Posterior probability panel
    ax_prob.set_xlim(0, time[-1])
    ax_prob.set_ylim(-0.02, 1.05)

    ax_prob.set_xlabel("Time (s)")
    ax_prob.set_ylabel("Posterior probability mass")

    ax_prob.set_title("True localization hypothesis")

    ax_prob.axhline(
        0.5,
        color="gray",
        linestyle=":",
        label="Equal hypotheses"
    )

    ax_prob.axvline(
        time[reveal],
        color="black",
        linestyle="--",
        label="Second landmark available"
    )

    ax_prob.axvspan(
        0,
        time[reveal],
        color="gray",
        alpha=0.08
    )

    probability_line, = ax_prob.plot(
        [], [],
        color="purple",
        linewidth=2,
        label="True-mode mass"
    )

    probability_marker, = ax_prob.plot(
        [], [],
        "o",
        color="purple"
    )

    probability_text = ax_prob.text(
        0.04, 0.95,
        "",
        transform=ax_prob.transAxes,
        verticalalignment="top",
        fontsize=11
    )

    ax_prob.grid(alpha=0.2)

    ax_prob.legend(
        loc="lower right",
        fontsize=8
    )

    # Update animation frame
    def update(t):

        particles, weights = history[t]

        particle_plot.set_offsets(
            particles[:, :2]
        )

        relative_weights = (
            weights / weights.max()
        )

        particle_plot.set_sizes(
            4 + 16 * relative_weights
        )

        colors = np.tile(
            [0.5, 0.0, 0.5, 1.0],
            (len(particles), 1)
        )

        colors[:, 3] = (
            0.65 * np.sqrt(relative_weights)
        )

        particle_plot.set_facecolors(colors)

        truth_path.set_data(
            ground_truth[:t + 1, 0],
            ground_truth[:t + 1, 1]
        )

        for marker, states in [
            (truth_marker, ground_truth),
            (ekf_marker, ekf),
            (ukf_marker, ukf),
            (pf_marker, pf)
        ]:

            marker.set_data(
                [states[t, 0]],
                [states[t, 1]]
            )

        if t < reveal:

            second_landmark.set_facecolor("none")

            phase = "Ambiguous observations"

        else:

            second_landmark.set_facecolor("tab:blue")

            phase = "Disambiguation"

        map_title.set_text(
            f"{phase} | t = {time[t]:.1f} s"
        )

        probability_line.set_data(
            time[:t + 1],
            probabilities[:t + 1]
        )

        probability_marker.set_data(
            [time[t]],
            [probabilities[t]]
        )

        probability_text.set_text(
            f"True-mode mass: {probabilities[t]:.1%}"
        )

    fig.tight_layout()

    # Export animation
    output_dir = Path("results/animations")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "multimodal_localization.gif"
    )

    # Show every second simulation step
    frames = list(range(0, steps + 1, 2))

    # Hold the last frame for one second
    frames += [steps] * 10

    animation = FuncAnimation(
        fig,
        update,
        frames=frames,
        interval=100,
        blit=False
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
