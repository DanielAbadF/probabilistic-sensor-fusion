
import argparse

import numpy as np
import matplotlib.pyplot as plt

from src.filters.ekf import run_ekf
from src.filters.ukf import run_ukf
from src.filters.particle import (
    run_particle_filter,
    estimate_state
)

from src.motion import normalize_angle
from src.sensors import simulate_observations
from src.simulation import simulate_trajectory


def position_rmse(estimates, ground_truth):
    errors = estimates[:, :2] - ground_truth[:, :2]

    return np.sqrt(np.mean(np.sum(errors**2, axis=1)))


def mode_probability(history, ground_truth, true_mode):
    angle = np.pi / 2 if true_mode == 0 else -np.pi / 2

    c, s = np.cos(angle), np.sin(angle)

    rotation = np.array([
        [c, -s],
        [s, c]
    ])

    # Construct the rotationally symmetric hypothesis
    alternative = ground_truth.copy()

    alternative[:, :2] = (
        ground_truth[:, :2] @ rotation.T
    )

    alternative[:, 2] = normalize_angle(
        ground_truth[:, 2] + angle
    )

    probabilities = []

    for t, (particles, weights) in enumerate(history):

        references = np.stack([
            ground_truth[t],
            alternative[t]
        ])

        errors = (
            particles[:, None, :]
            - references[None, :, :]
        )

        errors[..., 2] = normalize_angle(
            errors[..., 2]
        )

        # Heading scale: 1 metre per radian
        scores = (
            np.sum(errors[..., :2]**2, axis=2)
            + errors[..., 2]**2
        )

        assigned_modes = np.argmin(
            scores, axis=1
        )

        probabilities.append(
            weights[assigned_modes == 0].sum()
        )

    return np.array(probabilities)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials", type=int, default=10
    )

    args = parser.parse_args()

    if args.trials < 2:
        parser.error("At least two trials are required")

    dt = 0.1
    steps = 200

    reveal = 100
    time = np.arange(steps + 1) * dt

    n_particles = 5000

    # Two equally probable initial hypotheses
    modes = np.array([
        [4.0, 0.0, 0.0],
        [0.0, 4.0, np.pi / 2]
    ])

    within_cov = np.diag([
        0.2**2,
        0.2**2,
        np.deg2rad(5)**2
    ])

    # Gaussian approximation of the mixture
    initial_state, between_cov = estimate_state(
        modes, np.array([0.5, 0.5])
    )

    initial_cov = within_cov + between_cov

    controls = np.tile(
        [1.0, 0.3], (steps, 1)
    )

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

    names = ["EKF", "UKF", "Particle Filter"]
    colors = ["green", "red", "purple"]

    results = np.zeros((args.trials, 3, 2))

    probabilities = np.zeros(
        (args.trials, steps + 1)
    )

    # Monte Carlo experiments
    for trial in range(args.trials):

        rng = np.random.default_rng(789 + trial)

        true_mode = trial % 2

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
            seed=42 + trial
        )

        observations = simulate_observations(
            ground_truth,
            landmarks,
            observation_cov,
            seed=123 + trial
        )

        # Hide the second landmark until t = 10 s
        observations[:reveal, 1] = np.nan

        # Sample the bimodal initial distribution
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

        ekf, _ = run_ekf(*filter_args)

        ukf, _ = run_ukf(*filter_args)

        pf, _, history = run_particle_filter(
            *filter_args,
            n_particles=n_particles,
            seed=456 + trial,
            return_history=True,
            initial_particles=initial_particles
        )

        # Evaluate before and after disambiguation
        for j, estimates in enumerate([ekf, ukf, pf]):

            results[trial, j, 0] = position_rmse(
                estimates[1:reveal],
                ground_truth[1:reveal]
            )

            results[trial, j, 1] = position_rmse(
                estimates[reveal:],
                ground_truth[reveal:]
            )

        probabilities[trial] = mode_probability(
            history, ground_truth, true_mode
        )

        # Keep the first trial for visualization
        if trial == 0:
            demo = ground_truth, ekf, ukf, pf, history

        print(
            f"Completed trial {trial + 1}/{args.trials}",
            flush=True
        )

    # Statistical evaluation
    means = results.mean(axis=0)
    stds = results.std(axis=0, ddof=1)

    print("\nMultimodal localization experiment")

    for j, name in enumerate(names):

        print(
            f"{name}: "
            f"Before = {means[j, 0]:.4f} "
            f"+/- {stds[j, 0]:.4f} m | "
            f"After = {means[j, 1]:.4f} "
            f"+/- {stds[j, 1]:.4f} m"
        )

    for t in [reveal - 1, reveal, steps]:

        print(
            f"True mode mass at {time[t]:.1f} s: "
            f"{probabilities[:, t].mean():.3f}"
        )

    minimum_mass = (
        probabilities[:, reveal:]
        .mean(axis=0)
        .min()
    )

    print(
        f"Minimum mean mass after reveal: "
        f"{minimum_mass:.3f}"
    )

    ground_truth, ekf, ukf, pf, history = demo

    # Visualize posterior distributions
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4)
    )

    snapshots = [
        0,
        reveal - 1,
        reveal + 20
    ]

    for ax, t in zip(axes, snapshots):

        particles, weights = history[t]

        ax.scatter(
            particles[:, 0],
            particles[:, 1],
            s=2 + 25 * weights / weights.max(),
            alpha=0.25,
            color="purple",
            label="Particles"
        )

        ax.scatter(
            *ground_truth[t, :2],
            marker="x",
            color="tab:orange",
            s=80,
            label="Ground truth"
        )

        for estimates, name, color in zip(
            [ekf, ukf, pf],
            names,
            colors
        ):
            ax.scatter(
                *estimates[t, :2],
                marker="+",
                s=100,
                color=color,
                label=name + " mean"
            )

        ax.scatter(
            *landmarks[0],
            marker="s",
            color="tab:blue",
            label="L0 (active)"
        )

        ax.scatter(
            *landmarks[1],
            marker="s",
            facecolors=(
                "tab:blue" if t >= reveal else "none"
            ),
            edgecolors="tab:blue",
            label=(
                "L1 (active)" if t >= reveal
                else "L1 (inactive)"
            )
        )

        ax.set_title(f"Time: {time[t]:.1f} s")
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(alpha=0.3)

    axes[0].legend(fontsize=8)

    fig.suptitle("Multimodal posterior (trial 1)")
    fig.tight_layout()

    # Visualize localization error
    fig, ax = plt.subplots()

    for estimates, name, color in zip(
        [ekf, ukf, pf],
        names,
        colors
    ):
        error = np.linalg.norm(
            estimates[:, :2] - ground_truth[:, :2],
            axis=1
        )

        ax.plot(
            time, error,
            color=color,
            label=name
        )

    ax.axvline(
        time[reveal],
        color="black",
        linestyle="--",
        label="Second landmark available"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position error (m)")
    ax.set_title("Localization error (trial 1)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    # Visualize probability of the true hypothesis
    fig, ax = plt.subplots()

    for p in probabilities:

        ax.plot(
            time, p,
            color="purple",
            alpha=0.15
        )

    ax.plot(
        time,
        probabilities.mean(axis=0),
        color="purple",
        label="Mean true-mode mass"
    )

    ax.axhline(
        0.5,
        color="gray",
        linestyle=":",
        label="Equal hypotheses"
    )

    ax.axvline(
        time[reveal],
        color="black",
        linestyle="--",
        label="Second landmark available"
    )

    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Posterior particle weight")

    ax.set_title(
        "Mass near true symmetry branch (approx.)"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
