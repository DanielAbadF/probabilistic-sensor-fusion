
import argparse

import numpy as np
import matplotlib.pyplot as plt

from src.filters.ekf import run_ekf
from src.filters.ukf import run_ukf
from src.filters.particle import run_particle_filter

from src.motion import normalize_angle
from src.sensors import simulate_observations
from src.simulation import simulate_trajectory


def position_rmse(estimates, ground_truth):
    errors = estimates[:, :2] - ground_truth[:, :2]

    return np.sqrt(np.mean(np.sum(errors**2, axis=1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()

    if args.trials < 2:
        parser.error("At least two trials are required")

    dt = 0.1
    steps = 300

    true_initial_state = np.zeros(3)

    landmarks = np.array([
        [-5, 0],
        [5, 0],
        [-5, 8],
        [5, 8],
        [0, 3]
    ])

    controls = np.tile([1.0, 0.3], (steps, 1))

    process_cov = np.diag([
        0.02**2,
        0.02**2,
        0.01**2
    ])

    observation_cov = np.diag([
        0.15**2,
        np.deg2rad(3)**2
    ])

    uncertainty_levels = np.array([
        0.0, 0.5, 1.0, 2.0
    ])

    methods = ["EKF", "UKF", "Particle Filter"]

    filters = [
        run_ekf,
        run_ukf,
        run_particle_filter
    ]

    early_steps = int(2 / dt)

    early_results = np.zeros((
        len(uncertainty_levels),
        args.trials,
        len(methods)
    ))

    global_results = np.zeros_like(early_results)

    # Monte Carlo experiments
    for trial in range(args.trials):

        ground_truth = simulate_trajectory(
            true_initial_state,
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

        rng = np.random.default_rng(789 + trial)

        initial_offset = rng.standard_normal(3)

        for i, sigma in enumerate(uncertainty_levels):

            initial_std = np.array([
                sigma,
                sigma,
                np.deg2rad(15 * sigma)
            ])

            initial_cov = np.diag(initial_std**2)

            initial_state = (
                true_initial_state
                + initial_std * initial_offset
            )

            initial_state[2] = normalize_angle(
                initial_state[2]
            )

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

            for j, run_filter in enumerate(filters):

                if j == 2:
                    estimates, _ = run_filter(
                        *filter_args,
                        n_particles=2000,
                        seed=456 + trial
                    )
                else:
                    estimates, _ = run_filter(*filter_args)

                early_results[i, trial, j] = position_rmse(
                    estimates[1:early_steps + 1],
                    ground_truth[1:early_steps + 1]
                )

                global_results[i, trial, j] = position_rmse(
                    estimates[1:],
                    ground_truth[1:]
                )

        print(f"Completed trial {trial + 1}/{args.trials}")

    # Statistical evaluation
    early_means = early_results.mean(axis=1)
    early_stds = early_results.std(axis=1, ddof=1)

    global_means = global_results.mean(axis=1)
    global_stds = global_results.std(axis=1, ddof=1)

    print("\nInitial state uncertainty experiment")

    for i, sigma in enumerate(uncertainty_levels):

        print(f"\nInitial position sigma: {sigma:.2f} m")

        for j, method in enumerate(methods):

            print(
                f"{method}: "
                f"Early RMSE = {early_means[i, j]:.4f} "
                f"+/- {early_stds[i, j]:.4f} m | "
                f"Global RMSE = {global_means[i, j]:.4f} "
                f"+/- {global_stds[i, j]:.4f} m"
            )

    # Visualize results
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    configurations = [
        (
            axes[0],
            early_means,
            early_stds,
            "Early localization error (first 2 s)"
        ),
        (
            axes[1],
            global_means,
            global_stds,
            "Global localization error"
        )
    ]

    colors = ["green", "red", "purple"]
    styles = ["-", "--", ":"]

    for ax, means, stds, title in configurations:

        for j, method in enumerate(methods):

            ax.errorbar(
                uncertainty_levels,
                means[:, j],
                yerr=stds[:, j],
                color=colors[j],
                linestyle=styles[j],
                marker="o",
                capsize=4,
                label=method
            )

        ax.set_xticks(uncertainty_levels)

        ax.set_xlabel(
            "Initial position standard deviation (m)"
        )

        ax.set_ylabel("Position RMSE (m)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Initial state uncertainty ({args.trials} trials)"
    )

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
