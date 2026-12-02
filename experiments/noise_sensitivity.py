
import argparse

import numpy as np
import matplotlib.pyplot as plt

from src.filters.ekf import run_ekf
from src.filters.ukf import run_ukf
from src.filters.particle import run_particle_filter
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

    initial_state = np.zeros(3)
    initial_cov = np.zeros((3, 3))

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

    base_observation_cov = np.diag([
        0.15**2,
        np.deg2rad(3)**2
    ])

    noise_scales = np.array([
        0.25, 0.5, 1.0, 2.0, 4.0
    ])

    methods = ["EKF", "UKF", "Particle Filter"]

    results = np.zeros((
        len(noise_scales),
        args.trials,
        len(methods)
    ))

    nominal = simulate_trajectory(
        initial_state, controls, dt
    )

    nominal_errors = np.zeros(args.trials)

    # Monte Carlo experiments
    for trial in range(args.trials):

        ground_truth = simulate_trajectory(
            initial_state,
            controls,
            dt,
            process_cov=process_cov,
            seed=42 + trial
        )

        nominal_errors[trial] = position_rmse(
            nominal, ground_truth
        )

        for i, scale in enumerate(noise_scales):

            observation_cov = (
                scale**2 * base_observation_cov
            )

            observations = simulate_observations(
                ground_truth,
                landmarks,
                observation_cov,
                seed=123 + trial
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

            ekf, _ = run_ekf(*filter_args)

            ukf, _ = run_ukf(*filter_args)

            pf, _ = run_particle_filter(
                *filter_args,
                n_particles=2000,
                seed=456 + trial
            )

            for j, estimates in enumerate([ekf, ukf, pf]):
                results[i, trial, j] = position_rmse(
                    estimates, ground_truth
                )

        print(f"Completed trial {trial + 1}/{args.trials}")

    # Statistical evaluation
    means = results.mean(axis=1)
    stds = results.std(axis=1, ddof=1)

    print("\nPosition RMSE (mean +/- standard deviation, m)")

    for i, scale in enumerate(noise_scales):
        print(f"\nNoise scale: {scale:g}x")

        for j, method in enumerate(methods):
            print(
                f"{method}: "
                f"{means[i, j]:.4f} +/- {stds[i, j]:.4f}"
            )

    # Visualize results
    fig, ax = plt.subplots(figsize=(8, 5))

    for j, (method, color, style) in enumerate(zip(
        methods,
        ["green", "red", "purple"],
        ["-", "--", ":"]
    )):
        ax.errorbar(
            noise_scales,
            means[:, j],
            yerr=stds[:, j],
            color=color,
            linestyle=style,
            marker="o",
            capsize=4,
            label=method
        )

    ax.axhline(
        nominal_errors.mean(),
        color="tab:blue",
        linestyle="--",
        label="Nominal (mean)"
    )

    ax.set_xscale("log", base=2)

    ax.set_xticks(
        noise_scales,
        [f"{s:g}x" for s in noise_scales]
    )

    ax.set_xlabel(
        "Measurement noise standard deviation multiplier"
    )

    ax.set_ylabel("Position RMSE (m)")

    ax.set_title(
        f"Measurement noise sensitivity ({args.trials} trials)"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
