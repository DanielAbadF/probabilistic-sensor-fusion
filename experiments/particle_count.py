
import argparse
from time import perf_counter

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


def evaluate(
    run_filter, filter_args,
    ground_truth, early_steps, **kwargs
):
    start = perf_counter()

    estimates, _ = run_filter(
        *filter_args, **kwargs
    )

    elapsed = perf_counter() - start

    early_rmse = position_rmse(
        estimates[1:early_steps + 1],
        ground_truth[1:early_steps + 1]
    )

    global_rmse = position_rmse(
        estimates[1:],
        ground_truth[1:]
    )

    return early_rmse, global_rmse, elapsed


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials", type=int, default=10
    )

    args = parser.parse_args()

    if args.trials < 2:
        parser.error("At least two trials are required")

    dt = 0.1
    steps = 300

    early_steps = int(2 / dt)

    true_initial_state = np.zeros(3)

    initial_std = np.array([
        2.0,
        2.0,
        np.deg2rad(30)
    ])

    initial_cov = np.diag(initial_std**2)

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

    particle_counts = np.array([
        500, 1000, 2000, 5000, 10000
    ])

    results = np.zeros((
        len(particle_counts),
        args.trials,
        3
    ))

    references = np.zeros((
        2, args.trials, 3
    ))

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

        initial_state = (
            true_initial_state
            + initial_std * rng.standard_normal(3)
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

        # Gaussian filter references
        for j, run_filter in enumerate([
            run_ekf, run_ukf
        ]):
            references[j, trial] = evaluate(
                run_filter,
                filter_args,
                ground_truth,
                early_steps
            )

        # Particle Filter configurations
        for i, count in enumerate(particle_counts):

            results[i, trial] = evaluate(
                run_particle_filter,
                filter_args,
                ground_truth,
                early_steps,
                n_particles=int(count),
                seed=456 + trial
            )

        print(
            f"Completed trial {trial + 1}/{args.trials}",
            flush=True
        )

    # Statistical evaluation
    means = results[:, :, :2].mean(axis=1)

    stds = results[:, :, :2].std(
        axis=1, ddof=1
    )

    runtimes = np.median(
        results[:, :, 2], axis=1
    )

    ref_means = references[:, :, :2].mean(axis=1)

    ref_times = np.median(
        references[:, :, 2], axis=1
    )

    print("\nParticle count sensitivity")

    for i, count in enumerate(particle_counts):

        print(
            f"N = {count:5d} | "
            f"Early RMSE: {means[i, 0]:.4f} "
            f"+/- {stds[i, 0]:.4f} m | "
            f"Global RMSE: {means[i, 1]:.4f} "
            f"+/- {stds[i, 1]:.4f} m | "
            f"Median runtime: {runtimes[i]:.3f} s"
        )

    for j, name in enumerate(["EKF", "UKF"]):

        print(
            f"{name} | "
            f"Early RMSE: {ref_means[j, 0]:.4f} m | "
            f"Global RMSE: {ref_means[j, 1]:.4f} m | "
            f"Median runtime: {ref_times[j]:.3f} s"
        )

    # Visualize results
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    titles = [
        "Early error (first 2 s)",
        "Global error"
    ]

    for j, title in enumerate(titles):

        ax = axes[j]

        ax.errorbar(
            particle_counts,
            means[:, j],
            yerr=stds[:, j],
            color="purple",
            marker="o",
            capsize=4,
            label="Particle Filter"
        )

        ax.axhline(
            ref_means[0, j],
            color="green",
            label="EKF mean"
        )

        ax.axhline(
            ref_means[1, j],
            color="red",
            linestyle="--",
            label="UKF mean"
        )

        ax.set_title(title)
        ax.set_ylabel("Position RMSE (m)")

    # Computational cost
    axes[2].plot(
        particle_counts,
        runtimes,
        color="purple",
        marker="o",
        label="Particle Filter"
    )

    axes[2].axhline(
        ref_times[0],
        color="green",
        label="EKF median"
    )

    axes[2].axhline(
        ref_times[1],
        color="red",
        linestyle="--",
        label="UKF median"
    )

    axes[2].set_title("Computational cost")
    axes[2].set_ylabel("Median runtime (s)")

    for ax in axes:

        ax.set_xscale("log")

        ax.set_xticks(
            particle_counts,
            [str(n) for n in particle_counts]
        )

        ax.set_xlabel("Number of particles")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Particle count sensitivity ({args.trials} trials)"
    )

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
