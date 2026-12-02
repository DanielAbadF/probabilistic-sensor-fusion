
import argparse
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from src.filters.ekf import predict, update
from src.information import select_informative_landmarks
from src.sensors import simulate_observations
from src.simulation import simulate_trajectory


def run_selected_ekf(
    initial_state, initial_cov, controls,
    observations, landmarks, dt,
    process_cov, observation_cov,
    budget, strategy, seed
):
    rng = np.random.default_rng(seed)

    state = initial_state.copy()
    cov = initial_cov.copy()

    estimates = np.zeros((len(controls) + 1, 3))
    estimates[0] = state

    for t, control in enumerate(controls, start=1):

        # Prediction
        state, cov = predict(
            state, cov, control, dt, process_cov
        )

        # Observation selection
        if strategy == "All":

            selected = range(len(landmarks))

        elif strategy == "Random":

            selected = rng.permutation(
                len(landmarks)
            )[:budget]

        elif strategy == "Nearest":

            distances = np.linalg.norm(
                landmarks - state[:2],
                axis=1
            )

            selected = np.argsort(distances)[:budget]

        elif strategy == "Information gain":

            selected = select_informative_landmarks(
                state,
                cov,
                landmarks,
                observation_cov,
                budget
            )

        else:
            raise ValueError("Unknown strategy")

        # Measurement update
        for i in selected:

            state, cov = update(
                state,
                cov,
                observations[t, i],
                landmarks[i],
                observation_cov
            )

        estimates[t] = state

    return estimates


def evaluate(
    filter_args, ground_truth,
    budget, strategy, seed
):
    start = perf_counter()

    estimates = run_selected_ekf(
        *filter_args,
        budget,
        strategy,
        seed
    )

    runtime = perf_counter() - start

    error = (
        estimates[1:, :2]
        - ground_truth[1:, :2]
    )

    rmse = np.sqrt(
        np.mean(np.sum(error**2, axis=1))
    )

    return rmse, runtime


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

    initial_state = np.zeros(3)
    initial_cov = np.zeros((3, 3))

    controls = np.tile(
        [1.0, 0.3], (steps, 1)
    )

    landmarks = np.array([
        [-5, 0],
        [5, 0],
        [-5, 8],
        [5, 8],
        [0, 3]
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

    budgets = np.array([1, 2, 3])

    strategies = [
        "Random",
        "Nearest",
        "Information gain"
    ]

    results = np.zeros((
        len(budgets),
        args.trials,
        len(strategies),
        2
    ))

    full = np.zeros((args.trials, 2))

    # Monte Carlo experiments
    for trial in range(args.trials):

        ground_truth = simulate_trajectory(
            initial_state,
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

        # Full observation reference
        full[trial] = evaluate(
            filter_args,
            ground_truth,
            len(landmarks),
            "All",
            900 + trial
        )

        # Limited observation strategies
        for i, budget in enumerate(budgets):

            for j, strategy in enumerate(strategies):

                results[i, trial, j] = evaluate(
                    filter_args,
                    ground_truth,
                    budget,
                    strategy,
                    900 + trial
                )

        print(
            f"Completed trial {trial + 1}/{args.trials}",
            flush=True
        )

    # Statistical evaluation
    means = results[..., 0].mean(axis=1)

    stds = results[..., 0].std(
        axis=1, ddof=1
    )

    times = np.median(
        results[..., 1], axis=1
    )

    full_mean = full[:, 0].mean()
    full_std = full[:, 0].std(ddof=1)
    full_time = np.median(full[:, 1])

    print(
        f"\nAll landmarks: "
        f"{full_mean:.4f} +/- {full_std:.4f} m | "
        f"{full_time:.3f} s"
    )

    for i, budget in enumerate(budgets):

        print(f"\nBudget: {budget} landmarks")

        for j, strategy in enumerate(strategies):

            print(
                f"{strategy}: "
                f"{means[i, j]:.4f} "
                f"+/- {stds[i, j]:.4f} m | "
                f"{times[i, j]:.3f} s"
            )

    # Visualize results
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5)
    )

    for j, strategy in enumerate(strategies):

        axes[0].errorbar(
            budgets,
            means[:, j],
            yerr=stds[:, j],
            marker="o",
            capsize=4,
            label=strategy
        )

        axes[1].plot(
            budgets,
            times[:, j],
            marker="o",
            label=strategy
        )

    axes[0].axhline(
        full_mean,
        color="gray",
        linestyle="--",
        label="All 5 landmarks"
    )

    axes[1].axhline(
        full_time,
        color="gray",
        linestyle="--",
        label="All 5 landmarks"
    )

    axes[0].set_ylabel("Position RMSE (m)")
    axes[1].set_ylabel("Median runtime (s)")

    axes[0].set_title("Localization accuracy")
    axes[1].set_title("Computational cost")

    for ax in axes:

        ax.set_xticks(budgets)

        ax.set_xlabel(
            "Landmarks selected per step"
        )

        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle(
        f"Information-based sensor selection "
        f"({args.trials} trials)"
    )

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
