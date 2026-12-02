
import argparse
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from src.mrclam import load_mrclam
from src.real_data import synchronize, calibrate_noise
from src.motion import normalize_angle
from src.simulation import simulate_trajectory

from src.filters.ekf import run_ekf
from src.filters.ukf import run_ukf
from src.filters.particle import run_particle_filter


def position_error(estimates, ground_truth):
    return np.linalg.norm(
        estimates[:, :2] - ground_truth[:, :2],
        axis=1
    )


def heading_error(estimates, ground_truth):
    return np.rad2deg(normalize_angle(
        estimates[:, 2] - ground_truth[:, 2]
    ))


def rmse(errors):
    return np.sqrt(np.mean(errors**2))


def evaluate(
    run_filter, filter_args,
    ground_truth, **kwargs
):
    start = perf_counter()

    estimates, covariances = run_filter(
        *filter_args, **kwargs
    )

    runtime = perf_counter() - start

    pos_rmse = rmse(position_error(
        estimates[1:], ground_truth[1:]
    ))

    angle_rmse = rmse(heading_error(
        estimates[1:], ground_truth[1:]
    ))

    return (
        estimates,
        covariances,
        pos_rmse,
        angle_rmse,
        runtime
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="datasets/MRCLAM_Dataset1"
    )

    parser.add_argument(
        "--robot",
        type=int,
        default=1
    )

    parser.add_argument(
        "--calibration",
        type=float,
        default=300.0
    )

    parser.add_argument(
        "--particles",
        type=int,
        default=2000
    )

    args = parser.parse_args()

    dt = 0.1

    # Load real data
    ground_truth, odometry, measurements, landmarks = (
        load_mrclam(args.dataset, args.robot)
    )

    # Synchronize data
    time, states, controls, observations, duplicates = synchronize(
        ground_truth,
        odometry,
        measurements,
        landmarks,
        dt
    )

    print(f"Robot: {args.robot}")
    print(f"Synchronized states: {len(states)}")

    valid = np.isfinite(observations).all(axis=2)

    print(f"Retained observations: {valid.sum()}")
    print(f"Overwritten observations: {duplicates}")

    print(
        f"Steps without observations: "
        f"{100 * (~valid[1:].any(axis=1)).mean():.2f}%"
    )

    # Calibration and evaluation split
    split = int(round(args.calibration / dt))

    if not 0 < split < len(states) - 1:
        parser.error("Invalid calibration interval")

    print(
        f"\nCalibration: {time[0]:.1f} "
        f"to {time[split]:.1f} s"
    )

    print(
        f"Evaluation: {time[split]:.1f} "
        f"to {time[-1]:.1f} s"
    )

    # Calibrate noise using only the calibration interval
    process_cov, observation_cov, process_errors, measurement_errors = (
        calibrate_noise(
            states[:split + 1],
            controls[:split],
            observations[:split + 1],
            landmarks,
            dt
        )
    )

    np.set_printoptions(
        precision=8,
        suppress=True
    )

    print("\nEstimated Covproc (Q):")
    print(process_cov)

    print("\nEstimated Covobs (R):")
    print(observation_cov)

    print("\nMean process residual:")
    print(process_errors.mean(axis=0))

    print("\nMean measurement residual:")
    print(measurement_errors.mean(axis=0))

    print("\nProcess noise RMS:")
    print(np.sqrt(np.diag(process_cov)))

    print("\nMeasurement noise RMS:")

    print(
        f"Range: "
        f"{np.sqrt(observation_cov[0, 0]):.4f} m"
    )

    print(
        f"Bearing: "
        f"{np.rad2deg(np.sqrt(observation_cov[1, 1])):.4f} deg"
    )

    # Extract the evaluation interval
    eval_time = time[split:] - time[split]
    eval_truth = states[split:]
    eval_controls = controls[split:]
    eval_observations = observations[split:].copy()

    # Do not reuse the calibration boundary observation
    eval_observations[0] = np.nan

    # Known initial pose for localization
    initial_state = eval_truth[0].copy()
    initial_cov = np.zeros((3, 3))

    # Dead reckoning baseline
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
        process_cov,
        observation_cov
    )

    names = [
        "EKF",
        "UKF",
        "Particle Filter"
    ]

    colors = [
        "green",
        "red",
        "purple"
    ]

    styles = [
        "-",
        "--",
        ":"
    ]

    filters = [
        run_ekf,
        run_ukf,
        run_particle_filter
    ]

    results = []

    # Evaluate filters
    for name, run_filter in zip(names, filters):

        print(f"\nRunning {name}...", flush=True)

        kwargs = {}

        if name == "Particle Filter":
            kwargs = {
                "n_particles": args.particles,
                "seed": 456
            }

        result = evaluate(
            run_filter,
            filter_args,
            eval_truth,
            **kwargs
        )

        results.append(result)

    # Report results
    nominal_position_rmse = rmse(position_error(
        nominal[1:], eval_truth[1:]
    ))

    nominal_heading_rmse = rmse(heading_error(
        nominal[1:], eval_truth[1:]
    ))

    print("\nReal-world localization results")

    print(
        f"Dead reckoning | "
        f"Position RMSE: {nominal_position_rmse:.4f} m | "
        f"Heading RMSE: {nominal_heading_rmse:.4f} deg"
    )

    for name, result in zip(names, results):

        _, _, pos_rmse, angle_rmse, runtime = result

        print(
            f"{name} | "
            f"Position RMSE: {pos_rmse:.4f} m | "
            f"Heading RMSE: {angle_rmse:.4f} deg | "
            f"Runtime: {runtime:.3f} s"
        )

    # Visualize trajectories
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 6)
    )

    for ax in axes:

        ax.plot(
            eval_truth[:, 0],
            eval_truth[:, 1],
            color="tab:orange",
            linewidth=1.5,
            label="Ground truth"
        )

        ax.scatter(
            landmarks[:, 0],
            landmarks[:, 1],
            color="tab:blue",
            marker="s",
            label="Landmarks"
        )

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)

    axes[0].plot(
        nominal[:, 0],
        nominal[:, 1],
        "--",
        color="tab:blue",
        label="Dead reckoning"
    )

    axes[0].set_title("Without landmark observations")

    for name, color, style, result in zip(
        names, colors, styles, results
    ):
        estimates = result[0]

        axes[1].plot(
            estimates[:, 0],
            estimates[:, 1],
            style,
            color=color,
            linewidth=1,
            label=name
        )

    axes[1].set_title("Probabilistic localization")

    for ax in axes:
        ax.legend()

    fig.suptitle(
        f"UTIAS MR.CLAM - Robot {args.robot}"
    )

    fig.tight_layout()

    # Visualize localization errors
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7),
        sharex=True
    )

    axes[0].plot(
        eval_time,
        position_error(nominal, eval_truth),
        color="tab:blue",
        label="Dead reckoning"
    )

    axes[1].plot(
        eval_time,
        np.abs(heading_error(nominal, eval_truth)),
        color="tab:blue",
        label="Dead reckoning"
    )

    for name, color, style, result in zip(
        names, colors, styles, results
    ):
        estimates = result[0]

        axes[0].plot(
            eval_time,
            position_error(estimates, eval_truth),
            style,
            color=color,
            label=name
        )

        axes[1].plot(
            eval_time,
            np.abs(heading_error(estimates, eval_truth)),
            style,
            color=color,
            label=name
        )

    axes[0].set_title("Position error")
    axes[0].set_ylabel("Error (m)")

    axes[1].set_title("Heading error")
    axes[1].set_ylabel("Error (degrees)")
    axes[1].set_xlabel("Evaluation time (s)")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()

    # Compare RMSE
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4)
    )

    labels = ["Dead reckoning"] + names
    bar_colors = ["tab:blue"] + colors

    position_values = [
        nominal_position_rmse
    ] + [result[2] for result in results]

    heading_values = [
        nominal_heading_rmse
    ] + [result[3] for result in results]

    for ax, values, title, ylabel in [
        (
            axes[0],
            position_values,
            "Position accuracy",
            "RMSE (m)"
        ),
        (
            axes[1],
            heading_values,
            "Heading accuracy",
            "RMSE (degrees)"
        )
    ]:
        bars = ax.bar(
            labels,
            values,
            color=bar_colors
        )

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=15)
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Real-world localization benchmark")
    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
