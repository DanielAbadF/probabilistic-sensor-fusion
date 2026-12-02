
import argparse

import numpy as np
import matplotlib.pyplot as plt

from src.mrclam import load_mrclam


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

    args = parser.parse_args()

    ground_truth, odometry, measurements, landmarks = (
        load_mrclam(args.dataset, args.robot)
    )

    print(f"Robot: {args.robot}")

    print(f"Ground truth shape: {ground_truth.shape}")
    print(f"Odometry shape: {odometry.shape}")
    print(f"Measurements shape: {measurements.shape}")
    print(f"Landmarks shape: {landmarks.shape}")

    print("\nGround truth samples:")
    print(ground_truth[:5])

    print("\nOdometry samples:")
    print(odometry[:5])

    print("\nMeasurement samples:")
    print(measurements[:5])

    print("\nTime intervals:")

    for name, data in [
        ("Ground truth", ground_truth),
        ("Odometry", odometry),
        ("Measurements", measurements)
    ]:
        print(
            f"{name}: "
            f"{data[0, 0]:.3f} to "
            f"{data[-1, 0]:.3f} s"
        )

    print("\nLandmark observation counts:")

    counts = np.bincount(
        measurements[:, 1].astype(int),
        minlength=len(landmarks)
    )

    for i, count in enumerate(counts):
        print(f"L{i}: {count}")

    # Ground truth trajectory and landmark map
    fig, ax = plt.subplots(figsize=(9, 6))

    ax.plot(
        ground_truth[:, 1],
        ground_truth[:, 2],
        color="tab:orange",
        linewidth=0.8,
        label="Ground truth"
    )

    ax.scatter(
        landmarks[:, 0],
        landmarks[:, 1],
        color="tab:blue",
        marker="s",
        label="Landmarks"
    )

    for i, landmark in enumerate(landmarks):
        ax.annotate(f"L{i}", landmark)

    ax.scatter(
        *ground_truth[0, 1:3],
        marker="o",
        color="green",
        label="Start"
    )

    ax.scatter(
        *ground_truth[-1, 1:3],
        marker="x",
        color="red",
        label="End"
    )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    ax.set_title(
        f"UTIAS MR.CLAM - Robot {args.robot}"
    )

    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    # Odometry and sensor measurements
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 7)
    )

    axes[0, 0].plot(
        odometry[:, 0],
        odometry[:, 1],
        linewidth=0.7
    )

    axes[0, 0].set_title("Linear velocity")
    axes[0, 0].set_ylabel("Velocity (m/s)")

    axes[0, 1].plot(
        odometry[:, 0],
        odometry[:, 2],
        linewidth=0.7
    )

    axes[0, 1].set_title("Angular velocity")
    axes[0, 1].set_ylabel("Velocity (rad/s)")

    axes[1, 0].scatter(
        measurements[:, 0],
        measurements[:, 2],
        s=2,
        alpha=0.5
    )

    axes[1, 0].set_title("Range observations")
    axes[1, 0].set_ylabel("Range (m)")

    axes[1, 1].scatter(
        measurements[:, 0],
        np.rad2deg(measurements[:, 3]),
        s=2,
        alpha=0.5
    )

    axes[1, 1].set_title("Bearing observations")
    axes[1, 1].set_ylabel("Bearing (degrees)")

    for ax in axes.flat:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
