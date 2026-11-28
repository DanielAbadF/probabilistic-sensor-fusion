import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Ellipse


def plot_covariance_ellipse(ax, state, cov, color, label):
    position_cov = cov[:2, :2]

    eigenvalues, eigenvectors = np.linalg.eigh(position_cov)

    eigenvalues = np.maximum(eigenvalues, 0)

    angle = np.degrees(np.arctan2(
        eigenvectors[1, 1],
        eigenvectors[0, 1]
    ))

    width = 2 * np.sqrt(5.991 * eigenvalues[1])
    height = 2 * np.sqrt(5.991 * eigenvalues[0])

    ellipse = Ellipse(
        xy=state[:2],
        width=width,
        height=height,
        angle=angle,
        edgecolor=color,
        facecolor="none",
        linewidth=2,
        label=label
    )

    ax.add_patch(ellipse)


def plot_uncertainty(
    ground_truth,
    ekf_estimates, ekf_covariances,
    ukf_estimates, ukf_covariances,
    particle_history, dt
):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    for ax, t in zip(axes, [50, 150, 250]):

        particles, weights = particle_history[t]

        ax.scatter(
            particles[:, 0],
            particles[:, 1],
            s=2 + 15 * weights / weights.max(),
            color="purple",
            alpha=0.25,
            label="Particles"
        )

        plot_covariance_ellipse(
            ax, ekf_estimates[t],
            ekf_covariances[t],
            "green", "EKF"
        )

        plot_covariance_ellipse(
            ax, ukf_estimates[t],
            ukf_covariances[t],
            "red", "UKF"
        )

        ax.scatter(
            *ground_truth[t, :2],
            color="tab:orange",
            marker="x",
            s=80,
            label="Ground truth"
        )

        ax.set_title(f"Time: {t * dt:.1f} s")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_aspect("equal")
        ax.grid()
        ax.legend()

    fig.suptitle("Comparison of posterior uncertainty")
    fig.tight_layout()