
import argparse

import numpy as np
import matplotlib.pyplot as plt

from src.filters.ekf import run_ekf
from src.filters.ukf import run_ukf
from src.filters.particle import run_particle_filter
from src.sensors import simulate_observations
from src.simulation import simulate_trajectory
from src.visualization import plot_uncertainty


parser = argparse.ArgumentParser()

parser.add_argument(
    "--dropout",
    action="store_true",
    help="Disable landmark observations from 10 to 20 seconds"
)

args = parser.parse_args()


dt = 0.1
steps = 300

initial_state = np.array([0.0, 0.0, 0.0])
initial_cov = np.zeros((3, 3))

landmarks = np.array([
    [-5, 0],
    [5, 0],
    [-5, 8],
    [5, 8],
    [0, 3]
])

controls = np.zeros((steps, 2))
controls[:, 0] = 1.0
controls[:, 1] = 0.3

process_cov = np.diag([
    0.02**2,
    0.02**2,
    0.01**2
])

observation_cov = np.diag([
    0.15**2,
    np.deg2rad(3)**2
])


# Generate trajectories
nominal = simulate_trajectory(
    initial_state, controls, dt
)

ground_truth = simulate_trajectory(
    initial_state, controls, dt,
    process_cov=process_cov, seed=42
)


# Generate sensor observations
observations = simulate_observations(
    ground_truth,
    landmarks,
    observation_cov,
    seed=123
)


# Configure sensor dropout
time = np.arange(len(ground_truth)) * dt

dropout_start = 10
dropout_end = 20

if args.dropout:
    missing = (time >= dropout_start) & (time < dropout_end)
    observations[missing] = np.nan

print("Scenario:", "Sensor dropout" if args.dropout else "Baseline")


# Extended Kalman Filter
ekf_estimates, ekf_covariances = run_ekf(
    initial_state,
    initial_cov,
    controls,
    observations,
    landmarks,
    dt,
    process_cov,
    observation_cov
)


# Unscented Kalman Filter
ukf_estimates, ukf_covariances = run_ukf(
    initial_state,
    initial_cov,
    controls,
    observations,
    landmarks,
    dt,
    process_cov,
    observation_cov
)


# Particle Filter
pf_estimates, pf_covariances, particle_history = run_particle_filter(
    initial_state,
    initial_cov,
    controls,
    observations,
    landmarks,
    dt,
    process_cov,
    observation_cov,
    n_particles=2000,
    seed=456,
    return_history=True
)


# Evaluate position errors
nominal_error = np.linalg.norm(
    nominal[:, :2] - ground_truth[:, :2], axis=1
)

ekf_error = np.linalg.norm(
    ekf_estimates[:, :2] - ground_truth[:, :2], axis=1
)

ukf_error = np.linalg.norm(
    ukf_estimates[:, :2] - ground_truth[:, :2], axis=1
)

pf_error = np.linalg.norm(
    pf_estimates[:, :2] - ground_truth[:, :2], axis=1
)


# Calculate RMSE
nominal_rmse = np.sqrt(np.mean(nominal_error**2))
ekf_rmse = np.sqrt(np.mean(ekf_error**2))
ukf_rmse = np.sqrt(np.mean(ukf_error**2))
pf_rmse = np.sqrt(np.mean(pf_error**2))

print(f"Nominal RMSE: {nominal_rmse:.4f} m")
print(f"EKF RMSE:     {ekf_rmse:.4f} m")
print(f"UKF RMSE:     {ukf_rmse:.4f} m")
print(f"PF RMSE:      {pf_rmse:.4f} m")


# Visualize trajectories
fig, ax = plt.subplots()

ax.plot(
    nominal[:, 0], nominal[:, 1],
    "--", label="Nominal trajectory",
    color="tab:blue"
)

ax.plot(
    ground_truth[:, 0], ground_truth[:, 1],
    label="Ground truth",
    color="tab:orange"
)

ax.plot(
    ekf_estimates[:, 0], ekf_estimates[:, 1],
    label="EKF", color="green"
)

ax.plot(
    ukf_estimates[:, 0], ukf_estimates[:, 1],
    "--", label="UKF", color="red"
)

ax.plot(
    pf_estimates[:, 0], pf_estimates[:, 1],
    ":", label="Particle Filter", color="purple"
)

ax.scatter(
    landmarks[:, 0],
    landmarks[:, 1],
    marker="s",
    label="Landmarks"
)

for i, landmark in enumerate(landmarks):
    ax.annotate(f"L{i}", landmark)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("Probabilistic robot localization")
ax.set_aspect("equal")
ax.grid()
ax.legend()

fig.tight_layout()


# Visualize position errors
fig, ax = plt.subplots()

ax.plot(
    time, nominal_error,
    label="Nominal", color="tab:blue"
)

ax.plot(
    time, ekf_error,
    label="EKF", color="green"
)

ax.plot(
    time, ukf_error,
    "--", label="UKF", color="red"
)

ax.plot(
    time, pf_error,
    ":", label="Particle Filter", color="purple"
)

if args.dropout:
    ax.axvspan(
        dropout_start,
        dropout_end,
        color="gray",
        alpha=0.2,
        label="Sensor dropout"
    )

ax.set_xlabel("Time (s)")
ax.set_ylabel("Position error (m)")
ax.set_title("Localization error over time")
ax.grid()
ax.legend()

fig.tight_layout()


# Visualize posterior uncertainty
plot_uncertainty(
    ground_truth,
    ekf_estimates,
    ekf_covariances,
    ukf_estimates,
    ukf_covariances,
    particle_history,
    dt
)


# Visualize position uncertainty
fig, ax = plt.subplots()

for covariances, label, color, style in [
    (ekf_covariances, "EKF", "green", "-"),
    (ukf_covariances, "UKF", "red", "--"),
    (pf_covariances, "Particle Filter", "purple", ":")
]:
    uncertainty = np.trace(
        covariances[:, :2, :2],
        axis1=1,
        axis2=2
    )

    ax.plot(
        time, uncertainty,
        style, color=color, label=label
    )

if args.dropout:
    ax.axvspan(
        dropout_start,
        dropout_end,
        color="gray",
        alpha=0.2,
        label="Sensor dropout"
    )

ax.set_xlabel("Time (s)")
ax.set_ylabel("Position variance (m²)")
ax.set_title("Evolution of position uncertainty")
ax.grid()
ax.legend()

fig.tight_layout()

plt.show()
