
import numpy as np
import matplotlib.pyplot as plt

from src.filters.ekf import run_ekf
from src.sensors import simulate_observations
from src.simulation import simulate_trajectory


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

# Evaluate position errors
nominal_rmse = np.sqrt(np.mean(
    np.sum(
        (nominal[:, :2] - ground_truth[:, :2])**2,
        axis=1
    )
))

ekf_rmse = np.sqrt(np.mean(
    np.sum(
        (ekf_estimates[:, :2] - ground_truth[:, :2])**2,
        axis=1
    )
))

print(f"Nominal RMSE: {nominal_rmse:.4f} m")
print(f"EKF RMSE: {ekf_rmse:.4f} m")

# Visualize trajectories
plt.figure()

plt.plot(
    nominal[:, 0], nominal[:, 1],
    "--", label="Nominal trajectory"
)

plt.plot(
    ground_truth[:, 0], ground_truth[:, 1],
    label="Ground truth"
)

plt.plot(
    ekf_estimates[:, 0], ekf_estimates[:, 1],
    label="EKF", color="green"
)

plt.scatter(
    landmarks[:, 0],
    landmarks[:, 1],
    marker="s",
    label="Landmarks"
)

for i, landmark in enumerate(landmarks):
    plt.annotate(f"L{i}", landmark)

plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("Extended Kalman Filter Localization")
plt.axis("equal")
plt.grid()
plt.legend()

# Visualize position errors
time = np.arange(len(ground_truth)) * dt

nominal_error = np.linalg.norm(
    nominal[:, :2] - ground_truth[:, :2], axis=1
)

ekf_error = np.linalg.norm(
    ekf_estimates[:, :2] - ground_truth[:, :2], axis=1
)

plt.figure()
plt.plot(time, nominal_error, label="Nominal")
plt.plot(time, ekf_error, label="EKF")

plt.xlabel("Time (s)")
plt.ylabel("Position error (m)")
plt.title("Localization error over time")
plt.grid()
plt.legend()

plt.show()
