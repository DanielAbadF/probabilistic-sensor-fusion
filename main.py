import numpy as np
import matplotlib.pyplot as plt

from src.simulation import simulate_trajectory


dt = 0.1
steps = 300

initial_state = np.array([0.0, 0.0, 0.0])

controls = np.zeros((steps, 2))
controls[:, 0] = 1.0
controls[:, 1] = 0.3

process_cov = np.diag([
    0.02**2,
    0.02**2,
    0.01**2
])

nominal = simulate_trajectory(
    initial_state, controls, dt
)

ground_truth = simulate_trajectory(
    initial_state, controls, dt,
    process_cov=process_cov, seed=42
)

plt.plot(
    nominal[:, 0], nominal[:, 1],
    "--", label="Nominal trajectory"
)

plt.plot(
    ground_truth[:, 0], ground_truth[:, 1],
    label="Ground truth"
)

plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("Robot trajectory with process noise")
plt.axis("equal")
plt.grid()
plt.legend()
plt.show()