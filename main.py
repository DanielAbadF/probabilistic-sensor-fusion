
import numpy as np
import matplotlib.pyplot as plt

from src.simulation import simulate_trajectory


dt = 0.1
steps = 300

initial_state = np.array([0.0, 0.0, 0.0])

controls = np.zeros((steps, 2))
controls[:, 0] = 1.0
controls[:, 1] = 0.3

trajectory = simulate_trajectory(
    initial_state, controls, dt
)

plt.plot(
    trajectory[:, 0],
    trajectory[:, 1],
    label="Ground truth"
)

plt.scatter(*trajectory[0, :2], label="Start")
plt.scatter(*trajectory[-1, :2], label="End")

plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("Robot trajectory")
plt.axis("equal")
plt.grid()
plt.legend()
plt.show()
