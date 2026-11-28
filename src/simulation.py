
import numpy as np
from src.motion import motion_model


def simulate_trajectory(initial_state, controls, dt):
    trajectory = np.zeros((len(controls) + 1, 3))
    trajectory[0] = initial_state

    for t, control in enumerate(controls):
        trajectory[t + 1] = motion_model(
            trajectory[t], control, dt
        )

    return trajectory
