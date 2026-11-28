import numpy as np
from src.motion import motion_model, normalize_angle


def simulate_trajectory(
    initial_state, controls, dt,
    process_cov=None, seed=None
):
    rng = np.random.default_rng(seed)

    trajectory = np.zeros((len(controls) + 1, 3))
    trajectory[0] = initial_state

    for t, control in enumerate(controls):
        state = motion_model(trajectory[t], control, dt)

        if process_cov is not None:
            state += rng.multivariate_normal(
                np.zeros(3), process_cov
            )
            state[2] = normalize_angle(state[2])

        trajectory[t + 1] = state

    return trajectory