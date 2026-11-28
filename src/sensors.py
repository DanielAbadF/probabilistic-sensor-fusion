
import numpy as np
from src.motion import normalize_angle


def observation_model(state, landmark):
    x, y, theta = state
    lx, ly = landmark

    dx = lx - x
    dy = ly - y

    distance = np.sqrt(dx**2 + dy**2)
    bearing = normalize_angle(np.arctan2(dy, dx) - theta)

    return np.array([distance, bearing])


def simulate_observations(
    trajectory, landmarks, observation_cov, seed=None
):
    rng = np.random.default_rng(seed)

    observations = np.zeros(
        (len(trajectory), len(landmarks), 2)
    )

    for t, state in enumerate(trajectory):
        for i, landmark in enumerate(landmarks):
            observation = observation_model(state, landmark)

            observation += rng.multivariate_normal(
                np.zeros(2), observation_cov
            )

            observation[1] = normalize_angle(observation[1])

            observations[t, i] = observation

    return observations
