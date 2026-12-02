
import numpy as np

from src.motion import (
    motion_model,
    motion_jacobian,
    normalize_angle
)

from src.sensors import (
    observation_model,
    observation_jacobian
)


def predict(state, cov, control, dt, process_cov):
    A = motion_jacobian(state, control, dt)

    state = motion_model(state, control, dt)
    cov = A @ cov @ A.T + process_cov

    return state, cov


def update(state, cov, observation, landmark, observation_cov):
    C = observation_jacobian(state, landmark)

    innovation = observation - observation_model(state, landmark)
    innovation[1] = normalize_angle(innovation[1])

    S = C @ cov @ C.T + observation_cov
    G = np.linalg.solve(S, C @ cov).T

    state = state + G @ innovation
    state[2] = normalize_angle(state[2])

    I = np.eye(len(state))
    M = I - G @ C

    cov = M @ cov @ M.T + G @ observation_cov @ G.T

    return state, cov


def run_ekf(
    initial_state, initial_cov, controls,
    observations, landmarks, dt,
    process_cov, observation_cov
):
    estimates = np.zeros((len(controls) + 1, 3))
    covariances = np.zeros((len(controls) + 1, 3, 3))

    state = initial_state.copy()
    cov = initial_cov.copy()

    estimates[0] = state
    covariances[0] = cov

    for t, control in enumerate(controls, start=1):
        state, cov = predict(
            state, cov, control, dt, process_cov
        )

        for landmark, observation in zip(landmarks, observations[t]):
            if not np.all(np.isfinite(observation)):
                continue

            state, cov = update(
                state, cov, observation,
                landmark, observation_cov
            )

        estimates[t] = state
        covariances[t] = cov

    return estimates, covariances
