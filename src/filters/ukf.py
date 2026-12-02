
import numpy as np

from src.motion import motion_model, normalize_angle
from src.sensors import observation_model


def sigma_points(state, cov):
    n = len(state)

    eigenvalues, eigenvectors = np.linalg.eigh(
        (cov + cov.T) / 2
    )

    if np.min(eigenvalues) < -1e-10:
        raise ValueError("Invalid covariance matrix")

    eigenvalues = np.maximum(eigenvalues, 0)

    offsets = (
        eigenvectors * np.sqrt((n + 1) * eigenvalues)
    ).T

    points = np.vstack([
        state,
        state + offsets,
        state - offsets
    ])

    weights = np.full(2 * n + 1, 1 / (2 * (n + 1)))
    weights[0] = 1 / (n + 1)

    return points, weights


def unscented_transform(points, weights, angle_index):
    mean = weights @ points

    angles = points[:, angle_index]

    mean[angle_index] = np.arctan2(
        weights @ np.sin(angles),
        weights @ np.cos(angles)
    )

    differences = points - mean
    differences[:, angle_index] = normalize_angle(
        differences[:, angle_index]
    )

    cov = (differences.T * weights) @ differences

    return mean, cov, differences


def predict(state, cov, control, dt, process_cov):
    points, weights = sigma_points(state, cov)

    transformed = np.array([
        motion_model(point, control, dt)
        for point in points
    ])

    state, cov, _ = unscented_transform(
        transformed, weights, angle_index=2
    )

    cov += process_cov

    return state, cov


def update(state, cov, observation, landmark, observation_cov):
    points, weights = sigma_points(state, cov)

    transformed = np.array([
        observation_model(point, landmark)
        for point in points
    ])

    predicted_obs, S, obs_diff = unscented_transform(
        transformed, weights, angle_index=1
    )

    S += observation_cov

    state_diff = points - state
    state_diff[:, 2] = normalize_angle(state_diff[:, 2])

    cross_cov = (state_diff.T * weights) @ obs_diff

    G = np.linalg.solve(S, cross_cov.T).T

    innovation = observation - predicted_obs
    innovation[1] = normalize_angle(innovation[1])

    state = state + G @ innovation
    state[2] = normalize_angle(state[2])

    cov = cov - G @ S @ G.T
    cov = (cov + cov.T) / 2

    return state, cov


def run_ukf(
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
