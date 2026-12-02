
import numpy as np

from src.motion import motion_model, normalize_angle
from src.sensors import observation_model


def synchronize(
    ground_truth, odometry,
    measurements, landmarks, dt
):
    start = max(
        ground_truth[0, 0],
        odometry[0, 0]
    )

    end = min(
        ground_truth[-1, 0],
        odometry[-1, 0]
    )

    steps = int(np.floor((end - start) / dt))
    time = start + np.arange(steps + 1) * dt

    # Interpolate ground truth
    states = np.column_stack([
        np.interp(
            time, ground_truth[:, 0], ground_truth[:, 1]
        ),
        np.interp(
            time, ground_truth[:, 0], ground_truth[:, 2]
        ),
        normalize_angle(np.interp(
            time,
            ground_truth[:, 0],
            np.unwrap(ground_truth[:, 3])
        ))
    ])

    # Integrate piecewise constant odometry
    odo_time = odometry[:, 0]
    velocities = odometry[:, 1:3]

    integral = np.vstack([
        np.zeros(2),
        np.cumsum(
            velocities[:-1] * np.diff(odo_time)[:, None],
            axis=0
        )
    ])

    idx = np.searchsorted(
        odo_time, time, side="right"
    ) - 1

    cumulative = (
        integral[idx]
        + velocities[idx] * (time - odo_time[idx])[:, None]
    )

    controls = np.diff(cumulative, axis=0) / dt

    # Initialize missing observations
    observations = np.full(
        (len(time), len(landmarks), 2),
        np.nan
    )

    eligible = 0

    # Assign measurements to the next grid timestamp
    for timestamp, landmark_id, distance, bearing in measurements:

        if not start < timestamp <= time[-1]:
            continue

        if not np.all(np.isfinite([distance, bearing])):
            continue

        t = np.searchsorted(
            time, timestamp, side="left"
        )

        observations[t, int(landmark_id)] = [
            distance,
            normalize_angle(bearing)
        ]

        eligible += 1

    retained = np.isfinite(observations).all(axis=2).sum()

    return (
        time,
        states,
        controls,
        observations,
        eligible - retained
    )


def noise_matrix(errors):
    errors = np.asarray(errors)

    if len(errors) < 2:
        raise ValueError(
            "Not enough residuals for calibration"
        )

    return (
        errors.T @ errors / len(errors)
        + 1e-10 * np.eye(errors.shape[1])
    )


def calibrate_noise(
    states, controls,
    observations, landmarks, dt
):
    # Process residuals
    predicted = np.array([
        motion_model(state, control, dt)
        for state, control in zip(states[:-1], controls)
    ])

    process_errors = states[1:] - predicted

    process_errors[:, 2] = normalize_angle(
        process_errors[:, 2]
    )

    # Measurement residuals
    measurement_errors = []

    valid = np.isfinite(observations).all(axis=2)

    for t, i in np.argwhere(valid):

        predicted_observation = observation_model(
            states[t], landmarks[i]
        )

        error = (
            observations[t, i]
            - predicted_observation
        )

        error[1] = normalize_angle(error[1])

        measurement_errors.append(error)

    measurement_errors = np.asarray(
        measurement_errors
    )

    # Estimate noise matrices
    Q = noise_matrix(process_errors)
    R = noise_matrix(measurement_errors)

    return Q, R, process_errors, measurement_errors
