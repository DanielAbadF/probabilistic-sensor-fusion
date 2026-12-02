
import numpy as np

from src.motion import normalize_angle


def estimate_state(particles, weights):
    state = weights @ particles

    state[2] = np.arctan2(
        weights @ np.sin(particles[:, 2]),
        weights @ np.cos(particles[:, 2])
    )

    differences = particles - state
    differences[:, 2] = normalize_angle(differences[:, 2])

    cov = (differences.T * weights) @ differences

    return state, cov


def run_particle_filter(
    initial_state, initial_cov, controls,
    observations, landmarks, dt,
    process_cov, observation_cov,
    n_particles=2000, seed=None,
    return_history=False,
    initial_particles=None
):
    rng = np.random.default_rng(seed)

    # Initialize particles
    if initial_particles is None:
        particles = rng.multivariate_normal(
            initial_state,
            initial_cov,
            size=n_particles
        )
    else:
        particles = np.array(
            initial_particles,
            dtype=float,
            copy=True
        )

        if particles.shape != (n_particles, 3):
            raise ValueError("Invalid initial particle shape")

    particles[:, 2] = normalize_angle(particles[:, 2])

    weights = np.full(n_particles, 1 / n_particles)

    # Initialize particle history
    history = []

    if return_history:
        history.append((particles.copy(), weights.copy()))

    # Initialize state estimates and covariances
    estimates = np.zeros((len(controls) + 1, 3))
    covariances = np.zeros((len(controls) + 1, 3, 3))

    estimates[0], covariances[0] = estimate_state(
        particles, weights
    )

    L = np.linalg.cholesky(observation_cov)

    for t, (v, omega) in enumerate(controls, start=1):

        # Prediction
        theta = particles[:, 2].copy()

        particles[:, 0] += v * dt * np.cos(theta)
        particles[:, 1] += v * dt * np.sin(theta)
        particles[:, 2] += omega * dt

        particles += rng.multivariate_normal(
            np.zeros(3),
            process_cov,
            size=n_particles
        )

        particles[:, 2] = normalize_angle(particles[:, 2])

        # Weighting
        log_weights = np.log(
            np.maximum(weights, np.finfo(float).tiny)
        )

        for landmark, observation in zip(
            landmarks, observations[t]
        ):
            if not np.all(np.isfinite(observation)):
                continue

            dx = landmark[0] - particles[:, 0]
            dy = landmark[1] - particles[:, 1]

            distance = np.hypot(dx, dy)
            bearing = np.arctan2(dy, dx) - particles[:, 2]

            errors = np.column_stack([
                observation[0] - distance,
                normalize_angle(observation[1] - bearing)
            ])

            whitened = np.linalg.solve(L, errors.T).T

            log_weights -= 0.5 * np.sum(
                whitened**2, axis=1
            )

        # Weight normalization
        weights = np.exp(
            log_weights - np.max(log_weights)
        )

        weights /= weights.sum()

        # State estimation
        estimates[t], covariances[t] = estimate_state(
            particles, weights
        )

        # Save posterior particle distribution
        if return_history:
            history.append((particles.copy(), weights.copy()))

        # Resampling
        ess = 1 / np.sum(weights**2)

        if ess < n_particles / 2:
            indices = rng.choice(
                n_particles,
                size=n_particles,
                p=weights
            )

            particles = particles[indices]
            weights.fill(1 / n_particles)

    if return_history:
        return estimates, covariances, history

    return estimates, covariances
