
import numpy as np

from src.sensors import observation_jacobian


def gaussian_entropy(cov):
    n = len(cov)

    sign, logdet = np.linalg.slogdet(cov)

    if sign <= 0:
        raise ValueError(
            "Covariance must have positive determinant"
        )

    return 0.5 * (
        n * np.log(2 * np.pi * np.e) + logdet
    )


def expected_information_gain(cov, C, observation_cov):
    S = C @ cov @ C.T + observation_cov

    return (
        gaussian_entropy(S)
        - gaussian_entropy(observation_cov)
    )


def select_informative_landmarks(
    state, cov, landmarks,
    observation_cov, budget
):
    jacobians = [
        observation_jacobian(state, landmark)
        for landmark in landmarks
    ]

    remaining = list(range(len(landmarks)))
    selected = []

    P = cov.copy()

    for _ in range(budget):

        best = max(
            remaining,
            key=lambda i: expected_information_gain(
                P,
                jacobians[i],
                observation_cov
            )
        )

        C = jacobians[best]

        # Expected covariance after measurement
        S = C @ P @ C.T + observation_cov

        G = np.linalg.solve(S, C @ P).T

        M = np.eye(len(state)) - G @ C

        P = (
            M @ P @ M.T
            + G @ observation_cov @ G.T
        )

        selected.append(best)
        remaining.remove(best)

    return selected
