import numpy as np


def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def motion_model(state, control, dt):
    x, y, theta = state
    v, omega = control

    return np.array([
        x + v * dt * np.cos(theta),
        y + v * dt * np.sin(theta),
        normalize_angle(theta + omega * dt)
    ])

def motion_jacobian(state, control, dt):
    _, _, theta = state
    v, _ = control

    return np.array([
        [1, 0, -v * dt * np.sin(theta)],
        [0, 1,  v * dt * np.cos(theta)],
        [0, 0, 1]
    ])