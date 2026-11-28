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