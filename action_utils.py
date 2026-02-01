import numpy as np


def manual_action(
    shoulder_pan=0.0,
    shoulder_lift=0.0,
    upperarm_roll=0.0,
    elbow_flex=0.0,
    forearm_roll=0.0,
    wrist_flex=0.0,
    wrist_roll=0.0,
    gripper=0.0,
    head_pan=0.0,
    head_tilt=0.0,
    torso_lift=0.0,
    base_x=0.0,
    base_y=0.0,
):
    return np.array([
        shoulder_pan,
        shoulder_lift,
        upperarm_roll,
        elbow_flex,
        forearm_roll,
        wrist_flex,
        wrist_roll,
        gripper,
        head_pan,
        head_tilt,
        torso_lift,
        base_x,
        base_y,
    ], dtype=np.float32)
