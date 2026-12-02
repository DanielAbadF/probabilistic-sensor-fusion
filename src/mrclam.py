
from pathlib import Path

import numpy as np


def load_mrclam(dataset_path, robot_id=1):
    dataset_path = Path(dataset_path)

    if not 1 <= robot_id <= 5:
        raise ValueError("Robot ID must be between 1 and 5")

    # Load barcode identifiers
    barcodes = np.loadtxt(
        dataset_path / "Barcodes.dat",
        dtype=int,
        ndmin=2
    )

    # Load the known landmark map
    landmark_data = np.loadtxt(
        dataset_path / "Landmark_Groundtruth.dat",
        ndmin=2
    )

    landmark_ids = landmark_data[:, 0].astype(int)
    landmarks = landmark_data[:, 1:3]

    # Associate subject IDs with landmark indices
    subject_to_index = {
        subject: i
        for i, subject in enumerate(landmark_ids)
    }

    # Associate barcodes with landmark indices
    barcode_to_index = {
        barcode: subject_to_index[subject]
        for subject, barcode in barcodes
        if subject in subject_to_index
    }

    # Correct inconsistent landmark associations identified
    # using the calibration interval of Dataset 1, Robot 1.
    #
    # Barcode 18 corresponds to subject 17.
    # Barcode 61 corresponds to subject 11.
    #
    # Only apply the correction to the original mapping
    # in the dataset and robot verified experimentally.
    if dataset_path.name == "MRCLAM_Dataset1" and robot_id == 1:

        if (
            barcode_to_index.get(18) == subject_to_index[11]
            and barcode_to_index.get(61) == subject_to_index[17]
        ):
            barcode_to_index[18] = subject_to_index[17]
            barcode_to_index[61] = subject_to_index[11]

    # Load robot ground truth
    ground_truth = np.loadtxt(
        dataset_path / f"Robot{robot_id}_Groundtruth.dat",
        ndmin=2
    )

    # Load odometry
    odometry = np.loadtxt(
        dataset_path / f"Robot{robot_id}_Odometry.dat",
        ndmin=2
    )

    # Load range-bearing measurements
    measurements = np.loadtxt(
        dataset_path / f"Robot{robot_id}_Measurement.dat",
        ndmin=2
    )

    # Keep only measurements of static landmarks
    valid = np.isin(
        measurements[:, 1].astype(int),
        list(barcode_to_index)
    )

    measurements = measurements[valid].copy()

    # Replace barcodes with landmark indices
    measurements[:, 1] = [
        barcode_to_index[int(barcode)]
        for barcode in measurements[:, 1]
    ]

    # Sort records chronologically
    ground_truth = ground_truth[
        np.argsort(ground_truth[:, 0])
    ]

    odometry = odometry[
        np.argsort(odometry[:, 0])
    ]

    measurements = measurements[
        np.argsort(measurements[:, 0])
    ]

    # Use relative timestamps
    start_time = max(
        ground_truth[0, 0],
        odometry[0, 0]
    )

    ground_truth[:, 0] -= start_time
    odometry[:, 0] -= start_time
    measurements[:, 0] -= start_time

    return ground_truth, odometry, measurements, landmarks
