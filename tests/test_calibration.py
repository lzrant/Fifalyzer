from __future__ import annotations

from ml.calibration import (
    calibrate_probabilities,
    calibration_error,
    confidence_from_reliability,
    fit_calibration_artifact,
)


def test_calibrated_probabilities_sum_to_one() -> None:
    artifact = fit_calibration_artifact(
        [(0.9, 0.05, 0.05), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8)],
        ["home", "draw", "away"],
    )

    probabilities = calibrate_probabilities((0.72, 0.18, 0.10), artifact)

    assert round(sum(probabilities), 12) == 1.0


def test_temperature_calibration_reduces_validation_calibration_error() -> None:
    probabilities = [
        (0.90, 0.05, 0.05),
        (0.85, 0.10, 0.05),
        (0.05, 0.90, 0.05),
        (0.10, 0.80, 0.10),
        (0.05, 0.10, 0.85),
        (0.10, 0.10, 0.80),
    ]
    labels = ["home", "draw", "draw", "draw", "away", "home"]
    artifact = fit_calibration_artifact(probabilities, labels)
    calibrated = [calibrate_probabilities(probability, artifact) for probability in probabilities]

    before = sum(calibration_error(probabilities, labels).values())
    after = sum(calibration_error(calibrated, labels).values())

    assert after < before


def test_reliability_confidence_keeps_range_and_penalizes_missing_data() -> None:
    artifact = fit_calibration_artifact(
        [(0.8, 0.1, 0.1), (0.7, 0.2, 0.1), (0.1, 0.2, 0.7)],
        ["home", "draw", "away"],
    )
    probabilities = calibrate_probabilities((0.8, 0.1, 0.1), artifact)

    complete = confidence_from_reliability(probabilities, artifact)
    missing = confidence_from_reliability(probabilities, artifact, missing_data=True)

    assert 0.25 <= missing <= 0.95
    assert missing < complete
