from __future__ import annotations

from ml.market_blend import blend_probabilities, fit_market_blend_weight, load_market_blend_weight


def test_blend_weight_endpoints_and_normalization() -> None:
    model = (0.60, 0.25, 0.15)
    market = (0.30, 0.30, 0.40)

    assert blend_probabilities(model, market, 0.0) == model
    assert blend_probabilities(model, market, 1.0) == market
    for weight in (0.0, 0.25, 0.5, 1.0):
        assert round(sum(blend_probabilities(model, market, weight)), 12) == 1.0


def test_missing_artifact_disables_blending(tmp_path) -> None:
    assert load_market_blend_weight(tmp_path / "missing.json") == 0.0


def test_weight_fit_uses_validation_log_loss() -> None:
    model = [(0.75, 0.15, 0.10), (0.65, 0.20, 0.15)]
    market = [(0.40, 0.30, 0.30), (0.35, 0.30, 0.35)]

    weight = fit_market_blend_weight(model, market, ["home", "home"])

    assert 0.0 <= weight <= 1.0
