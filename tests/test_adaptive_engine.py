"""Unit tests for Phase 2 Adaptive Testing Engine (Early Exit + ML Skipping)."""

import pytest

from src.adaptive_engine import AdaptiveTestingEngine
from src.data_generator import generate_synthetic_stdf


@pytest.mark.parametrize("model_type", ["lightgbm", "random_forest"])
def test_adaptive_engine_reduces_time_with_zero_escape(model_type: str):
    stdf_df, gt_df = generate_synthetic_stdf(
        n_wafers=5, n_dies_per_wafer=200, seed=42, save_files=False
    )
    train_df = stdf_df[stdf_df["wafer_id"].isin(["W01", "W02", "W03"])]
    train_gt = gt_df[gt_df["wafer_id"].isin(["W01", "W02", "W03"])]
    eval_df = stdf_df[stdf_df["wafer_id"].isin(["W04", "W05"])]
    eval_gt = gt_df[gt_df["wafer_id"].isin(["W04", "W05"])]

    engine = AdaptiveTestingEngine(
        model_type=model_type,  # type: ignore[arg-type]
        confidence_threshold=0.99,
    ).fit(train_df, train_gt)
    res = engine.evaluate(eval_df, eval_gt)

    assert len(res.redundant_tests_discovered) >= 5
    assert res.early_exit_mean_ms < res.baseline_full_mean_ms
    assert res.adaptive_ml_mean_ms < res.early_exit_mean_ms
    assert res.time_saved_vs_full_pct > 30.0
    assert res.test_escape_count == 0
    assert res.skipped_tests_per_die_mean > 2.0
