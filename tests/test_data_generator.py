"""Unit tests for Phase 1 synthetic STDF data generator."""

from src.config import STDF_COLUMNS, ThermalParams
from src.data_generator import generate_synthetic_stdf, generate_wafer_die_grid


def test_wafer_grid_exact_count_and_sites():
    grid = generate_wafer_die_grid(500)
    assert len(grid) == 500
    coords = {(x, y) for x, y, _ in grid}
    assert len(coords) == 500
    sites = {s for _, _, s in grid}
    assert sites == {0, 1, 2, 3}


def test_stdf_schema_and_characteristics():
    stdf_df, gt_df = generate_synthetic_stdf(
        n_wafers=2, n_dies_per_wafer=100, seed=7, save_files=False
    )
    assert list(stdf_df.columns) == STDF_COLUMNS
    assert len(stdf_df) == 2 * 100 * 30
    assert len(gt_df) == len(stdf_df)

    # Check high-power consecutive execution exceeds thermal drift onset and causes Over-kill
    assert stdf_df["temp_celsius"].max() > ThermalParams().t_safe_limit_c
    assert gt_df["is_overkill"].sum() > 0

    # Check anchor -> redundant conditional pass rate >= 99%
    piv = gt_df.pivot(index=["wafer_id", "die_x", "die_y"], columns="test_num", values="true_pass_fail")
    for anc, red in [(4, 6), (9, 11), (14, 15), (17, 18), (20, 21)]:
        cond = piv.loc[piv[anc] == 1, red].mean()
        assert cond >= 0.99
