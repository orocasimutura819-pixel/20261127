"""Phase 1: Synthetic STDF-aligned semiconductor test data generator."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    STDF_COLUMNS,
    TestSpec,
    ThermalParams,
    build_test_catalog,
    step_temperature,
)


def generate_wafer_die_grid(n_dies: int = 500) -> list[tuple[int, int, int]]:
    """Generate a symmetric circular wafer coordinate grid with exactly n_dies dies.

    Returns a list of (die_x, die_y, site_id) tuples using a 2x2 quad-site pattern.
    """
    radius = int(np.ceil(np.sqrt(n_dies / np.pi))) + 3
    candidates: list[tuple[int, int, int]] = []
    for y in range(-radius, radius + 1):
        for x in range(-radius, radius + 1):
            dist2 = x * x + y * y
            candidates.append((dist2, x, y))

    candidates.sort(key=lambda item: (item[0], abs(item[1]), abs(item[2]), item[1], item[2]))
    selected = candidates[:n_dies]
    # Order dies by raster scan and assign distinct quad-site IDs (0..3) per 4-die batch
    coords = sorted(((x, y) for _, x, y in selected), key=lambda xy: (xy[1], xy[0]))
    return [(x, y, idx % 4) for idx, (x, y) in enumerate(coords)]


def _wafer_defect_risk(
    wafer_idx: int, die_x: np.ndarray, die_y: np.ndarray, max_r: float
) -> np.ndarray:
    """Compute spatial defect probability multiplier per die for realistic wafer maps."""
    r_norm = np.sqrt(die_x**2 + die_y**2) / max(max_r, 1.0)
    # Mild edge-ring degradation present across all wafers
    risk = 1.0 + 1.4 * np.maximum(0.0, r_norm - 0.72) ** 2

    if wafer_idx == 2:
        # W02: stronger edge ring defect pattern
        risk += 2.6 * np.maximum(0.0, r_norm - 0.68) ** 2
    elif wafer_idx == 3:
        # W03: localized hotspot cluster in upper-right quadrant
        d2 = (die_x - 5.0) ** 2 + (die_y - 5.0) ** 2
        risk += 5.5 * np.exp(-d2 / 14.0)
    elif wafer_idx == 4:
        # W04: radial scratch / zone in lower-left quadrant
        d_line = np.abs(die_x - die_y + 1.0)
        in_quad = (die_x < 0) & (die_y < 0)
        risk += np.where(in_quad, 4.0 * np.exp(-(d_line**2) / 3.5), 0.0)
    elif wafer_idx == 5:
        # W05: center-off cluster
        d2 = (die_x + 4.0) ** 2 + (die_y - 3.0) ** 2
        risk += 4.2 * np.exp(-d2 / 10.0)

    return risk


def generate_synthetic_stdf(
    n_wafers: int = 5,
    n_dies_per_wafer: int = 500,
    seed: int = 42,
    thermal_params: ThermalParams = ThermalParams(),
    output_dir: Path | None = None,
    save_files: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic STDF test data and ground-truth evaluation metadata.

    Returns:
        (stdf_df, ground_truth_df)
    """
    rng = np.random.default_rng(seed)
    catalog = build_test_catalog()
    spec_by_num = {spec.test_num: spec for spec in catalog}
    die_grid = generate_wafer_die_grid(n_dies_per_wafer)
    max_r = float(max(np.sqrt(x * x + y * y) for x, y, _ in die_grid))

    stdf_records: list[dict] = []
    gt_records: list[dict] = []

    for w_idx in range(1, n_wafers + 1):
        wafer_id = f"W{w_idx:02d}"
        dx_arr = np.array([d[0] for d in die_grid], dtype=float)
        dy_arr = np.array([d[1] for d in die_grid], dtype=float)
        site_arr = np.array([d[2] for d in die_grid], dtype=int)

        spatial_risk = _wafer_defect_risk(w_idx, dx_arr, dy_arr, max_r)
        # Latent die-level physical traits
        die_leakage = rng.normal(0.0, 1.0, size=n_dies_per_wafer)
        die_speed = rng.normal(0.0, 1.0, size=n_dies_per_wafer)
        die_margin = rng.normal(0.0, 1.0, size=n_dies_per_wafer)

        # Precompute per-die true (non-thermal-drifted) measurements and pass/fail
        n_tests = len(catalog)
        true_vals = np.zeros((n_dies_per_wafer, n_tests), dtype=float)
        true_pass = np.ones((n_dies_per_wafer, n_tests), dtype=bool)

        for t_idx, spec in enumerate(catalog):
            if spec.category == "redundant" and spec.anchor_test_num is not None:
                anchor_idx = spec.anchor_test_num - 1
                anchor_spec = spec_by_num[spec.anchor_test_num]
                anchor_z = (true_vals[:, anchor_idx] - anchor_spec.nominal_mean) / anchor_spec.nominal_std
                # High correlation with anchor test (rho ~ 0.96); slight extra risk only near margin
                z = 0.96 * anchor_z + np.sqrt(1.0 - 0.96**2) * rng.normal(0.0, 1.0, size=n_dies_per_wafer)
                vals = spec.nominal_mean + z * spec.nominal_std
                # Rare independent fault (0.04%) on non-anchor failures to reflect realistic ~99.96% correlation
                rare_fault = rng.random(n_dies_per_wafer) < (spec.base_fail_prob * 0.4)
                vals = np.where(
                    rare_fault,
                    spec.high_limit + rng.uniform(0.01, 0.05, size=n_dies_per_wafer) * spec.nominal_std * 10,
                    vals,
                )
            else:
                # Non-redundant test: combine latent trait + spatial defect injection
                if "LEAK" in spec.test_name or "IDDQ" in spec.test_name or spec.category == "high_power":
                    trait = 0.45 * die_leakage + 0.25 * die_margin
                elif "PLL" in spec.test_name or "SCAN" in spec.test_name or "CLK" in spec.test_name:
                    trait = 0.45 * die_speed + 0.25 * die_margin
                else:
                    trait = 0.40 * die_margin

                vals = spec.nominal_mean + (trait + np.sqrt(1.0 - 0.25) * rng.normal(0.0, 1.0, size=n_dies_per_wafer)) * spec.nominal_std

                # Ensure nominal distribution stays safely inside limits unless defect occurs
                safe_low = spec.low_limit + 0.15 * spec.nominal_std
                safe_high = spec.high_limit - 0.15 * spec.nominal_std
                vals = np.clip(vals, safe_low, safe_high)

                # Inject true physical defects modulated by spatial wafer risk
                fail_p = np.clip(spec.base_fail_prob * spatial_risk, 0.0, 0.45)
                is_defect = rng.random(n_dies_per_wafer) < fail_p
                direction = np.where(rng.random(n_dies_per_wafer) < 0.75, 1.0, -1.0)
                if spec.category == "high_power" or "IDDQ" in spec.test_name:
                    direction = np.ones(n_dies_per_wafer)
                defect_shift = rng.uniform(1.2, 3.5, size=n_dies_per_wafer) * spec.nominal_std
                vals = np.where(
                    is_defect,
                    np.where(direction > 0, spec.high_limit + defect_shift, spec.low_limit - defect_shift),
                    vals,
                )

            true_vals[:, t_idx] = vals
            true_pass[:, t_idx] = (vals >= spec.low_limit) & (vals <= spec.high_limit)

        # Simulate sequential baseline execution (test_num 1..30) in quad-site batches
        # Group dies into multi-site touchdown batches of 4
        n_batches = int(np.ceil(n_dies_per_wafer / 4))
        for batch_idx in range(n_batches):
            start = batch_idx * 4
            end = min(start + 4, n_dies_per_wafer)
            batch_size = end - start
            temps = np.full(batch_size, thermal_params.t_ambient_c + 3.0, dtype=float)

            for t_idx, spec in enumerate(catalog):
                # In baseline lockstep multi-site testing, all active sites execute the same test
                neighbor_p = spec.power_watt if batch_size > 1 else 0.0
                for local_i in range(batch_size):
                    d_i = start + local_i
                    # Slight per-die power variation (+/- 3%)
                    p_actual = float(spec.power_watt * (1.0 + rng.normal(0.0, 0.025)))
                    p_actual = max(1.0, p_actual)
                    t_end = step_temperature(
                        temps[local_i],
                        power_watt=p_actual,
                        duration_ms=spec.test_time_ms,
                        concurrent_neighbor_power_w=neighbor_p,
                        params=thermal_params,
                    )
                    temps[local_i] = t_end

                    # Apply thermal drift if temp exceeds onset
                    drift = 0.0
                    if t_end > thermal_params.t_drift_onset_c and spec.drift_sensitivity > 0.0:
                        excess = t_end - thermal_params.t_drift_onset_c
                        drift = spec.drift_sensitivity * excess

                    obs_val = float(true_vals[d_i, t_idx] + drift)
                    obs_pass = int(spec.low_limit <= obs_val <= spec.high_limit)
                    t_pass = int(true_pass[d_i, t_idx])
                    is_overkill = int((t_pass == 1) and (obs_pass == 0))

                    die_x = int(dx_arr[d_i])
                    die_y = int(dy_arr[d_i])
                    site_id = int(site_arr[d_i])

                    stdf_records.append(
                        {
                            "wafer_id": wafer_id,
                            "die_x": die_x,
                            "die_y": die_y,
                            "site_id": site_id,
                            "test_num": spec.test_num,
                            "test_name": spec.test_name,
                            "test_time_ms": float(spec.test_time_ms),
                            "power_watt": round(p_actual, 3),
                            "temp_celsius": round(t_end, 3),
                            "measured_val": round(obs_val, 5),
                            "low_limit": float(spec.low_limit),
                            "high_limit": float(spec.high_limit),
                            "pass_fail": obs_pass,
                        }
                    )
                    gt_records.append(
                        {
                            "wafer_id": wafer_id,
                            "die_x": die_x,
                            "die_y": die_y,
                            "site_id": site_id,
                            "test_num": spec.test_num,
                            "true_measured_val": round(float(true_vals[d_i, t_idx]), 5),
                            "true_pass_fail": t_pass,
                            "is_overkill": is_overkill,
                            "batch_id": f"{wafer_id}_B{batch_idx:03d}",
                        }
                    )

    stdf_df = pd.DataFrame(stdf_records, columns=STDF_COLUMNS)
    gt_df = pd.DataFrame(gt_records)

    if save_files:
        out = output_dir or DATA_DIR
        out.mkdir(parents=True, exist_ok=True)
        stdf_df.to_parquet(out / "stdf_simulated.parquet", index=False)
        stdf_df.to_csv(out / "stdf_simulated.csv", index=False)
        gt_df.to_parquet(out / "stdf_ground_truth.parquet", index=False)

    return stdf_df, gt_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic STDF test dataset.")
    parser.add_argument("--wafers", type=int, default=5)
    parser.add_argument("--dies", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stdf_df, gt_df = generate_synthetic_stdf(
        n_wafers=args.wafers,
        n_dies_per_wafer=args.dies,
        seed=args.seed,
        save_files=True,
    )
    total_dies = stdf_df[["wafer_id", "die_x", "die_y"]].drop_duplicates().shape[0]
    overkill_dies = (
        gt_df.groupby(["wafer_id", "die_x", "die_y"])["is_overkill"].max().sum()
    )
    print(f"Generated {len(stdf_df):,} rows across {total_dies:,} dies.")
    print(f"Max baseline temp: {stdf_df['temp_celsius'].max():.2f} C")
    print(f"Baseline thermal Over-kill dies: {int(overkill_dies)}")


if __name__ == "__main__":
    main()
