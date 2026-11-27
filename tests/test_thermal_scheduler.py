"""Unit tests for Phase 3 Thermal-Aware Test Scheduler."""

from src.config import ThermalParams, build_test_catalog
from src.data_generator import generate_synthetic_stdf
from src.thermal_scheduler import ThermalAwareScheduler


def test_single_die_scheduler_respects_safe_temp_limit():
    params = ThermalParams(t_safe_limit_c=95.0)
    scheduler = ThermalAwareScheduler(params=params)
    all_tests = [s.test_num for s in build_test_catalog()]

    steps = scheduler.schedule_single_die(all_tests)
    executed_tests = {s.test_num for s in steps if s.test_num > 0}
    assert executed_tests == set(all_tests)
    peak_temp = max(s.end_temp_c for s in steps)
    assert peak_temp <= params.t_safe_limit_c


def test_multisite_scheduler_recovers_overkill_and_staggers_high_power():
    stdf_df, gt_df = generate_synthetic_stdf(
        n_wafers=2, n_dies_per_wafer=100, seed=42, save_files=False
    )
    params = ThermalParams(t_safe_limit_c=95.0)
    scheduler = ThermalAwareScheduler(params=params, enable_multisite_stagger=True)
    comp, _ = scheduler.simulate_and_compare(stdf_df, gt_df)

    assert comp.n_dies_evaluated == 200
    assert comp.baseline_peak_temp_c > params.t_safe_limit_c
    assert comp.optimized_peak_temp_c <= params.t_safe_limit_c
    assert comp.baseline_overkill_dies > 0
    assert comp.optimized_overkill_dies == 0
    assert comp.recovered_overkill_dies == comp.baseline_overkill_dies
    assert comp.optimized_yield_pct > comp.baseline_yield_pct
