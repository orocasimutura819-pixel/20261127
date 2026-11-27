"""Shared configuration, STDF schema, thermal physics model, and test catalog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

STDF_COLUMNS: list[str] = [
    "wafer_id",
    "die_x",
    "die_y",
    "site_id",
    "test_num",
    "test_name",
    "test_time_ms",
    "power_watt",
    "temp_celsius",
    "measured_val",
    "low_limit",
    "high_limit",
    "pass_fail",
]


@dataclass(frozen=True)
class ThermalParams:
    """First-order RC thermal network parameters for ATE chuck + AI die."""

    t_ambient_c: float = 45.0
    r_thermal_c_per_w: float = 0.24
    tau_ms: float = 85.0
    site_coupling: float = 0.12
    t_safe_limit_c: float = 95.0
    t_drift_onset_c: float = 93.0
    cooling_idle_power_w: float = 4.0


@dataclass(frozen=True)
class TestSpec:
    """Specification for a single ATE test item in the 30-test suite."""

    test_num: int
    test_name: str
    category: Literal["critical_fast", "standard", "redundant", "high_power"]
    test_time_ms: float
    power_watt: float
    nominal_mean: float
    nominal_std: float
    low_limit: float
    high_limit: float
    base_fail_prob: float
    anchor_test_num: int | None = None
    drift_sensitivity: float = 0.0  # measured_val shift per degC above t_drift_onset_c


def build_test_catalog() -> list[TestSpec]:
    """Return the 30-test catalog designed for Adaptive & Thermal-Aware Testing."""
    return [
        # 1-5: Initial DC & basic checks (mix of critical fast and standard)
        TestSpec(1, "T01_CONTACT_OS", "critical_fast", 5.0, 6.0, 0.50, 0.06, 0.20, 0.80, 0.035),
        TestSpec(2, "T02_VDD_LEAKAGE_STBY", "standard", 16.0, 10.0, 12.0, 1.5, 5.0, 20.0, 0.008),
        TestSpec(3, "T03_EFUSE_READ_CHK", "standard", 14.0, 15.0, 1.00, 0.04, 0.80, 1.20, 0.004),
        TestSpec(4, "T04_VDD_MIN_FUNC", "standard", 24.0, 32.0, 0.72, 0.025, 0.62, 0.82, 0.012),
        TestSpec(5, "T05_IO_PULL_RESIST", "standard", 15.0, 12.0, 50.0, 2.5, 40.0, 60.0, 0.005),
        # 6: Redundant to T04
        TestSpec(6, "T06_VDD_NOM_FUNC_DUP", "redundant", 28.0, 30.0, 0.85, 0.020, 0.75, 0.95, 0.0005, anchor_test_num=4),
        # 7-12: Standard + high-fail IDDQ + SRAM MBIST + redundant SRAM tests
        TestSpec(7, "T07_CLK_GEN_FREQ", "standard", 18.0, 22.0, 2400.0, 25.0, 2300.0, 2500.0, 0.006),
        TestSpec(8, "T08_IDDQ_LEAKAGE_FAST", "critical_fast", 7.0, 11.0, 45.0, 6.0, 15.0, 72.0, 0.055),
        TestSpec(9, "T09_SRAM_MBIST_MARCH", "standard", 32.0, 40.0, 0.96, 0.015, 0.90, 1.02, 0.014),
        TestSpec(10, "T10_GPIO_DRIVE_STR", "standard", 16.0, 14.0, 8.0, 0.45, 6.2, 9.8, 0.004),
        TestSpec(11, "T11_SRAM_MBIST_CHKR", "redundant", 36.0, 38.0, 0.96, 0.014, 0.90, 1.02, 0.0004, anchor_test_num=9),
        TestSpec(12, "T12_SRAM_RETENTION", "redundant", 42.0, 26.0, 0.95, 0.016, 0.89, 1.01, 0.0004, anchor_test_num=9),
        # 13-18: Scan ATPG + critical fast stuck-at + PCIe eye margin pair
        TestSpec(13, "T13_THERMAL_DIODE_CAL", "standard", 12.0, 8.0, 0.65, 0.015, 0.58, 0.72, 0.003),
        TestSpec(14, "T14_SCAN_STUCK_AT_FAST", "critical_fast", 9.0, 28.0, 1.00, 0.03, 0.88, 1.12, 0.048),
        TestSpec(15, "T15_SCAN_TRANS_REDUND", "redundant", 38.0, 34.0, 1.00, 0.025, 0.89, 1.11, 0.0005, anchor_test_num=14),
        TestSpec(16, "T16_NOC_ROUTING_BIST", "standard", 26.0, 42.0, 100.0, 3.2, 88.0, 112.0, 0.008),
        TestSpec(17, "T17_PCIE_EYE_MARGIN_A", "standard", 30.0, 44.0, 0.42, 0.035, 0.28, 0.56, 0.010),
        TestSpec(18, "T18_PCIE_EYE_MARGIN_B", "redundant", 34.0, 43.0, 0.42, 0.032, 0.28, 0.56, 0.0004, anchor_test_num=17),
        # 19-22: Fast NPU BIST + PLL + Redundant PLL + Low-power sensor check
        TestSpec(19, "T19_NPU_BIST_QUICK", "critical_fast", 10.0, 36.0, 0.98, 0.022, 0.89, 1.07, 0.042),
        TestSpec(20, "T20_PLL_JITTER_NOM", "standard", 22.0, 25.0, 12.0, 1.4, 6.0, 18.0, 0.007),
        TestSpec(21, "T21_PLL_LOCK_REDUND", "redundant", 28.0, 24.0, 12.0, 1.3, 6.0, 18.0, 0.0003, anchor_test_num=20),
        TestSpec(22, "T22_PMU_DVFS_STEP", "standard", 20.0, 18.0, 1.10, 0.03, 0.98, 1.22, 0.005),
        # 23-28: High-power AI compute / Burn-in tests clustered consecutively in baseline!
        # Thermal drift causes measured_val to shift upward toward high_limit when T > 93 C.
        TestSpec(23, "T23_AI_GEMM_MAX_LOAD", "high_power", 52.0, 235.0, 82.0, 3.5, 65.0, 96.0, 0.006, drift_sensitivity=0.45),
        TestSpec(24, "T24_NPU_TENSOR_BURNIN", "high_power", 58.0, 265.0, 84.0, 3.2, 68.0, 97.5, 0.007, drift_sensitivity=0.50),
        TestSpec(25, "T25_HBM3_BW_STRESS", "high_power", 48.0, 215.0, 80.0, 3.0, 64.0, 94.0, 0.006, drift_sensitivity=0.45),
        TestSpec(26, "T26_ALL_CORE_FMAX_VEC", "high_power", 62.0, 285.0, 85.0, 3.2, 70.0, 98.5, 0.007, drift_sensitivity=0.56),
        TestSpec(27, "T27_FP8_SYSTOLIC_PEAK", "high_power", 55.0, 255.0, 83.0, 3.0, 68.0, 96.5, 0.006, drift_sensitivity=0.52),
        TestSpec(28, "T28_THERMAL_SOAK_VEC", "high_power", 50.0, 225.0, 81.0, 3.1, 66.0, 95.0, 0.005, drift_sensitivity=0.48),
        # 29-30: Post-stress cool-down & final trim verification
        TestSpec(29, "T29_POST_STRESS_IDDQ", "standard", 18.0, 14.0, 46.0, 5.5, 16.0, 74.0, 0.006, drift_sensitivity=0.40),
        TestSpec(30, "T30_FINAL_BIN_CHK", "standard", 14.0, 12.0, 1.00, 0.025, 0.90, 1.10, 0.003),
    ]


def step_temperature(
    current_temp_c: float,
    power_watt: float,
    duration_ms: float,
    concurrent_neighbor_power_w: float = 0.0,
    params: ThermalParams = ThermalParams(),
) -> float:
    """Compute end-of-test junction temperature using a 1st-order RC thermal model.

    T_next = T_amb + (T_curr - T_amb) * exp(-dt / tau)
             + R_th * P_eff * (1 - exp(-dt / tau))
    """
    if duration_ms <= 0:
        return current_temp_c
    decay = float(np.exp(-duration_ms / params.tau_ms))
    p_eff = power_watt + params.site_coupling * concurrent_neighbor_power_w
    steady_temp = params.t_ambient_c + params.r_thermal_c_per_w * p_eff
    return float(steady_temp + (current_temp_c - steady_temp) * decay)
