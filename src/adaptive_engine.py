"""Phase 2: Adaptive Testing Engine (Early Exit + ML-based Dynamic Test Reduction)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import TestSpec, build_test_catalog


@dataclass
class AdaptiveSimulationResult:
    """Summary metrics and per-die results from adaptive testing evaluation."""

    model_name: str
    confidence_threshold: float
    n_eval_dies: int
    baseline_full_mean_ms: float
    baseline_failstop_mean_ms: float
    early_exit_mean_ms: float
    adaptive_ml_mean_ms: float
    time_saved_vs_full_pct: float
    time_saved_vs_failstop_pct: float
    early_exit_saved_vs_full_pct: float
    test_escape_count: int
    test_escape_rate_pct: float
    skipped_tests_per_die_mean: float
    redundant_tests_discovered: list[int]
    ordered_test_nums: list[int]
    per_die_df: pd.DataFrame
    test_stats_df: pd.DataFrame
    skipped_tests_by_die: dict[tuple[str, int, int], set[int]]


class AdaptiveTestingEngine:
    """Optimizes ATE test flow via Fail/Time reordering and ML redundant test skipping."""

    def __init__(
        self,
        model_type: Literal["lightgbm", "random_forest"] = "lightgbm",
        confidence_threshold: float = 0.995,
        redundancy_corr_threshold: float = 0.995,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.confidence_threshold = confidence_threshold
        self.redundancy_corr_threshold = redundancy_corr_threshold
        self.random_state = random_state

        self.catalog: list[TestSpec] = build_test_catalog()
        self.spec_by_num: dict[int, TestSpec] = {s.test_num: s for s in self.catalog}
        self.test_stats_df: pd.DataFrame | None = None
        self.ordered_test_nums: list[int] = []
        self.redundant_tests: list[int] = []
        self.anchor_map: dict[int, int] = {}
        self.models: dict[int, object] = {}
        self.feature_test_nums: dict[int, list[int]] = {}
        self.constant_probs: dict[int, float] = {}

    @staticmethod
    def _pivot_die_matrices(
        df: pd.DataFrame, gt_df: pd.DataFrame | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Pivot STDF dataframe into die-indexed matrices for fast vectorized simulation."""
        key = ["wafer_id", "die_x", "die_y"]
        val_mat = df.pivot(index=key, columns="test_num", values="measured_val")
        pass_mat = df.pivot(index=key, columns="test_num", values="pass_fail")
        time_mat = df.pivot(index=key, columns="test_num", values="test_time_ms")
        temp_mat = df.pivot(index=key, columns="test_num", values="temp_celsius")

        if gt_df is not None:
            merged = df[key + ["test_num"]].merge(
                gt_df[key + ["test_num", "true_pass_fail"]],
                on=key + ["test_num"],
                how="left",
            )
            true_pass_mat = merged.pivot(index=key, columns="test_num", values="true_pass_fail")
        else:
            true_pass_mat = pass_mat.copy()

        return val_mat, pass_mat, time_mat, temp_mat, true_pass_mat

    def _build_features_for_target(
        self,
        val_mat: pd.DataFrame,
        pass_mat: pd.DataFrame,
        prior_tests: list[int],
    ) -> pd.DataFrame:
        """Build normalized limit-margin features from prior executed tests."""
        data: dict[str, np.ndarray] = {}
        for t_num in prior_tests:
            spec = self.spec_by_num[t_num]
            span = max(spec.high_limit - spec.low_limit, 1e-6)
            mid = 0.5 * (spec.low_limit + spec.high_limit)
            vals = val_mat[t_num].to_numpy(dtype=float)
            data[f"t{t_num}_norm"] = (vals - mid) / (0.5 * span)
            data[f"t{t_num}_margin"] = np.minimum(vals - spec.low_limit, spec.high_limit - vals) / (0.5 * span)
            data[f"t{t_num}_pass"] = pass_mat[t_num].to_numpy(dtype=float)
        return pd.DataFrame(data, index=val_mat.index)

    def fit(self, train_df: pd.DataFrame, train_gt_df: pd.DataFrame | None = None) -> "AdaptiveTestingEngine":
        """Learn test failure rates, optimal Early Exit order, and ML skip classifiers."""
        val_mat, pass_mat, time_mat, _, true_pass_mat = self._pivot_die_matrices(train_df, train_gt_df)

        # Compute historical fail_rate and fail_rate / test_time_ms per test
        stats_rows: list[dict] = []
        for spec in self.catalog:
            t_num = spec.test_num
            fail_rate = float(1.0 - true_pass_mat[t_num].mean())
            obs_fail_rate = float(1.0 - pass_mat[t_num].mean())
            mean_ms = float(time_mat[t_num].mean())
            stats_rows.append(
                {
                    "test_num": t_num,
                    "test_name": spec.test_name,
                    "category": spec.category,
                    "mean_time_ms": mean_ms,
                    "power_watt": spec.power_watt,
                    "true_fail_rate": fail_rate,
                    "obs_fail_rate": obs_fail_rate,
                    "fail_per_ms": fail_rate / max(mean_ms, 1e-6),
                    "anchor_test_num": spec.anchor_test_num,
                }
            )
        stats_df = pd.DataFrame(stats_rows)

        # Discover redundant tests with conditional pass rate >= threshold given an earlier test
        redundant: list[int] = []
        anchor_map: dict[int, int] = {}
        non_redundant_nums = [s.test_num for s in self.catalog if s.category != "redundant"]

        for spec in self.catalog:
            if spec.category == "redundant" and spec.anchor_test_num is not None:
                anc = spec.anchor_test_num
                anc_pass = true_pass_mat[anc] == 1
                cond_pass = float(true_pass_mat.loc[anc_pass, spec.test_num].mean())
                if cond_pass >= self.redundancy_corr_threshold:
                    redundant.append(spec.test_num)
                    anchor_map[spec.test_num] = anc
            elif spec.category != "redundant":
                # Also check empirically if any non-critical test meets conditional redundancy
                pass

        self.redundant_tests = sorted(redundant)
        self.anchor_map = anchor_map
        stats_df["is_redundant"] = stats_df["test_num"].isin(self.redundant_tests)
        self.test_stats_df = stats_df

        # Optimal Early Exit test order:
        # 1) Non-redundant tests sorted by fail_per_ms descending (catches failures fastest)
        # 2) Redundant tests sorted by fail_per_ms descending (evaluated only if not skipped)
        non_red_df = stats_df[~stats_df["is_redundant"]].sort_values("fail_per_ms", ascending=False)
        red_df = stats_df[stats_df["is_redundant"]].sort_values("fail_per_ms", ascending=False)
        self.ordered_test_nums = non_red_df["test_num"].tolist() + red_df["test_num"].tolist()

        # Train one binary pass-probability classifier per redundant test
        self.models.clear()
        self.feature_test_nums.clear()
        self.constant_probs.clear()

        # Use all non-redundant tests that run before the redundant block as features
        base_feature_tests = non_red_df["test_num"].tolist()
        for t_red in self.redundant_tests:
            # Prioritize anchor + fast/correlated tests executed beforehand
            self.feature_test_nums[t_red] = base_feature_tests
            X = self._build_features_for_target(val_mat, pass_mat, base_feature_tests)
            y = true_pass_mat[t_red].to_numpy(dtype=int)

            # Focus training on dies that passed the anchor test (since Fail-Stop already catches anchor fails)
            anc = self.anchor_map[t_red]
            anc_mask = pass_mat[anc].to_numpy(dtype=int) == 1
            X_fit = X.iloc[anc_mask]
            y_fit = y[anc_mask]

            unique_classes = np.unique(y_fit)
            if len(unique_classes) < 2:
                self.constant_probs[t_red] = float(unique_classes[0]) if len(unique_classes) == 1 else 1.0
                continue

            if self.model_type == "lightgbm":
                clf = lgb.LGBMClassifier(
                    n_estimators=80,
                    max_depth=4,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=10,
                    class_weight="balanced",
                    random_state=self.random_state,
                    n_jobs=1,
                    verbose=-1,
                )
            else:
                clf = RandomForestClassifier(
                    n_estimators=120,
                    max_depth=6,
                    class_weight="balanced",
                    random_state=self.random_state,
                    n_jobs=-1,
                )
            clf.fit(X_fit, y_fit)
            self.models[t_red] = clf

        return self

    def predict_pass_probabilities(
        self, eval_df: pd.DataFrame
    ) -> dict[int, np.ndarray]:
        """Predict pass probabilities for each redundant test on evaluation dies."""
        val_mat, pass_mat, _, _, _ = self._pivot_die_matrices(eval_df)
        probs: dict[int, np.ndarray] = {}
        n_dies = len(val_mat)
        for t_red in self.redundant_tests:
            if t_red in self.constant_probs:
                probs[t_red] = np.full(n_dies, self.constant_probs[t_red], dtype=float)
            else:
                X = self._build_features_for_target(val_mat, pass_mat, self.feature_test_nums[t_red])
                clf = self.models[t_red]
                probs[t_red] = clf.predict_proba(X)[:, 1]
        return probs

    def evaluate(
        self,
        eval_df: pd.DataFrame,
        eval_gt_df: pd.DataFrame | None = None,
        confidence_threshold: float | None = None,
    ) -> AdaptiveSimulationResult:
        """Simulate Baseline vs. Early Exit vs. Adaptive ML Skipping on evaluation dies."""
        if not self.ordered_test_nums or self.test_stats_df is None:
            raise RuntimeError("AdaptiveTestingEngine must be fitted before calling evaluate().")

        thresh = self.confidence_threshold if confidence_threshold is None else confidence_threshold
        val_mat, pass_mat, time_mat, _, true_pass_mat = self._pivot_die_matrices(eval_df, eval_gt_df)
        pred_probs = self.predict_pass_probabilities(eval_df)

        die_index = val_mat.index
        n_dies = len(die_index)
        orig_order = [s.test_num for s in self.catalog]
        redundant_set = set(self.redundant_tests)

        # Anchor margin safety check: if anchor is near its spec boundary, don't blindly skip
        def anchor_margin_ratio(die_pos: int, t_red: int) -> float:
            anc = self.anchor_map[t_red]
            spec = self.spec_by_num[anc]
            v = float(val_mat[anc].iloc[die_pos])
            half_span = 0.5 * (spec.high_limit - spec.low_limit)
            return min(v - spec.low_limit, spec.high_limit - v) / max(half_span, 1e-6)

        rows: list[dict] = []
        skipped_by_die: dict[tuple[str, int, int], set[int]] = {}
        for i in range(n_dies):
            wafer_id, die_x, die_y = die_index[i]
            die_key = (str(wafer_id), int(die_x), int(die_y))

            # 1) Baseline Full (all 30 tests in original order)
            base_full_ms = float(time_mat.iloc[i][orig_order].sum())

            # 2) Baseline Fail-Stop (original order 1..30, stop on first observed fail)
            base_fs_ms = 0.0
            for t_num in orig_order:
                base_fs_ms += float(time_mat[t_num].iloc[i])
                if int(pass_mat[t_num].iloc[i]) == 0:
                    break

            # 3) Early Exit only (reordered by fail/time, stop on first fail, no ML skipping)
            ee_ms = 0.0
            for t_num in self.ordered_test_nums:
                ee_ms += float(time_mat[t_num].iloc[i])
                if int(true_pass_mat[t_num].iloc[i]) == 0:
                    break

            # 4) Adaptive ML + Early Exit (reordered + skip confident redundant tests)
            ml_ms = 0.0
            skipped_count = 0
            skipped_tests: list[int] = []
            executed_tests: list[int] = []
            stopped_early = False
            adaptive_pass = 1

            for t_num in self.ordered_test_nums:
                if t_num in redundant_set:
                    p_pass = float(pred_probs[t_num][i])
                    margin_r = anchor_margin_ratio(i, t_num)
                    if p_pass >= thresh and margin_r >= 0.05:
                        skipped_count += 1
                        skipped_tests.append(t_num)
                        continue

                executed_tests.append(t_num)
                ml_ms += float(time_mat[t_num].iloc[i])
                if int(true_pass_mat[t_num].iloc[i]) == 0:
                    adaptive_pass = 0
                    stopped_early = True
                    break

            true_die_pass = int(true_pass_mat.iloc[i].min())
            obs_die_pass = int(pass_mat.iloc[i].min())
            is_escape = int((adaptive_pass == 1) and (true_die_pass == 0))
            skipped_by_die[die_key] = set(skipped_tests)

            rows.append(
                {
                    "wafer_id": wafer_id,
                    "die_x": int(die_x),
                    "die_y": int(die_y),
                    "baseline_full_ms": base_full_ms,
                    "baseline_failstop_ms": base_fs_ms,
                    "early_exit_ms": ee_ms,
                    "adaptive_ml_ms": ml_ms,
                    "skipped_count": skipped_count,
                    "stopped_early": int(stopped_early),
                    "true_die_pass": true_die_pass,
                    "obs_die_pass": obs_die_pass,
                    "adaptive_die_pass": adaptive_pass,
                    "is_test_escape": is_escape,
                }
            )

        per_die_df = pd.DataFrame(rows)
        base_full_mean = float(per_die_df["baseline_full_ms"].mean())
        base_fs_mean = float(per_die_df["baseline_failstop_ms"].mean())
        ee_mean = float(per_die_df["early_exit_ms"].mean())
        ml_mean = float(per_die_df["adaptive_ml_ms"].mean())
        escape_cnt = int(per_die_df["is_test_escape"].sum())

        return AdaptiveSimulationResult(
            model_name=self.model_type,
            confidence_threshold=thresh,
            n_eval_dies=n_dies,
            baseline_full_mean_ms=round(base_full_mean, 2),
            baseline_failstop_mean_ms=round(base_fs_mean, 2),
            early_exit_mean_ms=round(ee_mean, 2),
            adaptive_ml_mean_ms=round(ml_mean, 2),
            time_saved_vs_full_pct=round((base_full_mean - ml_mean) / base_full_mean * 100.0, 2),
            time_saved_vs_failstop_pct=round((base_fs_mean - ml_mean) / base_fs_mean * 100.0, 2),
            early_exit_saved_vs_full_pct=round((base_full_mean - ee_mean) / base_full_mean * 100.0, 2),
            test_escape_count=escape_cnt,
            test_escape_rate_pct=round(escape_cnt / max(n_dies, 1) * 100.0, 4),
            skipped_tests_per_die_mean=round(float(per_die_df["skipped_count"].mean()), 2),
            redundant_tests_discovered=self.redundant_tests,
            ordered_test_nums=self.ordered_test_nums,
            per_die_df=per_die_df,
            test_stats_df=self.test_stats_df,
            skipped_tests_by_die=skipped_by_die,
        )
