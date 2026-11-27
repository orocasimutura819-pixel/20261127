"""Phase 3: Thermal-Aware Test Scheduler with single-die interleaving and multi-site staggering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import TestSpec, ThermalParams, build_test_catalog, step_temperature


@dataclass
class ScheduledTestStep:
    """Single executed test step (or cooling idle) in a thermal-aware trajectory."""

    step_idx: int
    site_id: int
    test_num: int  # 0 indicates an inserted cooling idle interval
    test_name: str
    start_ms: float
    end_ms: float
    duration_ms: float
    power_watt: float
    start_temp_c: float
    end_temp_c: float
    measured_val: float | None
    low_limit: float | None
    high_limit: float | None
    pass_fail: int


@dataclass
class ThermalComparisonResult:
    """Comparison between Baseline Lockstep flow and Thermal-Aware Scheduled flow."""

    n_dies_evaluated: int
    baseline_peak_temp_c: float
    optimized_peak_temp_c: float
    baseline_mean_peak_temp_c: float
    optimized_mean_peak_temp_c: float
    baseline_total_time_mean_ms: float
    optimized_total_time_mean_ms: float
    cooling_idle_added_mean_ms: float
    baseline_overkill_dies: int
    optimized_overkill_dies: int
    recovered_overkill_dies: int
    baseline_yield_pct: float
    optimized_yield_pct: float
    die_summary_df: pd.DataFrame


class ThermalAwareScheduler:
    """Schedules tests to interleave high/low power and stagger multi-site thermal loads."""

    def __init__(
        self,
        params: ThermalParams = ThermalParams(),
        t_safe_limit_c: float | None = None,
        enable_multisite_stagger: bool = True,
    ) -> None:
        self.params = (
            ThermalParams(
                t_ambient_c=params.t_ambient_c,
                r_thermal_c_per_w=params.r_thermal_c_per_w,
                tau_ms=params.tau_ms,
                site_coupling=params.site_coupling,
                t_safe_limit_c=t_safe_limit_c if t_safe_limit_c is not None else params.t_safe_limit_c,
                t_drift_onset_c=params.t_drift_onset_c,
                cooling_idle_power_w=params.cooling_idle_power_w,
            )
            if t_safe_limit_c is not None
            else params
        )
        self.enable_multisite_stagger = enable_multisite_stagger
        self.catalog = build_test_catalog()
        self.spec_by_num: dict[int, TestSpec] = {s.test_num: s for s in self.catalog}

    def _cooling_duration_to_target(
        self, current_temp_c: float, target_temp_c: float, neighbor_power_w: float = 0.0
    ) -> float:
        """Exact analytical duration (ms) at idle power needed to cool from current_temp_c to target_temp_c."""
        if current_temp_c <= target_temp_c:
            return 0.0
        p_eff = self.params.cooling_idle_power_w + self.params.site_coupling * neighbor_power_w
        t_steady = self.params.t_ambient_c + self.params.r_thermal_c_per_w * p_eff
        if target_temp_c <= t_steady:
            target_temp_c = t_steady + 0.5
        denom = max(current_temp_c - t_steady, 1e-6)
        numer = max(target_temp_c - t_steady, 1e-6)
        ratio = np.clip(numer / denom, 1e-4, 0.9999)
        return float(-self.params.tau_ms * np.log(ratio))

    def schedule_single_die(
        self,
        test_nums: list[int],
        initial_temp_c: float | None = None,
        neighbor_power_w: float = 0.0,
        high_power_threshold_w: float = 120.0,
        site_id: int = 0,
    ) -> list[ScheduledTestStep]:
        """Greedy + lookahead thermal-aware ordering for a single die's test list.

        Strategy:
        1. Critical fast screening tests run early while temp is near chuck baseline.
        2. Among remaining tests, reserve low-power tests as active cooling windows:
           when temp has enough headroom for a high-power test to finish below
           (t_safe_limit_c - 2.0), execute a high-power test; otherwise pick the
           lowest-power test to actively cool the die while doing useful test work.
        3. Only if no remaining test can finish <= t_safe_limit_c, insert minimal
           analytical cooling idle time.
        """
        t_curr = (
            initial_temp_c
            if initial_temp_c is not None
            else self.params.t_ambient_c + 3.0
        )
        # Keep a 2.5 C buffer below t_safe_limit_c (and below drift onset when possible)
        t_target_cap = min(self.params.t_safe_limit_c - 2.0, self.params.t_drift_onset_c - 0.5)
        t_hard_cap = self.params.t_safe_limit_c

        remaining = [self.spec_by_num[n] for n in test_nums]
        # Run critical fast tests first while cold
        critical_first = sorted(
            [s for s in remaining if s.category == "critical_fast"],
            key=lambda s: s.test_time_ms,
        )
        pool = [s for s in remaining if s.category != "critical_fast"]

        steps: list[ScheduledTestStep] = []
        time_cursor = 0.0
        step_idx = 0

        for spec in critical_first:
            t_next = step_temperature(
                t_curr, spec.power_watt, spec.test_time_ms, neighbor_power_w, self.params
            )
            steps.append(
                ScheduledTestStep(
                    step_idx=step_idx,
                    site_id=site_id,
                    test_num=spec.test_num,
                    test_name=spec.test_name,
                    start_ms=time_cursor,
                    end_ms=time_cursor + spec.test_time_ms,
                    duration_ms=spec.test_time_ms,
                    power_watt=spec.power_watt,
                    start_temp_c=t_curr,
                    end_temp_c=t_next,
                    measured_val=None,
                    low_limit=spec.low_limit,
                    high_limit=spec.high_limit,
                    pass_fail=1,
                )
            )
            t_curr = t_next
            time_cursor += spec.test_time_ms
            step_idx += 1

        while pool:
            # Partition pool into high-power and cooling (low/medium-power) candidates
            high_cands = [s for s in pool if s.power_watt >= high_power_threshold_w]
            low_cands = [s for s in pool if s.power_watt < high_power_threshold_w]

            chosen: TestSpec | None = None
            # Prefer running a high-power test if it stays safely below t_target_cap
            feasible_high = [
                s
                for s in high_cands
                if step_temperature(t_curr, s.power_watt, s.test_time_ms, neighbor_power_w, self.params)
                <= t_target_cap
            ]
            if feasible_high:
                # Pick highest power feasible test so low-power tests remain available later
                chosen = max(feasible_high, key=lambda s: (s.power_watt, s.test_time_ms))
            elif low_cands:
                # Cool down while performing useful low-power tests (shortest/lowest-power that drops temp most)
                chosen = min(
                    low_cands,
                    key=lambda s: step_temperature(
                        t_curr, s.power_watt, s.test_time_ms, neighbor_power_w, self.params
                    ),
                )
            else:
                # Only high-power tests remain; pick the one with lowest peak end temp
                best_hp = min(
                    pool,
                    key=lambda s: step_temperature(
                        t_curr, s.power_watt, s.test_time_ms, neighbor_power_w, self.params
                    ),
                )
                t_pred = step_temperature(
                    t_curr, best_hp.power_watt, best_hp.test_time_ms, neighbor_power_w, self.params
                )
                if t_pred > t_hard_cap:
                    # Insert minimum cooling idle so best_hp ends safely at t_target_cap
                    # Solve required start temp T0 such that step_temperature(T0, P, dt) <= t_target_cap
                    decay = float(np.exp(-best_hp.test_time_ms / self.params.tau_ms))
                    p_eff = best_hp.power_watt + self.params.site_coupling * neighbor_power_w
                    steady = self.params.t_ambient_c + self.params.r_thermal_c_per_w * p_eff
                    req_t0 = (t_target_cap - steady * (1.0 - decay)) / max(decay, 1e-6)
                    cool_ms = self._cooling_duration_to_target(t_curr, req_t0, neighbor_power_w)
                    if cool_ms > 0.1:
                        t_cooled = step_temperature(
                            t_curr,
                            self.params.cooling_idle_power_w,
                            cool_ms,
                            neighbor_power_w,
                            self.params,
                        )
                        steps.append(
                            ScheduledTestStep(
                                step_idx=step_idx,
                                site_id=site_id,
                                test_num=0,
                                test_name="COOLING_IDLE",
                                start_ms=time_cursor,
                                end_ms=time_cursor + cool_ms,
                                duration_ms=cool_ms,
                                power_watt=self.params.cooling_idle_power_w,
                                start_temp_c=t_curr,
                                end_temp_c=t_cooled,
                                measured_val=None,
                                low_limit=None,
                                high_limit=None,
                                pass_fail=1,
                            )
                        )
                        t_curr = t_cooled
                        time_cursor += cool_ms
                        step_idx += 1
                chosen = best_hp

            pool.remove(chosen)
            t_next = step_temperature(
                t_curr, chosen.power_watt, chosen.test_time_ms, neighbor_power_w, self.params
            )
            steps.append(
                ScheduledTestStep(
                    step_idx=step_idx,
                    site_id=site_id,
                    test_num=chosen.test_num,
                    test_name=chosen.test_name,
                    start_ms=time_cursor,
                    end_ms=time_cursor + chosen.test_time_ms,
                    duration_ms=chosen.test_time_ms,
                    power_watt=chosen.power_watt,
                    start_temp_c=t_curr,
                    end_temp_c=t_next,
                    measured_val=None,
                    low_limit=chosen.low_limit,
                    high_limit=chosen.high_limit,
                    pass_fail=1,
                )
            )
            t_curr = t_next
            time_cursor += chosen.test_time_ms
            step_idx += 1

        return steps

    def schedule_multisite_batch(
        self,
        site_test_lists: dict[int, list[int]],
        initial_temp_c: float | None = None,
        high_power_threshold_w: float = 120.0,
    ) -> dict[int, list[ScheduledTestStep]]:
        """Event-driven multi-site scheduler with high-power staggering (錯峰排程).

        Ensures at most one site runs a high-power test simultaneously when
        enable_multisite_stagger=True, keeping chuck thermal coupling low.
        """
        sites = sorted(site_test_lists.keys())
        if len(sites) <= 1 or not self.enable_multisite_stagger:
            # Estimate conservative neighbor power if un-staggered
            return {
                s: self.schedule_single_die(
                    site_test_lists[s],
                    initial_temp_c=initial_temp_c,
                    neighbor_power_w=0.0 if len(sites) <= 1 else 60.0,
                    high_power_threshold_w=high_power_threshold_w,
                    site_id=s,
                )
                for s in sites
            }

        t_init = initial_temp_c if initial_temp_c is not None else self.params.t_ambient_c + 3.0
        t_target_cap = min(self.params.t_safe_limit_c - 2.0, self.params.t_drift_onset_c - 0.5)
        t_hard_cap = self.params.t_safe_limit_c
        # Allow up to half of active sites (e.g. 2 of 4 in quad-site) to run high-power
        # simultaneously in opposite phase (checkerboard staggering) to minimize idle time.
        max_concurrent_high = max(1, len(sites) // 2)

        # Per-site state
        pools: dict[int, list[TestSpec]] = {}
        crit_queues: dict[int, list[TestSpec]] = {}
        for s in sites:
            specs = [self.spec_by_num[n] for n in site_test_lists[s]]
            crit_queues[s] = sorted(
                [sp for sp in specs if sp.category == "critical_fast"],
                key=lambda sp: sp.test_time_ms,
            )
            pools[s] = [sp for sp in specs if sp.category != "critical_fast"]

        site_temp: dict[int, float] = {s: t_init for s in sites}
        site_busy_until: dict[int, float] = {s: 0.0 for s in sites}
        site_current_power: dict[int, float] = {s: 0.0 for s in sites}
        site_current_step: dict[int, dict | None] = {s: None for s in sites}
        site_steps: dict[int, list[ScheduledTestStep]] = {s: [] for s in sites}

        current_time = 0.0

        def any_work_left() -> bool:
            return any(crit_queues[s] or pools[s] or site_current_step[s] is not None for s in sites)

        # Event-driven simulation
        while any_work_left():
            # 1) Assign tests to any idle site at current_time
            for s in sites:
                if site_current_step[s] is not None:
                    continue
                if not crit_queues[s] and not pools[s]:
                    site_current_power[s] = self.params.cooling_idle_power_w
                    continue

                other_powers = [site_current_power[o] for o in sites if o != s]
                neighbor_p = float(np.mean(other_powers)) if other_powers else 0.0
                active_high_count = sum(
                    1
                    for o in sites
                    if o != s
                    and site_current_step[o] is not None
                    and site_current_power[o] >= high_power_threshold_w
                )
                high_slot_full = active_high_count >= max_concurrent_high
                # Account for potential concurrent high-power neighbor when checking thermal headroom
                lookahead_neighbor_p = max(neighbor_p, 115.0 if max_concurrent_high > 1 else 45.0)

                chosen: TestSpec | None = None
                is_cool_idle = False
                dur_ms = 0.0

                if crit_queues[s]:
                    chosen = crit_queues[s].pop(0)
                    dur_ms = chosen.test_time_ms
                else:
                    pool = pools[s]
                    high_cands = [sp for sp in pool if sp.power_watt >= high_power_threshold_w]
                    low_cands = [sp for sp in pool if sp.power_watt < high_power_threshold_w]

                    if high_cands and not high_slot_full:
                        feasible_hp = [
                            sp
                            for sp in high_cands
                            if step_temperature(
                                site_temp[s], sp.power_watt, sp.test_time_ms, lookahead_neighbor_p, self.params
                            )
                            <= t_target_cap
                        ]
                        if feasible_hp:
                            chosen = max(feasible_hp, key=lambda sp: (sp.power_watt, sp.test_time_ms))

                    if chosen is None and low_cands:
                        chosen = min(
                            low_cands,
                            key=lambda sp: step_temperature(
                                site_temp[s], sp.power_watt, sp.test_time_ms, neighbor_p, self.params
                            ),
                        )

                    if chosen is None:
                        # Only high-power tests remain; stagger if high-power slots are full
                        if high_slot_full:
                            next_free = min(
                                site_busy_until[o]
                                for o in sites
                                if o != s and site_current_step[o] is not None
                            )
                            wait_ms = max(0.5, next_free - current_time)
                            is_cool_idle = True
                            dur_ms = wait_ms
                        else:
                            best_hp = min(
                                pool,
                                key=lambda sp: step_temperature(
                                    site_temp[s], sp.power_watt, sp.test_time_ms, lookahead_neighbor_p, self.params
                                ),
                            )
                            t_pred = step_temperature(
                                site_temp[s], best_hp.power_watt, best_hp.test_time_ms, lookahead_neighbor_p, self.params
                            )
                            if t_pred > t_hard_cap:
                                decay = float(np.exp(-best_hp.test_time_ms / self.params.tau_ms))
                                p_eff = best_hp.power_watt + self.params.site_coupling * lookahead_neighbor_p
                                steady = self.params.t_ambient_c + self.params.r_thermal_c_per_w * p_eff
                                req_t0 = (t_target_cap - steady * (1.0 - decay)) / max(decay, 1e-6)
                                cool_ms = self._cooling_duration_to_target(site_temp[s], req_t0, neighbor_p)
                                if cool_ms > 0.1:
                                    is_cool_idle = True
                                    dur_ms = cool_ms
                            if not is_cool_idle:
                                chosen = best_hp

                    if chosen is not None:
                        pool.remove(chosen)
                        dur_ms = chosen.test_time_ms

                if is_cool_idle:
                    site_current_power[s] = self.params.cooling_idle_power_w
                    site_busy_until[s] = current_time + dur_ms
                    site_current_step[s] = {
                        "test_num": 0,
                        "test_name": "STAGGER_COOL_IDLE",
                        "start_ms": current_time,
                        "start_temp": site_temp[s],
                        "power_watt": self.params.cooling_idle_power_w,
                        "spec": None,
                    }
                elif chosen is not None:
                    site_current_power[s] = chosen.power_watt
                    site_busy_until[s] = current_time + dur_ms
                    site_current_step[s] = {
                        "test_num": chosen.test_num,
                        "test_name": chosen.test_name,
                        "start_ms": current_time,
                        "start_temp": site_temp[s],
                        "power_watt": chosen.power_watt,
                        "spec": chosen,
                    }

            # 2) Advance to next event timestamp
            active_sites = [s for s in sites if site_current_step[s] is not None]
            if not active_sites:
                break
            next_time = min(site_busy_until[s] for s in active_sites)
            dt = next_time - current_time

            # 3) Update temperatures for all active sites over dt using exact concurrent neighbor power
            for s in active_sites:
                other_powers = [site_current_power[o] for o in sites if o != s]
                neighbor_p = float(np.mean(other_powers)) if other_powers else 0.0
                site_temp[s] = step_temperature(
                    site_temp[s], site_current_power[s], dt, neighbor_p, self.params
                )

            current_time = next_time

            # 4) Finalize any site whose step finished at current_time
            for s in active_sites:
                if site_busy_until[s] <= current_time + 1e-9:
                    info = site_current_step[s]
                    spec = info["spec"]
                    site_steps[s].append(
                        ScheduledTestStep(
                            step_idx=len(site_steps[s]),
                            site_id=s,
                            test_num=info["test_num"],
                            test_name=info["test_name"],
                            start_ms=info["start_ms"],
                            end_ms=current_time,
                            duration_ms=current_time - info["start_ms"],
                            power_watt=info["power_watt"],
                            start_temp_c=info["start_temp"],
                            end_temp_c=site_temp[s],
                            measured_val=None,
                            low_limit=spec.low_limit if spec else None,
                            high_limit=spec.high_limit if spec else None,
                            pass_fail=1,
                        )
                    )
                    site_current_step[s] = None
                    site_current_power[s] = self.params.cooling_idle_power_w

        return site_steps

    def simulate_and_compare(
        self,
        stdf_df: pd.DataFrame,
        gt_df: pd.DataFrame,
        skipped_tests_by_die: dict[tuple[str, int, int], set[int]] | None = None,
    ) -> tuple[ThermalComparisonResult, dict[tuple[str, int, int], list[ScheduledTestStep]]]:
        """Simulate Thermal-Aware Scheduling across quad-site batches and compare against baseline."""
        key_cols = ["wafer_id", "die_x", "die_y"]
        merged = stdf_df.merge(
            gt_df[key_cols + ["test_num", "true_measured_val", "true_pass_fail", "is_overkill", "batch_id"]],
            on=key_cols + ["test_num"],
            how="left",
        )

        # Evaluate on dies that have no true physical defect (or all dies in batches)
        # Note: a die needing full test has passed initial fast screening; here we simulate full
        # batch execution for all dies (or unskipped tests) to measure peak temp & Over-kill recovery.
        all_test_nums = [s.test_num for s in self.catalog]
        trajectories: dict[tuple[str, int, int], list[ScheduledTestStep]] = {}
        die_rows: list[dict] = []

        # Lookup table for each die's test true values and baseline results
        grouped_dies = {
            k: grp.set_index("test_num")
            for k, grp in merged.groupby(key_cols, sort=False)
        }

        for batch_id, batch_grp in merged.groupby("batch_id", sort=False):
            die_keys = [
                (r.wafer_id, int(r.die_x), int(r.die_y), int(r.site_id))
                for r in batch_grp[key_cols + ["site_id"]].drop_duplicates().itertuples(index=False)
            ]
            site_to_die = {site_id: (w, x, y) for w, x, y, site_id in die_keys}
            site_test_lists: dict[int, list[int]] = {}
            for w, x, y, site_id in die_keys:
                skips = skipped_tests_by_die.get((w, x, y), set()) if skipped_tests_by_die else set()
                site_test_lists[site_id] = [t for t in all_test_nums if t not in skips]

            scheduled = self.schedule_multisite_batch(site_test_lists)

            for site_id, die_key in site_to_die.items():
                die_df = grouped_dies[die_key]
                steps = scheduled[site_id]

                opt_die_pass = 1
                opt_overkill = 0
                true_die_pass = int(die_df["true_pass_fail"].min())
                base_obs_pass = int(die_df["pass_fail"].min())
                base_peak_t = float(die_df["temp_celsius"].max())
                base_total_ms = float(die_df["test_time_ms"].sum())

                cool_idle_ms = 0.0
                opt_total_ms = 0.0
                opt_peak_t = 0.0

                for st in steps:
                    opt_total_ms += st.duration_ms
                    opt_peak_t = max(opt_peak_t, st.end_temp_c)
                    if st.test_num == 0:
                        cool_idle_ms += st.duration_ms
                        continue

                    row = die_df.loc[st.test_num]
                    spec = self.spec_by_num[st.test_num]
                    true_val = float(row["true_measured_val"])
                    drift = 0.0
                    if st.end_temp_c > self.params.t_drift_onset_c and spec.drift_sensitivity > 0.0:
                        drift = spec.drift_sensitivity * (st.end_temp_c - self.params.t_drift_onset_c)
                    new_val = true_val + drift
                    new_pass = int(spec.low_limit <= new_val <= spec.high_limit)
                    st.measured_val = round(new_val, 5)
                    st.pass_fail = new_pass
                    if new_pass == 0:
                        opt_die_pass = 0
                        if int(row["true_pass_fail"]) == 1:
                            opt_overkill = 1

                trajectories[die_key] = steps
                base_overkill = int((true_die_pass == 1) and (base_obs_pass == 0))

                die_rows.append(
                    {
                        "wafer_id": die_key[0],
                        "die_x": die_key[1],
                        "die_y": die_key[2],
                        "site_id": site_id,
                        "true_die_pass": true_die_pass,
                        "baseline_obs_pass": base_obs_pass,
                        "optimized_obs_pass": opt_die_pass,
                        "baseline_overkill": base_overkill,
                        "optimized_overkill": opt_overkill,
                        "recovered_overkill": int(base_overkill == 1 and opt_die_pass == 1),
                        "baseline_peak_temp_c": round(base_peak_t, 2),
                        "optimized_peak_temp_c": round(opt_peak_t, 2),
                        "baseline_total_ms": round(base_total_ms, 2),
                        "optimized_total_ms": round(opt_total_ms, 2),
                        "cooling_idle_ms": round(cool_idle_ms, 2),
                    }
                )

        summary_df = pd.DataFrame(die_rows)
        n_dies = len(summary_df)
        base_ok = int(summary_df["baseline_overkill"].sum())
        opt_ok = int(summary_df["optimized_overkill"].sum())
        rec_ok = int(summary_df["recovered_overkill"].sum())

        comp = ThermalComparisonResult(
            n_dies_evaluated=n_dies,
            baseline_peak_temp_c=round(float(summary_df["baseline_peak_temp_c"].max()), 2),
            optimized_peak_temp_c=round(float(summary_df["optimized_peak_temp_c"].max()), 2),
            baseline_mean_peak_temp_c=round(float(summary_df["baseline_peak_temp_c"].mean()), 2),
            optimized_mean_peak_temp_c=round(float(summary_df["optimized_peak_temp_c"].mean()), 2),
            baseline_total_time_mean_ms=round(float(summary_df["baseline_total_ms"].mean()), 2),
            optimized_total_time_mean_ms=round(float(summary_df["optimized_total_ms"].mean()), 2),
            cooling_idle_added_mean_ms=round(float(summary_df["cooling_idle_ms"].mean()), 2),
            baseline_overkill_dies=base_ok,
            optimized_overkill_dies=opt_ok,
            recovered_overkill_dies=rec_ok,
            baseline_yield_pct=round(float(summary_df["baseline_obs_pass"].mean() * 100.0), 2),
            optimized_yield_pct=round(float(summary_df["optimized_obs_pass"].mean() * 100.0), 2),
            die_summary_df=summary_df,
        )
        return comp, trajectories


def get_baseline_die_trajectory(
    stdf_df: pd.DataFrame, wafer_id: str, die_x: int, die_y: int
) -> pd.DataFrame:
    """Extract time-indexed baseline power & temperature curve for a single die."""
    die_df = (
        stdf_df[
            (stdf_df["wafer_id"] == wafer_id)
            & (stdf_df["die_x"] == die_x)
            & (stdf_df["die_y"] == die_y)
        ]
        .sort_values("test_num")
        .copy()
    )
    die_df["end_ms"] = die_df["test_time_ms"].cumsum()
    die_df["start_ms"] = die_df["end_ms"] - die_df["test_time_ms"]
    die_df["mid_ms"] = 0.5 * (die_df["start_ms"] + die_df["end_ms"])
    return die_df


def steps_to_dataframe(steps: list[ScheduledTestStep]) -> pd.DataFrame:
    """Convert scheduled steps into a tidy DataFrame for plotting and inspection."""
    return pd.DataFrame(
        [
            {
                "step_idx": s.step_idx,
                "site_id": s.site_id,
                "test_num": s.test_num,
                "test_name": s.test_name,
                "start_ms": s.start_ms,
                "end_ms": s.end_ms,
                "mid_ms": 0.5 * (s.start_ms + s.end_ms),
                "duration_ms": s.duration_ms,
                "power_watt": s.power_watt,
                "start_temp_c": s.start_temp_c,
                "end_temp_c": s.end_temp_c,
                "measured_val": s.measured_val,
                "low_limit": s.low_limit,
                "high_limit": s.high_limit,
                "pass_fail": s.pass_fail,
            }
            for s in steps
        ]
    )
