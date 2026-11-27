"""Phase 4: Interactive Streamlit + Plotly Dashboard for Adaptive & Thermal-Aware Testing."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.adaptive_engine import AdaptiveTestingEngine
from src.config import DATA_DIR, ThermalParams
from src.data_generator import generate_synthetic_stdf
from src.thermal_scheduler import (
    ThermalAwareScheduler,
    get_baseline_die_trajectory,
    steps_to_dataframe,
)


@st.cache_data(show_spinner="Loading STDF dataset...")
def load_dataset(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    stdf_path = DATA_DIR / "stdf_simulated.parquet"
    gt_path = DATA_DIR / "stdf_ground_truth.parquet"
    if stdf_path.exists() and gt_path.exists() and seed == 42:
        return pd.read_parquet(stdf_path), pd.read_parquet(gt_path)
    return generate_synthetic_stdf(n_wafers=5, n_dies_per_wafer=500, seed=seed, save_files=(seed == 42))


@st.cache_resource(show_spinner="Training Adaptive ML Engine & Running Thermal Scheduler...")
def run_simulation_pipeline(
    seed: int,
    model_type: str,
    confidence_threshold: float,
    t_safe_limit_c: float,
    enable_multisite_stagger: bool,
):
    stdf_df, gt_df = load_dataset(seed)
    train_wafers = ["W01", "W02", "W03"]
    eval_wafers = ["W04", "W05"]

    train_df = stdf_df[stdf_df["wafer_id"].isin(train_wafers)]
    train_gt = gt_df[gt_df["wafer_id"].isin(train_wafers)]
    eval_df = stdf_df[stdf_df["wafer_id"].isin(eval_wafers)]
    eval_gt = gt_df[gt_df["wafer_id"].isin(eval_wafers)]

    engine = AdaptiveTestingEngine(
        model_type=model_type,  # type: ignore[arg-type]
        confidence_threshold=confidence_threshold,
    ).fit(train_df, train_gt)
    adaptive_res = engine.evaluate(eval_df, eval_gt, confidence_threshold=confidence_threshold)

    # Also evaluate all 5 wafers via Adaptive Engine for complete Wafer Map display
    # (eval_wafers remain strictly out-of-sample; train_wafers use fitted policy for wafer visualization)
    full_adaptive_res = engine.evaluate(stdf_df, gt_df, confidence_threshold=confidence_threshold)

    scheduler = ThermalAwareScheduler(
        params=ThermalParams(),
        t_safe_limit_c=t_safe_limit_c,
        enable_multisite_stagger=enable_multisite_stagger,
    )
    # Run thermal scheduler across all 5 wafers (both with full tests & with adaptive skips)
    thermal_comp_eval, _ = scheduler.simulate_and_compare(eval_df, eval_gt)
    thermal_comp_all, trajectories_all = scheduler.simulate_and_compare(stdf_df, gt_df)
    combined_comp_eval, _ = scheduler.simulate_and_compare(
        eval_df, eval_gt, skipped_tests_by_die=adaptive_res.skipped_tests_by_die
    )

    return (
        stdf_df,
        gt_df,
        adaptive_res,
        full_adaptive_res,
        thermal_comp_eval,
        thermal_comp_all,
        combined_comp_eval,
        trajectories_all,
    )


def _plot_test_time_comparison(adaptive_res, combined_comp_eval) -> go.Figure:
    stages = [
        "Baseline<br>(Full 30 Tests)",
        "Baseline<br>(Fail-Stop)",
        "Early Exit<br>(Fail/Time Order)",
        f"Adaptive ML<br>({adaptive_res.model_name})",
        "Combined<br>(ML + Thermal)",
    ]
    # Combined mean time adds cooling overhead only for dies that did not fail early exit
    pass_df = adaptive_res.per_die_df.merge(
        combined_comp_eval.die_summary_df[["wafer_id", "die_x", "die_y", "cooling_idle_ms"]],
        on=["wafer_id", "die_x", "die_y"],
        how="left",
    )
    pass_df["effective_cooling_ms"] = pass_df["cooling_idle_ms"].where(pass_df["stopped_early"] == 0, 0.0)
    cooling_overhead = float(pass_df["effective_cooling_ms"].mean())
    values = [
        adaptive_res.baseline_full_mean_ms,
        adaptive_res.baseline_failstop_mean_ms,
        adaptive_res.early_exit_mean_ms,
        adaptive_res.adaptive_ml_mean_ms,
        round(adaptive_res.adaptive_ml_mean_ms + cooling_overhead, 2),
    ]
    colors = ["#64748B", "#94A3B8", "#3B82F6", "#10B981", "#0D9488"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=stages,
                y=values,
                marker_color=colors,
                text=[f"{v:.1f} ms" for v in values],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Average Test Time per Die: Baseline vs. Adaptive & Thermal Optimization",
        yaxis_title="Mean Test Time (ms / die)",
        height=400,
        margin=dict(t=55, b=20, l=40, r=20),
        yaxis=dict(range=[0, max(values) * 1.18]),
    )
    return fig


def _plot_fail_per_ms(test_stats_df: pd.DataFrame) -> go.Figure:
    df = test_stats_df.sort_values("fail_per_ms", ascending=True).copy()
    color_map = {
        "critical_fast": "#EF4444",
        "redundant": "#8B5CF6",
        "high_power": "#F59E0B",
        "standard": "#3B82F6",
    }
    fig = px.bar(
        df.tail(15),
        x="fail_per_ms",
        y="test_name",
        color="category",
        orientation="h",
        color_discrete_map=color_map,
        title="Top 15 Tests by Historical Fail-Rate / Duration Ratio (Early Exit Priority)",
        labels={"fail_per_ms": "Fail Rate / ms", "test_name": "Test Name", "category": "Category"},
    )
    fig.update_layout(height=400, margin=dict(t=55, b=20, l=20, r=20))
    return fig


def _plot_single_die_thermal_curve(
    base_traj: pd.DataFrame, opt_traj: pd.DataFrame, t_safe_limit_c: float, t_drift_onset_c: float
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Instantaneous Test Power Profile (W)",
            "Junction Temperature Trajectory (°C)",
        ),
    )

    # Step-like power curve helper
    def step_xy(df: pd.DataFrame, col: str):
        xs, ys = [], []
        for r in df.itertuples(index=False):
            xs.extend([r.start_ms, r.end_ms])
            val = getattr(r, col)
            ys.extend([val, val])
        return xs, ys

    bx_p, by_p = step_xy(base_traj, "power_watt")
    ox_p, oy_p = step_xy(opt_traj, "power_watt")

    fig.add_trace(
        go.Scatter(
            x=bx_p,
            y=by_p,
            name="Baseline Power (W)",
            line=dict(color="#EF4444", width=2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ox_p,
            y=oy_p,
            name="Thermal-Aware Power (W)",
            line=dict(color="#10B981", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
        ),
        row=1,
        col=1,
    )

    # Temperature curve (start -> end per test)
    base_t_x = [0.0] + base_traj["end_ms"].tolist()
    base_t_y = [float(base_traj["temp_celsius"].iloc[0]) - 1.0] + base_traj["temp_celsius"].tolist()
    opt_t_x = [0.0] + opt_traj["end_ms"].tolist()
    opt_t_y = [float(opt_traj["start_temp_c"].iloc[0])] + opt_traj["end_temp_c"].tolist()

    fig.add_trace(
        go.Scatter(
            x=base_t_x,
            y=base_t_y,
            name="Baseline Temp (°C)",
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#DC2626", width=2.5, dash="dash"),
            text=["Start"] + base_traj["test_name"].tolist(),
            hovertemplate="%{text}<br>Time: %{x:.1f} ms<br>Temp: %{y:.2f} °C<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=opt_t_x,
            y=opt_t_y,
            name="Thermal-Aware Temp (°C)",
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#059669", width=3),
            text=["Start"] + opt_traj["test_name"].tolist(),
            hovertemplate="%{text}<br>Time: %{x:.1f} ms<br>Temp: %{y:.2f} °C<extra></extra>",
        ),
        row=2,
        col=1,
    )

    fig.add_hline(
        y=t_safe_limit_c,
        line_dash="dot",
        line_color="#B91C1C",
        annotation_text=f"Safe Limit ({t_safe_limit_c:.1f} °C)",
        row=2,
        col=1,
    )
    fig.add_hline(
        y=t_drift_onset_c,
        line_dash="dashdot",
        line_color="#D97706",
        annotation_text=f"Drift Onset ({t_drift_onset_c:.1f} °C)",
        annotation_position="bottom right",
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Power (W)", row=1, col=1)
    fig.update_yaxes(title_text="Temp (°C)", row=2, col=1)
    fig.update_xaxes(title_text="Cumulative Test Time (ms)", row=2, col=1)
    fig.update_layout(
        height=600,
        margin=dict(t=75, b=30, l=50, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0),
    )
    return fig


def _plot_multisite_stagger(
    stdf_df: pd.DataFrame,
    trajectories_all: dict,
    wafer_id: str,
    selected_die: tuple[str, int, int],
) -> go.Figure:
    # Find the 4 dies in the same quad-site batch as selected_die
    die_rows = stdf_df[
        (stdf_df["wafer_id"] == wafer_id)
        & (stdf_df["die_x"] == selected_die[1])
        & (stdf_df["die_y"] == selected_die[2])
    ]
    all_wafer_dies = stdf_df[stdf_df["wafer_id"] == wafer_id][["die_x", "die_y", "site_id"]].drop_duplicates()
    # Locate dies in the same batch index (every 4 dies in raster order)
    all_list = [
        (wafer_id, int(r.die_x), int(r.die_y), int(r.site_id))
        for r in all_wafer_dies.itertuples(index=False)
    ]
    idx = next(
        i for i, d in enumerate(all_list) if d[1] == selected_die[1] and d[2] == selected_die[2]
    )
    b_start = (idx // 4) * 4
    batch_dies = all_list[b_start : b_start + 4]

    fig = go.Figure()
    for _, dx, dy, site_id in batch_dies:
        steps = trajectories_all.get((wafer_id, dx, dy), [])
        for stp in steps:
            if stp.power_watt >= 120.0:
                color = "#EF4444"
                grp = "High-Power (>120W)"
            elif stp.test_num == 0:
                color = "#CBD5E1"
                grp = "Stagger / Cool Idle"
            else:
                color = "#38BDF8"
                grp = "Low/Med-Power"
            fig.add_trace(
                go.Bar(
                    x=[stp.duration_ms],
                    y=[f"Site {site_id} ({dx},{dy})"],
                    base=[stp.start_ms],
                    orientation="h",
                    marker_color=color,
                    name=grp,
                    showlegend=False,
                    hovertemplate=(
                        f"Site {site_id}: {stp.test_name}<br>"
                        f"{stp.start_ms:.1f} - {stp.end_ms:.1f} ms<br>"
                        f"Power: {stp.power_watt:.1f} W | End T: {stp.end_temp_c:.1f} °C<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title="Quad-Site Staggered Execution Timeline (Red = High-Power >120W, Blue = Low/Med Power)",
        barmode="stack",
        xaxis_title="Time (ms)",
        height=260,
        margin=dict(t=45, b=30, l=80, r=20),
    )
    return fig


def _plot_wafer_map(
    wafer_df: pd.DataFrame,
    color_col: str,
    title: str,
    discrete_colors: dict[str, str] | None = None,
    continuous_scale: str = "RdYlGn_r",
    range_color: tuple[float, float] | None = None,
) -> go.Figure:
    if discrete_colors is not None:
        fig = px.scatter(
            wafer_df,
            x="die_x",
            y="die_y",
            color=color_col,
            color_discrete_map=discrete_colors,
            hover_data=["site_id", "baseline_peak_temp_c", "optimized_peak_temp_c", "adaptive_ml_ms"],
            title=title,
        )
    else:
        fig = px.scatter(
            wafer_df,
            x="die_x",
            y="die_y",
            color=color_col,
            color_continuous_scale=continuous_scale,
            range_color=range_color,
            hover_data=["site_id", "baseline_peak_temp_c", "optimized_peak_temp_c", "adaptive_ml_ms"],
            title=title,
        )

    fig.update_traces(marker=dict(size=10, symbol="square", line=dict(width=0.5, color="#1E293B")))
    r_max = max(abs(wafer_df["die_x"]).max(), abs(wafer_df["die_y"]).max()) + 1.2
    fig.add_shape(
        type="circle",
        xref="x",
        yref="y",
        x0=-r_max,
        y0=-r_max,
        x1=r_max,
        y1=r_max,
        line_color="#475569",
        line_width=1.5,
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1, showgrid=False, zeroline=False)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_layout(height=470, margin=dict(t=50, b=20, l=20, r=20))
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Adaptive & Thermal-Aware AI Chip Testing MVP",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 半導體測試時間最佳化與熱負載排程模擬系統")
    st.caption(
        "Adaptive & Thermal-Aware Testing MVP — 解決高功耗 AI 晶片 CP/FT 測試時間過長與熱累積 Over-kill 誤判問題"
    )

    with st.sidebar:
        st.header("⚙️ 模擬參數設定")
        model_label = st.selectbox("ML 跳測模型", ["LightGBM", "Random Forest"], index=0)
        model_type = "lightgbm" if model_label == "LightGBM" else "random_forest"
        conf_thresh = st.slider(
            "ML 動態跳測信心門檻", min_value=0.950, max_value=0.999, value=0.990, step=0.001, format="%.3f"
        )
        t_safe_limit = st.slider(
            "晶片安全溫度上限 T_safe (°C)", min_value=90.0, max_value=105.0, value=95.0, step=0.5
        )
        enable_stagger = st.checkbox("啟用 Multi-site 功率錯峰排程", value=True)
        seed = st.number_input("隨機種子 (Seed)", min_value=1, max_value=9999, value=42, step=1)
        st.divider()
        st.markdown(
            "**評估集切分**：`W01–W03` 訓練、`W04–W05`（1,000 顆 Die）無洩漏驗證；Wafer Map 可檢視全 5 片晶圓。"
        )

    (
        stdf_df,
        gt_df,
        adaptive_res,
        full_adaptive_res,
        thermal_comp_eval,
        thermal_comp_all,
        combined_comp_eval,
        trajectories_all,
    ) = run_simulation_pipeline(
        seed=int(seed),
        model_type=model_type,
        confidence_threshold=float(conf_thresh),
        t_safe_limit_c=float(t_safe_limit),
        enable_multisite_stagger=bool(enable_stagger),
    )

    # Top-level KPI banner
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "平均測試時間 (ML 最佳化)",
        f"{adaptive_res.adaptive_ml_mean_ms:.1f} ms",
        delta=f"-{adaptive_res.time_saved_vs_full_pct:.1f}% vs Full ({adaptive_res.baseline_full_mean_ms:.0f} ms)",
        delta_color="normal",
    )
    k2.metric(
        "相較 Fail-Stop 節省",
        f"{adaptive_res.time_saved_vs_failstop_pct:.1f}%",
        delta=f"{adaptive_res.baseline_failstop_mean_ms:.1f} → {adaptive_res.adaptive_ml_mean_ms:.1f} ms",
    )
    k3.metric(
        "漏檢率 (Test Escape)",
        f"{adaptive_res.test_escape_rate_pct:.2f}%",
        delta=f"{adaptive_res.test_escape_count} / {adaptive_res.n_eval_dies} dies",
        delta_color="inverse" if adaptive_res.test_escape_count > 0 else "off",
    )
    k4.metric(
        "峰值結溫 (Thermal Peak)",
        f"{thermal_comp_eval.optimized_peak_temp_c:.1f} °C",
        delta=f"{thermal_comp_eval.optimized_peak_temp_c - thermal_comp_eval.baseline_peak_temp_c:.1f} °C vs Baseline ({thermal_comp_eval.baseline_peak_temp_c:.1f} °C)",
        delta_color="inverse",
    )
    k5.metric(
        "誤殺救回 (Over-kill 消除)",
        f"{thermal_comp_eval.recovered_overkill_dies} 顆",
        delta=f"良率 {thermal_comp_eval.baseline_yield_pct:.1f}% → {thermal_comp_eval.optimized_yield_pct:.1f}%",
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 1. 測試時間與漏檢率對比",
            "🌡️ 2. 單顆晶片功率與溫度曲線",
            "🗺️ 3. Wafer Map 良率與熱區分布",
        ]
    )

    # --- TAB 1 ---
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(_plot_test_time_comparison(adaptive_res, combined_comp_eval), width="stretch")
        with c2:
            st.plotly_chart(_plot_fail_per_ms(adaptive_res.test_stats_df), width="stretch")

        st.subheader("自動偵測之高相關冗餘測項與重排順序")
        red_df = adaptive_res.test_stats_df[adaptive_res.test_stats_df["is_redundant"]].copy()
        st.dataframe(
            red_df[
                ["test_num", "test_name", "anchor_test_num", "mean_time_ms", "true_fail_rate"]
            ].rename(
                columns={
                    "test_num": "測項編號",
                    "test_name": "測項名稱",
                    "anchor_test_num": "關聯錨點測項",
                    "mean_time_ms": "平均耗時 (ms)",
                    "true_fail_rate": "歷史失敗率",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # --- TAB 2 ---
    with tab2:
        sum_df = thermal_comp_all.die_summary_df
        col_w, col_filter, col_die = st.columns([1, 1.5, 2])
        with col_w:
            sel_wafer = st.selectbox("選擇晶圓 (Wafer)", sorted(sum_df["wafer_id"].unique()), index=3)
        with col_filter:
            only_recovered = st.checkbox("僅顯示『過熱誤殺救回』晶片", value=True)

        w_dies = sum_df[sum_df["wafer_id"] == sel_wafer]
        if only_recovered and (w_dies["recovered_overkill"] == 1).any():
            w_dies = w_dies[w_dies["recovered_overkill"] == 1]

        die_options = [
            f"({int(r.die_x)}, {int(r.die_y)}) | Site {int(r.site_id)} | Base {r.baseline_peak_temp_c:.1f}°C → Opt {r.optimized_peak_temp_c:.1f}°C"
            for r in w_dies.itertuples(index=False)
        ]
        with col_die:
            sel_idx = st.selectbox("選擇晶片 (die_x, die_y)", range(len(die_options)), format_func=lambda i: die_options[i])

        chosen_row = w_dies.iloc[sel_idx]
        die_key = (sel_wafer, int(chosen_row["die_x"]), int(chosen_row["die_y"]))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Baseline 峰值溫度", f"{chosen_row['baseline_peak_temp_c']:.2f} °C")
        m2.metric("排程後峰值溫度", f"{chosen_row['optimized_peak_temp_c']:.2f} °C")
        m3.metric(
            "Baseline 判定",
            "PASS" if chosen_row["baseline_obs_pass"] == 1 else ("OVER-KILL ❌" if chosen_row["baseline_overkill"] == 1 else "TRUE FAIL"),
        )
        m4.metric("排程後判定", "PASS (已救回 ✅)" if chosen_row["optimized_obs_pass"] == 1 else "FAIL")

        base_traj = get_baseline_die_trajectory(stdf_df, *die_key)
        opt_traj = steps_to_dataframe(trajectories_all[die_key])

        st.plotly_chart(
            _plot_single_die_thermal_curve(
                base_traj,
                opt_traj,
                t_safe_limit_c=float(t_safe_limit),
                t_drift_onset_c=ThermalParams().t_drift_onset_c,
            ),
            width="stretch",
        )

        if enable_stagger:
            st.plotly_chart(
                _plot_multisite_stagger(stdf_df, trajectories_all, sel_wafer, die_key),
                width="stretch",
            )

        with st.expander("檢視該晶片最佳化前後逐測項溫度與量測值明細"):
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**Baseline 原始執行順序**")
                st.dataframe(
                    base_traj[["test_num", "test_name", "power_watt", "temp_celsius", "measured_val", "high_limit", "pass_fail"]],
                    width="stretch",
                    hide_index=True,
                )
            with c_right:
                st.markdown("**Thermal-Aware 排程後順序**")
                st.dataframe(
                    opt_traj[["step_idx", "test_name", "power_watt", "end_temp_c", "measured_val", "high_limit", "pass_fail"]],
                    width="stretch",
                    hide_index=True,
                )

    # --- TAB 3 ---
    with tab3:
        wm_df = thermal_comp_all.die_summary_df.merge(
            full_adaptive_res.per_die_df[["wafer_id", "die_x", "die_y", "adaptive_ml_ms", "is_test_escape"]],
            on=["wafer_id", "die_x", "die_y"],
            how="left",
        )

        def _classify_baseline(r) -> str:
            if r["baseline_obs_pass"] == 1:
                return "Pass"
            if r["baseline_overkill"] == 1:
                return "Thermal Over-kill (誤殺)"
            return "True Physical Fail"

        def _classify_optimized(r) -> str:
            if r["is_test_escape"] == 1:
                return "Test Escape (漏檢)"
            if r["recovered_overkill"] == 1:
                return "Recovered Pass (救回)"
            if r["optimized_obs_pass"] == 1:
                return "Pass"
            return "True Physical Fail"

        wm_df["baseline_status"] = wm_df.apply(_classify_baseline, axis=1)
        wm_df["optimized_status"] = wm_df.apply(_classify_optimized, axis=1)

        wc1, wc2 = st.columns([1, 2])
        with wc1:
            map_wafer = st.selectbox("選擇檢視晶圓", sorted(wm_df["wafer_id"].unique()), index=2, key="wm_wafer")
        with wc2:
            map_metric = st.radio(
                "分布圖指標",
                ["良率與誤殺狀態 (Yield & Over-kill)", "峰值溫度分布 (°C)", "Adaptive 測試時間分布 (ms)"],
                horizontal=True,
            )

        sub_wm = wm_df[wm_df["wafer_id"] == map_wafer]

        if map_metric == "良率與誤殺狀態 (Yield & Over-kill)":
            col_a, col_b = st.columns(2)
            base_colors = {
                "Pass": "#10B981",
                "Thermal Over-kill (誤殺)": "#F59E0B",
                "True Physical Fail": "#EF4444",
            }
            opt_colors = {
                "Pass": "#10B981",
                "Recovered Pass (救回)": "#06B6D4",
                "True Physical Fail": "#EF4444",
                "Test Escape (漏檢)": "#7C3AED",
            }
            with col_a:
                st.plotly_chart(
                    _plot_wafer_map(sub_wm, "baseline_status", f"{map_wafer} Baseline 良率與熱誤殺分布", discrete_colors=base_colors),
                    width="stretch",
                )
            with col_b:
                st.plotly_chart(
                    _plot_wafer_map(sub_wm, "optimized_status", f"{map_wafer} 最佳化後良率與救回分布", discrete_colors=opt_colors),
                    width="stretch",
                )
        elif map_metric == "峰值溫度分布 (°C)":
            col_a, col_b = st.columns(2)
            tmin = float(min(sub_wm["baseline_peak_temp_c"].min(), sub_wm["optimized_peak_temp_c"].min()))
            tmax = float(max(sub_wm["baseline_peak_temp_c"].max(), sub_wm["optimized_peak_temp_c"].max()))
            with col_a:
                st.plotly_chart(
                    _plot_wafer_map(sub_wm, "baseline_peak_temp_c", f"{map_wafer} Baseline 峰值溫度 (°C)", continuous_scale="Inferno", range_color=(tmin, tmax)),
                    width="stretch",
                )
            with col_b:
                st.plotly_chart(
                    _plot_wafer_map(sub_wm, "optimized_peak_temp_c", f"{map_wafer} Thermal-Aware 峰值溫度 (°C)", continuous_scale="Inferno", range_color=(tmin, tmax)),
                    width="stretch",
                )
        else:
            st.plotly_chart(
                _plot_wafer_map(sub_wm, "adaptive_ml_ms", f"{map_wafer} Adaptive ML 單顆測試耗時 (ms)", continuous_scale="Viridis"),
                width="stretch",
            )

        st.subheader("各晶圓良率與熱誤殺統計總表")
        wafer_summary = (
            wm_df.groupby("wafer_id", as_index=False)
            .agg(
                dies=("die_x", "count"),
                true_yield_pct=("true_die_pass", lambda s: round(s.mean() * 100, 2)),
                baseline_yield_pct=("baseline_obs_pass", lambda s: round(s.mean() * 100, 2)),
                optimized_yield_pct=("optimized_obs_pass", lambda s: round(s.mean() * 100, 2)),
                overkill_recovered=("recovered_overkill", "sum"),
                base_peak_temp=("baseline_peak_temp_c", "max"),
                opt_peak_temp=("optimized_peak_temp_c", "max"),
                mean_adaptive_ms=("adaptive_ml_ms", lambda s: round(s.mean(), 1)),
            )
        )
        st.dataframe(wafer_summary, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
