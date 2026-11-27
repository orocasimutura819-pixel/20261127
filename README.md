# Adaptive & Thermal-Aware Semiconductor Testing MVP

High-power AI chip CP/FT testing optimization simulator addressing excessive test time and thermal-runaway Over-kill failures.

## Project Structure

- `src/config.py`: STDF schema, 30-test AI chip catalog, and 1st-order RC thermal physics model.
- `src/data_generator.py`: Phase 1 synthetic STDF generator (5 wafers × 500 dies × 30 tests = 75,000 records).
- `src/adaptive_engine.py`: Phase 2 Early Exit (`fail_rate / test_time_ms`) + ML dynamic test reduction (`LightGBM` / `RandomForest`).
- `src/thermal_scheduler.py`: Phase 3 thermal-aware interleaving and multi-site power staggering scheduler.
- `src/dashboard.py` & `app.py`: Phase 4 interactive Streamlit + Plotly dashboard.
- `tests/`: `pytest` unit test suite covering Phases 1–3.

## Quick Start

```powershell
# 1. Generate synthetic STDF dataset
.\.venv\Scripts\python.exe -m src.data_generator

# 2. Run unit tests
.\.venv\Scripts\python.exe -m pytest -v

# 3. Launch dashboard
.\.venv\Scripts\streamlit.exe run app.py
```
