import json
import re
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    BEST_MODEL_INFO_PATH,
    DATA_SUMMARY_PATH,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    WEATHER_FEATURES,
)
from src.predict import predict_power

st.set_page_config(
    page_title="Dự báo phụ tải điện Tetouan",
    layout="wide",
    initial_sidebar_state="collapsed",
)

WEATHER_META = {
    "Temperature": {"label": "Nhiệt độ", "unit": "°C", "step": 0.1, "fmt": "%.2f"},
    "Humidity": {"label": "Độ ẩm", "unit": "%", "step": 0.5, "fmt": "%.2f"},
    "WindSpeed": {"label": "Tốc độ gió", "unit": "m/s", "step": 0.05, "fmt": "%.3f"},
    "GeneralDiffuseFlows": {"label": "Bức xạ khuếch tán chung", "unit": "W/m²", "step": 1.0, "fmt": "%.3f"},
    "DiffuseFlows": {"label": "Bức xạ khuếch tán", "unit": "W/m²", "step": 1.0, "fmt": "%.3f"},
}

PRESETS = [
    {
        "key": "preset_dawn",
        "label": "03:00 Rạng sáng",
        "date": date(2017, 4, 1),
        "hour": 3,
        "minute": 0,
        "weather": {
            "Temperature": 16.50,
            "Humidity": 81.10,
            "WindSpeed": 0.072,
            "GeneralDiffuseFlows": 0.037,
            "DiffuseFlows": 0.100,
        },
    },
    {
        "key": "preset_noon",
        "label": "12:00 Trưa nắng",
        "date": date(2017, 7, 1),
        "hour": 12,
        "minute": 0,
        "weather": {
            "Temperature": 29.58,
            "Humidity": 39.59,
            "WindSpeed": 4.922,
            "GeneralDiffuseFlows": 840.0,
            "DiffuseFlows": 121.1,
        },
    },
    {
        "key": "preset_peak",
        "label": "20:00 Cao điểm",
        "date": date(2017, 7, 4),
        "hour": 20,
        "minute": 0,
        "weather": {
            "Temperature": 25.15,
            "Humidity": 78.50,
            "WindSpeed": 4.925,
            "GeneralDiffuseFlows": 28.59,
            "DiffuseFlows": 24.50,
        },
    },
    {
        "key": "preset_weekend",
        "label": "Cuối tuần",
        "date": date(2017, 5, 7),
        "hour": 9,
        "minute": 0,
        "weather": {
            "Temperature": 20.51,
            "Humidity": 56.22,
            "WindSpeed": 0.079,
            "GeneralDiffuseFlows": 493.7,
            "DiffuseFlows": 482.8,
        },
    },
]

DAY_NAMES_VI = [
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
  --bg: #F6F4EF;
  --surface: #FFFFFF;
  --surface-alt: #EFECE4;
  --border: #DFDBD2;
  --ink: #181A1B;
  --muted: #5C5F62;
  --accent: #1B4D3E;
  --accent-hover: #143B2F;
  --alert-fg: #B43E25;
  --alert-bg: #FBF0ED;
  --alert-border: #E8C5BC;
  --ok-fg: #1B4D3E;
  --ok-bg: #EDF5F1;
  --ok-border: #C2DDD1;
}

html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg);
  color: var(--ink);
  font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

[data-testid="stHeader"] {
  background-color: transparent;
}

[data-testid="stToolbar"], #MainMenu, footer {
  visibility: hidden;
  height: 0;
}

[data-testid="stMainBlockContainer"] {
  max-width: 1120px;
  padding-top: 2rem;
  padding-bottom: 3rem;
}

.masthead {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  padding-bottom: 1.1rem;
  margin-bottom: 1.75rem;
  border-bottom: 1px solid var(--border);
  flex-wrap: wrap;
}

.masthead-title {
  margin: 0;
  font-size: 1.7rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  line-height: 1.2;
  color: var(--ink);
}

.masthead-sub {
  margin: 0.35rem 0 0 0;
  font-size: 0.94rem;
  color: var(--muted);
}

.masthead-meta {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.82rem;
  color: var(--muted);
  text-align: right;
  font-variant-numeric: tabular-nums;
  line-height: 1.55;
}

.masthead-meta strong {
  color: var(--ink);
  font-weight: 600;
}

.section-heading {
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--ink);
  margin: 0 0 0.75rem 0;
  letter-spacing: -0.01em;
}

.preset-caption {
  font-size: 0.82rem;
  color: var(--muted);
  margin: 0 0 0.45rem 0;
}

.day-pill {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.8rem;
  color: var(--muted);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.35rem 0.65rem;
  display: inline-block;
  margin-bottom: 0.75rem;
}

[data-testid="stForm"] {
  background-color: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.25rem;
}

[data-testid="stWidgetLabel"] p {
  font-size: 0.82rem !important;
  line-height: 1.3 !important;
}

.field-range {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  color: var(--muted);
  margin: -0.65rem 0 0.55rem 0;
  font-variant-numeric: tabular-nums;
}

[data-testid="stFormSubmitButton"] button {
  background-color: var(--accent) !important;
  color: #FFFFFF !important;
  border: 1px solid var(--accent) !important;
  border-radius: 6px !important;
  font-weight: 500 !important;
  padding: 0.55rem 1rem !important;
  transition: background-color 0.15s ease;
}

[data-testid="stFormSubmitButton"] button:hover {
  background-color: var(--accent-hover) !important;
  border-color: var(--accent-hover) !important;
}

.stButton > button {
  background-color: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--border) !important;
  border-radius: 6px !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  padding: 0.38rem 0.35rem !important;
  white-space: nowrap !important;
}

.stButton > button:hover {
  background-color: var(--surface-alt) !important;
  border-color: #C7C1B5 !important;
}

.panel {
  background-color: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 1.35rem;
}

.panel-empty {
  background-color: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 2rem 1.5rem;
  color: var(--muted);
  font-size: 0.93rem;
  line-height: 1.6;
}

.status-banner {
  border-radius: 6px;
  padding: 0.7rem 0.95rem;
  font-weight: 600;
  font-size: 0.95rem;
  margin-bottom: 1.15rem;
}

.status-high {
  color: var(--alert-fg);
  background-color: var(--alert-bg);
  border: 1px solid var(--alert-border);
}

.status-normal {
  color: var(--ok-fg);
  background-color: var(--ok-bg);
  border: 1px solid var(--ok-border);
}

.metric-main {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 2.35rem;
  font-weight: 600;
  letter-spacing: -0.03em;
  font-variant-numeric: tabular-nums;
  line-height: 1.1;
  color: var(--ink);
}

.metric-unit {
  font-size: 1rem;
  font-weight: 500;
  color: var(--muted);
  margin-left: 0.25rem;
}

.metric-sub {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.84rem;
  color: var(--muted);
  margin-top: 0.3rem;
  margin-bottom: 1.25rem;
  font-variant-numeric: tabular-nums;
}

.gauge-wrap {
  margin: 0 0 1.25rem 0;
}

.gauge-top {
  display: flex;
  justify-content: space-between;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.73rem;
  color: var(--muted);
  margin-bottom: 0.38rem;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.gauge-track {
  position: relative;
  height: 12px;
  background-color: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 6px;
}

.gauge-fill {
  position: absolute;
  top: 0;
  left: 0;
  height: 100%;
  border-radius: 5px;
}

.gauge-threshold {
  position: absolute;
  top: -5px;
  bottom: -5px;
  width: 2px;
  background-color: var(--ink);
}

.gauge-bottom {
  display: flex;
  justify-content: space-between;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  color: var(--muted);
  margin-top: 0.42rem;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.kv-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.75rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
}

.kv-item {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 0.65rem 0.8rem;
}

.kv-label {
  font-size: 0.76rem;
  color: var(--muted);
  margin-bottom: 0.2rem;
}

.kv-value {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.86rem;
  font-weight: 500;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.section-divider {
  margin-top: 2rem;
  padding-top: 1.5rem;
  border-top: 1px solid var(--border);
}

.section-header-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 0.75rem;
  margin-bottom: 0.75rem;
}

.mono-note {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.8rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

.cmp-table {
  width: 100%;
  border-collapse: collapse;
  background-color: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  font-size: 0.9rem;
}

.cmp-table th {
  text-align: left;
  font-weight: 600;
  font-size: 0.82rem;
  color: var(--muted);
  background-color: var(--surface-alt);
  padding: 0.72rem 1rem;
  border-bottom: 1px solid var(--border);
}

.cmp-table th.num, .cmp-table td.num {
  text-align: right;
  font-family: 'IBM Plex Mono', monospace;
  font-variant-numeric: tabular-nums;
}

.cmp-table td {
  padding: 0.72rem 1rem;
  border-bottom: 1px solid var(--border);
  color: var(--ink);
}

.cmp-table tr:last-child td {
  border-bottom: none;
}

.cmp-table tr.best-row {
  background-color: var(--ok-bg);
}

.cmp-table tr.best-row td:first-child {
  font-weight: 600;
  color: var(--ok-fg);
}

.best-tag {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.76rem;
  color: var(--ok-fg);
  font-weight: 500;
}
</style>
"""


def _html(block: str) -> str:
    return re.sub(r"^\s+", "", block, flags=re.MULTILINE).strip()


@st.cache_data
def load_app_artifacts() -> tuple[dict, dict, dict, pd.DataFrame]:
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    best_info = json.loads(BEST_MODEL_INFO_PATH.read_text(encoding="utf-8"))
    summary = json.loads(DATA_SUMMARY_PATH.read_text(encoding="utf-8"))
    comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    return metadata, best_info, summary, comparison


def _init_session_state(metadata: dict) -> None:
    if "input_date" not in st.session_state:
        st.session_state["input_date"] = date(2017, 7, 1)
    if "input_hour" not in st.session_state:
        st.session_state["input_hour"] = 12
    if "input_minute" not in st.session_state:
        st.session_state["input_minute"] = 0
    weather_stats = metadata["weather_stats"]
    for col in WEATHER_FEATURES:
        if col not in st.session_state:
            st.session_state[col] = float(weather_stats[col]["median"])
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = None


def _apply_preset(preset: dict) -> None:
    st.session_state["input_date"] = preset["date"]
    st.session_state["input_hour"] = preset["hour"]
    st.session_state["input_minute"] = preset["minute"]
    for col, value in preset["weather"].items():
        st.session_state[col] = float(value)
    st.session_state["active_preset"] = preset["label"]


def _render_masthead(metadata: dict, best_info: dict) -> None:
    threshold = float(metadata["high_load_threshold"])
    model_name = best_info["model_name"]
    rmse = best_info["metrics"]["RMSE"]
    st.markdown(
        _html(
            f"""
            <div class="masthead">
              <div>
                <h1 class="masthead-title">Dự báo phụ tải điện Tetouan</h1>
                <p class="masthead-sub">Ước lượng tổng công suất tiêu thụ 3 khu vực theo thời điểm và điều kiện khí tượng</p>
              </div>
              <div class="masthead-meta">
                <div>Ngưỡng cao (P75): <strong>{threshold:,.2f} kW</strong></div>
                <div>Mô hình tích hợp: <strong>{model_name}</strong> (RMSE {rmse:,.2f} kW)</div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_result_panel(metadata: dict, result: dict | None) -> None:
    st.markdown('<div class="section-heading">Kết quả dự báo</div>', unsafe_allow_html=True)

    if result is None:
        threshold = float(metadata["high_load_threshold"])
        st.markdown(
            _html(
                f"""
                <div class="panel-empty">
                  Chọn thời điểm và nhập 5 thông số khí tượng bên trái, sau đó nhấn <strong>Dự đoán</strong> để tính tổng công suất.
                  <br><br>
                  Hệ thống đối chiếu kết quả với ngưỡng phân vị thứ 75 của tập huấn luyện (<strong>{threshold:,.2f} kW</strong>) để cảnh báo thời điểm tiêu thụ điện cao.
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        return

    power = float(result["predicted_power"])
    threshold = float(result["threshold"])
    delta = float(result["delta"])
    delta_pct = float(result["delta_pct"])
    is_high = bool(result["is_high_load"])

    target_stats = metadata["target_stats"]
    scale_min = float(target_stats["min"])
    scale_max = float(target_stats["max"])
    span = max(scale_max - scale_min, 1.0)
    fill_pct = max(0.0, min(100.0, (power - scale_min) / span * 100.0))
    thresh_pct = max(0.0, min(100.0, (threshold - scale_min) / span * 100.0))

    status_cls = "status-high" if is_high else "status-normal"
    fill_color = "#B43E25" if is_high else "#1B4D3E"
    delta_sign = "+" if delta >= 0 else ""

    st.markdown(
        _html(
            f"""
            <div class="panel">
              <div class="status-banner {status_cls}">{result['label']}</div>
              <div class="metric-main">{power:,.2f}<span class="metric-unit">kW</span></div>
              <div class="metric-sub">Tương đương {power / 1000.0:,.2f} MW · {delta_sign}{delta:,.2f} kW ({delta_sign}{delta_pct:.1f}%) so với ngưỡng P75</div>

              <div class="gauge-wrap">
                <div class="gauge-top">
                  <span>Ngưỡng P75: {threshold:,.0f} kW</span>
                  <span>Tỷ lệ: {fill_pct:.0f}% thang đo</span>
                </div>
                <div class="gauge-track">
                  <div class="gauge-fill" style="width: {fill_pct:.1f}%; background-color: {fill_color};"></div>
                  <div class="gauge-threshold" style="left: {thresh_pct:.1f}%;"></div>
                </div>
                <div class="gauge-bottom">
                  <span>Min: {scale_min:,.0f} kW</span>
                  <span>Max: {scale_max:,.0f} kW</span>
                </div>
              </div>

              <div class="kv-grid">
                <div class="kv-item">
                  <div class="kv-label">Thời điểm dự báo</div>
                  <div class="kv-value">{result['timestamp']}</div>
                </div>
                <div class="kv-item">
                  <div class="kv-label">Mô hình sử dụng</div>
                  <div class="kv-value">{result['model_name']}</div>
                </div>
                <div class="kv-item">
                  <div class="kv-label">Ngưỡng tiêu thụ cao (P75)</div>
                  <div class="kv-value">{threshold:,.2f} kW</div>
                </div>
                <div class="kv-item">
                  <div class="kv-label">Chênh lệch ngưỡng</div>
                  <div class="kv-value">{delta_sign}{delta:,.2f} kW</div>
                </div>
              </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_comparison_table(comparison_df: pd.DataFrame, summary: dict, best_info: dict) -> None:
    best_name = best_info["model_name"]
    train_rows = int(summary["train_rows"])
    test_rows = int(summary["test_rows"])

    rows_html = []
    for _, row in comparison_df.iterrows():
        name = str(row["Model"])
        is_best = name == best_name
        tr_cls = ' class="best-row"' if is_best else ""
        note = '<span class="best-tag">Mô hình tốt nhất</span>' if is_best else "—"
        rows_html.append(
            f"<tr{tr_cls}>"
            f"<td>{name}</td>"
            f'<td class="num">{float(row["Correlation"]):.4f}</td>'
            f'<td class="num">{float(row["R2"]):.4f}</td>'
            f'<td class="num">{float(row["MAE"]):,.2f}</td>'
            f'<td class="num">{float(row["RMSE"]):,.2f}</td>'
            f"<td>{note}</td>"
            "</tr>"
        )

    st.markdown(
        _html(
            f"""
            <div class="section-divider">
              <div class="section-header-row">
                <div class="section-heading" style="margin:0;">So sánh 3 mô hình trên tập kiểm thử</div>
                <div class="mono-note">Weka 3.8.6 · Train: {train_rows:,} · Test: {test_rows:,} · Chia 80/20 (seed 42)</div>
              </div>
              <table class="cmp-table">
                <thead>
                  <tr>
                    <th>Mô hình</th>
                    <th class="num">Correlation (r)</th>
                    <th class="num">R²</th>
                    <th class="num">MAE (kW)</th>
                    <th class="num">RMSE (kW)</th>
                    <th>Đánh giá</th>
                  </tr>
                </thead>
                <tbody>
                  {''.join(rows_html)}
                </tbody>
              </table>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_weather_input(col_name: str, stats: dict) -> float:
    cfg = WEATHER_META[col_name]
    label = f"{cfg['label']} ({cfg['unit']})"
    value = st.number_input(
        label,
        min_value=float(stats["min"]),
        max_value=float(stats["max"]),
        step=float(cfg["step"]),
        format=cfg["fmt"],
        key=col_name,
    )
    st.markdown(
        f'<div class="field-range">[{stats["min"]} – {stats["max"]}]</div>',
        unsafe_allow_html=True,
    )
    return value


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    required_files = [METADATA_PATH, BEST_MODEL_INFO_PATH, DATA_SUMMARY_PATH, MODEL_COMPARISON_PATH]
    if any(not p.exists() for p in required_files):
        st.error("Chưa có đủ dữ liệu và mô hình đã huấn luyện. Hãy chạy preprocess.py và train_compare.py trước.")
        return

    metadata, best_info, summary, comparison_df = load_app_artifacts()
    _init_session_state(metadata)
    _render_masthead(metadata, best_info)

    left_col, right_col = st.columns([1.15, 0.85], gap="large")

    with left_col:
        st.markdown('<div class="section-heading">Thông số đầu vào</div>', unsafe_allow_html=True)
        st.markdown('<div class="preset-caption">Nạp nhanh kịch bản kiểm thử:</div>', unsafe_allow_html=True)

        preset_cols = st.columns([1.05, 1.0, 1.05, 0.85], gap="small")
        for col_ui, preset in zip(preset_cols, PRESETS):
            with col_ui:
                st.button(
                    preset["label"],
                    key=preset["key"],
                    on_click=_apply_preset,
                    args=(preset,),
                    use_container_width=True,
                )

        if st.session_state["active_preset"]:
            st.caption(f"Đã nạp mẫu: {st.session_state['active_preset']}. Nhấn Dự đoán để chạy mô hình.")

        with st.form("prediction_form"):
            dt_c1, dt_c2, dt_c3 = st.columns([1.3, 0.85, 0.85])
            with dt_c1:
                selected_date = st.date_input(
                    "Ngày",
                    key="input_date",
                    min_value=date(2017, 1, 1),
                    max_value=date(2030, 12, 31),
                )
            with dt_c2:
                selected_hour = st.selectbox("Giờ", list(range(24)), key="input_hour", format_func=lambda h: f"{h:02d}:00")
            with dt_c3:
                selected_minute = st.selectbox("Phút", [0, 10, 20, 30, 40, 50], key="input_minute", format_func=lambda m: f"{m:02d}")

            day_vi = DAY_NAMES_VI[selected_date.weekday()]
            st.markdown(
                f'<div class="day-pill">{day_vi} · {selected_date.strftime("%d/%m/%Y")} {selected_hour:02d}:{selected_minute:02d}</div>',
                unsafe_allow_html=True,
            )

            weather_stats = metadata["weather_stats"]
            weather_values = {}
            r1_c1, r1_c2, r1_c3 = st.columns(3)
            with r1_c1:
                weather_values["Temperature"] = _render_weather_input("Temperature", weather_stats["Temperature"])
            with r1_c2:
                weather_values["Humidity"] = _render_weather_input("Humidity", weather_stats["Humidity"])
            with r1_c3:
                weather_values["WindSpeed"] = _render_weather_input("WindSpeed", weather_stats["WindSpeed"])

            r2_c1, r2_c2 = st.columns(2)
            with r2_c1:
                weather_values["GeneralDiffuseFlows"] = _render_weather_input(
                    "GeneralDiffuseFlows", weather_stats["GeneralDiffuseFlows"]
                )
            with r2_c2:
                weather_values["DiffuseFlows"] = _render_weather_input("DiffuseFlows", weather_stats["DiffuseFlows"])

            submitted = st.form_submit_button("Dự đoán", type="primary", use_container_width=True)

        if submitted:
            dt_value = datetime.combine(selected_date, time(selected_hour, selected_minute))
            st.session_state["prediction_result"] = predict_power(dt_value, weather_values)

    with right_col:
        _render_result_panel(metadata, st.session_state["prediction_result"])

    _render_comparison_table(comparison_df, summary, best_info)


if __name__ == "__main__":
    main()
