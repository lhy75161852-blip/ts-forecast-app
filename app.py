import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import acf as sm_acf, pacf as sm_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
from scipy import stats
import warnings
import traceback

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="시계열 예측 대시보드",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    h2 { margin-top: 1.8rem; }
    .metric-card {
        background: #f4f6fb;
        border-radius: 10px;
        padding: 0.7rem 1rem;
        margin-bottom: 0.5rem;
    }
    .bias-warning {
        background: #fff3e0;
        border-left: 4px solid #FF9800;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
    .bias-ok {
        background: #e8f5e9;
        border-left: 4px solid #4CAF50;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# 평가지표 계산 함수 (강의록 수식 기준)
# ─────────────────────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_train: np.ndarray, period: int) -> dict:
    """강의록 기준 전체 평가지표 계산"""
    n = len(y_true)
    e = y_true - y_pred                          # 오차 et = yt - ft

    # ── Scale-Dependent ────────────────────────────────────
    mae  = np.mean(np.abs(e))                    # MAE  = (1/n)Σ|et|
    mse  = np.mean(e ** 2)                       # MSE  = (1/n)Σet²
    rmse = np.sqrt(mse)                          # RMSE = √MSE

    # ── Percentage-Error ───────────────────────────────────
    denom_mape = np.where(np.abs(y_true) < 1e-8, 1e-8, np.abs(y_true))
    mape = np.mean(np.abs(e) / denom_mape) * 100  # MAPE = (100/n)Σ|et/yt|

    denom_smape = (np.abs(y_true) + np.abs(y_pred)) / 2
    denom_smape = np.where(denom_smape < 1e-8, 1e-8, denom_smape)
    smape = np.mean(np.abs(e) / denom_smape) * 100  # SMAPE = (100/n)Σ|et|/((|yt|+|ft|)/2)

    # ── Scale-Free ─────────────────────────────────────────
    # MASE: 벤치마크는 계절 naive (m=period) 또는 1-step naive
    m = min(period, len(y_train) - 1)
    if m >= 1:
        bench_errors = np.abs(y_train[m:] - y_train[:-m])
        bench_mae    = np.mean(bench_errors) if len(bench_errors) > 0 else 1e-8
    else:
        bench_mae = 1e-8
    mase = mae / (bench_mae + 1e-8)             # MASE = MAE / (1/(n-m)Σ|yt - yt-m|)

    # ── Bias 지표 ───────────────────────────────────────────
    rsfe = np.sum(e)                             # RSFE = Σet  (편향성)
    ts   = rsfe / (mae + 1e-8)                  # TS   = RSFE / MAD  (|TS|>4 → 편향 의심)

    # ── R² ─────────────────────────────────────────────────
    ss_r = np.sum(e ** 2)
    ss_t = np.sum((y_true - y_true.mean()) ** 2)
    r2   = 1 - ss_r / ss_t if ss_t > 0 else float("nan")

    return dict(MAE=mae, MSE=mse, RMSE=rmse,
                MAPE=mape, SMAPE=smape, MASE=mase,
                RSFE=rsfe, TS=ts, R2=r2)


def naive_forecast(train: pd.Series, n_steps: int, strategy: str, period: int) -> np.ndarray:
    """Naive 기준모델 예측"""
    if strategy == "last":          # 마지막 값 반복
        return np.full(n_steps, train.iloc[-1])
    elif strategy == "seasonal":    # 계절 Naive (마지막 시즌 반복)
        m = min(period, len(train))
        base = train.iloc[-m:].values
        reps = int(np.ceil(n_steps / m))
        return np.tile(base, reps)[:n_steps]
    else:                           # 이동평균 (window=period)
        w = min(period, len(train))
        return np.full(n_steps, train.iloc[-w:].mean())


def rolling_horizon_eval(series: pd.Series, order, s_order,
                          horizon: int, n_splits: int = 5):
    """Rolling Horizon 교차검증 평가"""
    n = len(series)
    min_train = max(2 * horizon, 20)
    step = max(1, (n - min_train - horizon) // n_splits)

    results = []
    for i in range(n_splits):
        end_train = min_train + i * step
        if end_train + horizon > n:
            break
        tr = series.iloc[:end_train]
        te = series.iloc[end_train: end_train + horizon]
        try:
            fit = SARIMAX(tr, order=order, seasonal_order=s_order,
                          enforce_stationarity=False,
                          enforce_invertibility=False).fit(disp=False)
            pred = fit.forecast(steps=horizon)
            mae = np.mean(np.abs(te.values - pred.values))
            results.append({"Fold": i + 1, "Train 크기": end_train,
                             "Test 시작": series.index[end_train].date() if hasattr(series.index[end_train], 'date') else end_train,
                             "MAE": round(mae, 4)})
        except Exception:
            continue
    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────
# 타이틀
# ─────────────────────────────────────────────────────────────
st.title("시계열 예측 대시보드")
st.caption("단변량 CSV 파일을 업로드하여 자동 분석 및 ARIMA/SARIMA 기반 예측을 수행합니다.")

# ─────────────────────────────────────────────────────────────
# ① 데이터 업로드
# ─────────────────────────────────────────────────────────────
st.header("① 데이터 업로드 및 설정")

uploaded_file = st.file_uploader(
    "CSV 파일을 업로드하세요 (단변량 시계열)",
    type=["csv"],
    help="날짜 컬럼 + 수치 값 컬럼으로 구성된 CSV 파일"
)

if uploaded_file is None:
    st.info("CSV 파일을 업로드하면 자동으로 분석이 시작됩니다.")
    with st.expander("지원하는 CSV 형식 예시"):
        sample_show = pd.DataFrame({
            "date":  pd.date_range("2020-01-01", periods=6, freq="MS").strftime("%Y-%m-%d"),
            "value": [118, 132, 129, 144, 136, 148],
        })
        st.dataframe(sample_show, hide_index=True, use_container_width=True)
        st.caption("날짜 컬럼 + 숫자 값 컬럼으로 구성된 CSV 파일이면 됩니다.")
    st.stop()

df_raw = pd.read_csv(uploaded_file)

col_c1, col_c2, col_c3 = st.columns(3)
with col_c1:
    date_col = st.selectbox("날짜/시간 컬럼", df_raw.columns.tolist(), index=0)
with col_c2:
    val_candidates = [c for c in df_raw.columns if c != date_col]
    value_col = st.selectbox("값 컬럼", val_candidates, index=0)
with col_c3:
    freq_map = {
        "자동 감지": None, "시간별 (H)": "h", "일별 (D)": "D",
        "주별 (W)": "W", "월별 (MS)": "MS", "분기별 (QS)": "QS", "연별 (YS)": "YS",
    }
    freq_label = st.selectbox("시계열 빈도", list(freq_map.keys()))
    freq = freq_map[freq_label]

try:
    df = df_raw[[date_col, value_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.columns = ["value"]
    if freq:
        df = df.asfreq(freq)
    series = df["value"].dropna()
    if len(series) < 20:
        st.error("데이터가 너무 적습니다. 최소 20개 이상의 데이터 포인트가 필요합니다.")
        st.stop()
except Exception as e:
    st.error(f"데이터 파싱 오류: {e}")
    st.stop()

n = len(series)
st.success(
    f" **{n}개** 데이터 포인트 로드 완료 | "
    f"기간: **{series.index[0].date()}** ~ **{series.index[-1].date()}**"
)

with st.expander("원본 데이터 미리보기"):
    fig_raw = go.Figure()
    fig_raw.add_trace(go.Scatter(
        x=series.index, y=series.values,
        mode="lines+markers", marker=dict(size=3),
        line=dict(color="#1E88E5", width=1.5), name="원본 시계열"
    ))
    fig_raw.update_layout(title="원본 시계열 데이터", height=300,
                           xaxis_title="시간", yaxis_title=value_col,
                           margin=dict(t=40, b=30), hovermode="x unified")
    st.plotly_chart(fig_raw, use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.dataframe(df.head(10), use_container_width=True)
    with col_b:
        st.dataframe(series.describe().rename("통계").to_frame().round(4), use_container_width=True)

# ─────────────────────────────────────────────────────────────
# ② 시계열 분석
# ─────────────────────────────────────────────────────────────
st.header("② 시계열 분석")

default_period = 12 if n >= 24 else max(2, n // 4)
with st.expander("분석 공통 파라미터", expanded=True):
    period = st.number_input(
        "계절성 주기 (m)",
        min_value=2, max_value=min(365, n // 2), value=default_period,
        help="월별 → 12 / 분기별 → 4 / 주별 → 52 / 일별(시간) → 24"
    )

tab_decomp, tab_adf, tab_acf = st.tabs(
    [" 시계열 분해", "정상성 검정 (ADF)", "ACF / PACF"]
)

with tab_decomp:
    decomp_model_choice = st.radio(
        "분해 방식", ["additive", "multiplicative"], horizontal=True,
        help="음수 포함/진폭 일정 → additive | 진폭이 비율로 증가 → multiplicative"
    )
    try:
        use_model = decomp_model_choice
        if use_model == "multiplicative" and (series <= 0).any():
            st.warning("음수 값이 포함되어 additive로 자동 변경합니다.")
            use_model = "additive"
        decomp = seasonal_decompose(series.ffill(), model=use_model,
                                     period=int(period), extrapolate_trend="freq")
        fig_d = make_subplots(rows=4, cols=1, shared_xaxes=True,
                               subplot_titles=("원본(Observed)", "추세(Trend)",
                                               "계절성(Seasonal)", "잔차(Residual)"),
                               vertical_spacing=0.07)
        for i, (data, name, mode, color) in enumerate([
            (series,          "원본",   "lines",          "#1E88E5"),
            (decomp.trend,    "추세",   "lines",          "#FB8C00"),
            (decomp.seasonal, "계절성", "lines",          "#43A047"),
            (decomp.resid,    "잔차",   "markers+lines",  "#E53935"),
        ]):
            fig_d.add_trace(
                go.Scatter(x=data.index, y=data.values, name=name,
                           mode=mode, line=dict(color=color, width=1.5),
                           marker=dict(size=2)),
                row=i + 1, col=1
            )
        fig_d.update_layout(height=600, showlegend=False, margin=dict(t=30, b=20))
        st.plotly_chart(fig_d, use_container_width=True)
    except Exception as e:
        st.warning(f"분해 실패: {e}  → 계절성 주기(m)를 조정해 보세요.")

with tab_adf:
    adf_res = adfuller(series.dropna(), autolag="AIC")
    adf_stat, p_val = adf_res[0], adf_res[1]
    critical = adf_res[4]
    is_stationary = p_val < 0.05
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ADF 통계량", f"{adf_stat:.4f}")
    c2.metric("p-value",    f"{p_val:.4f}")
    c3.metric("정상성 여부",
              "정상 시계열" if is_stationary else "비정상 시계열",
              delta="p < 0.05" if is_stationary else "p ≥ 0.05",
              delta_color="normal" if is_stationary else "inverse")
    c4.metric("권장 차분(d)", "0" if is_stationary else "≥1")
    crit_df = pd.DataFrame({
        "유의수준": list(critical.keys()),
        "임계값":   [round(v, 4) for v in critical.values()],
        "ADF < 임계값?": [adf_stat < v for v in critical.values()],
    })
    st.markdown("**임계값(Critical Values)**")
    st.dataframe(crit_df, hide_index=True, use_container_width=True)
    if not is_stationary:
        st.info("비정상 시계열입니다. Auto ARIMA 사용 시 d(차분 차수)를 자동 결정합니다.")

with tab_acf:
    nlags = min(40, n // 2 - 2)
    conf_bound = 1.96 / np.sqrt(n)
    acf_vals  = sm_acf(series.dropna(), nlags=nlags)
    pacf_vals = sm_pacf(series.dropna(), nlags=nlags, method="ywm")
    lags_arr  = list(range(nlags + 1))
    fig_ap = make_subplots(rows=1, cols=2,
                            subplot_titles=("ACF (자기상관함수)", "PACF (편자기상관함수)"))
    for col_idx, (vals, label, color) in enumerate(
        [(acf_vals, "ACF", "#1E88E5"), (pacf_vals, "PACF", "#FB8C00")], start=1
    ):
        for lag, val in zip(lags_arr, vals):
            fig_ap.add_shape(type="line", x0=lag, x1=lag, y0=0, y1=val,
                              line=dict(color=color, width=2), row=1, col=col_idx)
        fig_ap.add_trace(
            go.Scatter(x=lags_arr, y=vals, mode="markers",
                       marker=dict(color=color, size=6), name=label),
            row=1, col=col_idx
        )
        for sign in [1, -1]:
            fig_ap.add_hline(y=sign * conf_bound, line_dash="dash",
                              line_color="red", opacity=0.7, row=1, col=col_idx)
        fig_ap.add_hline(y=0, line_color="black", line_width=0.5, row=1, col=col_idx)
    fig_ap.update_layout(height=420, margin=dict(t=40, b=20))
    st.plotly_chart(fig_ap, use_container_width=True)
    st.caption("빨간 점선 = 95% 신뢰구간 | ACF → q 차수 힌트 / PACF → p 차수 힌트")

# ─────────────────────────────────────────────────────────────
# ③ 모델 설정
# ─────────────────────────────────────────────────────────────
st.header("③ 모델 설정 & 예측 실행")

col_m1, col_m2, col_m3 = st.columns([1.2, 1, 1])
with col_m1:
    model_type = st.selectbox("모델 선택",
        ["Auto ARIMA (자동 최적화)", "ARIMA (수동)", "SARIMA (수동)"])
with col_m2:
    test_ratio = st.slider("테스트셋 비율 (%)", 10, 40, 20, step=5)
with col_m3:
    horizon = st.number_input(
        "예측 시평 (Horizon)", min_value=1, max_value=min(n, 365),
        value=min(12, max(1, n // 5)),
        help="미래 몇 스텝을 예측할지 설정합니다."
    )

# 평가 방식 선택
eval_col1, eval_col2 = st.columns(2)
with eval_col1:
    eval_mode = st.selectbox(
        "평가 방식",
        ["단순 Train/Test 분할", "Rolling Horizon (교차검증)"],
        help="Rolling Horizon: 학습 시작점을 이동하며 반복 평가 (강의록 기준)"
    )
with eval_col2:
    naive_strategy = st.selectbox(
        "Naive 기준모델",
        ["seasonal (계절 Naive)", "last (마지막값 반복)", "mean (이동평균)"],
        help="복잡한 모델의 성능을 비교할 기준 모델 (NaiveForecaster)"
    )

# 수동 파라미터
p_val_m = d_val_m = q_val_m = 1
sarima_params = (1, 0, 1, int(period))

if "ARIMA (수동)" == model_type:
    st.markdown("**ARIMA 파라미터 (p, d, q)**")
    c1, c2, c3 = st.columns(3)
    p_val_m = c1.number_input("p (AR 차수)",   min_value=0, max_value=10, value=1)
    d_val_m = c2.number_input("d (차분 차수)", min_value=0, max_value=3,  value=1)
    q_val_m = c3.number_input("q (MA 차수)",   min_value=0, max_value=10, value=1)
    sarima_params = None
elif "SARIMA (수동)" == model_type:
    st.markdown("**SARIMA 파라미터 (p,d,q)(P,D,Q,m)**")
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    p_val_m     = c1.number_input("p", min_value=0, max_value=5, value=1)
    d_val_m     = c2.number_input("d", min_value=0, max_value=3, value=1)
    q_val_m     = c3.number_input("q", min_value=0, max_value=5, value=1)
    P_m         = c4.number_input("P", min_value=0, max_value=3, value=1)
    D_m         = c5.number_input("D", min_value=0, max_value=2, value=0)
    Q_m         = c6.number_input("Q", min_value=0, max_value=3, value=1)
    m_m         = c7.number_input("m", min_value=2, max_value=365, value=int(period))
    sarima_params = (P_m, D_m, Q_m, m_m)
else:
    st.info("**Auto ARIMA**: AIC 기준으로 (p,d,q)(P,D,Q,m)을 자동 탐색합니다.")

run_btn = st.button("예측 실행", type="primary", use_container_width=True)

# ─────────────────────────────────────────────────────────────
# ④ 예측 결과
# ─────────────────────────────────────────────────────────────
if run_btn:
    n_test = max(2, int(n * test_ratio / 100))
    train  = series.iloc[:-n_test]
    test   = series.iloc[-n_test:]

    with st.spinner("모델 학습 및 예측 중..."):
        try:
            # ── 모델 학습 ──────────────────────────────────────────
            if "자동" in model_type:
                auto_res = pm.auto_arima(
                    train, seasonal=True, m=int(period), stepwise=True,
                    information_criterion="aic", suppress_warnings=True,
                    error_action="ignore",
                    max_p=5, max_q=5, max_P=2, max_Q=2, max_d=2, max_D=1,
                )
                order   = auto_res.order
                s_order = auto_res.seasonal_order
            elif "SARIMA" in model_type:
                order   = (p_val_m, d_val_m, q_val_m)
                s_order = sarima_params
            else:
                order   = (p_val_m, d_val_m, q_val_m)
                s_order = (0, 0, 0, 0)

            model_str = (
                f"SARIMA{order}×{s_order}"
                if s_order and s_order != (0, 0, 0, 0)
                else f"ARIMA{order}"
            )

            fitted = SARIMAX(
                train, order=order, seasonal_order=s_order,
                enforce_stationarity=False, enforce_invertibility=False,
            ).fit(disp=False)

            # ── 예측 ───────────────────────────────────────────────
            fc_test     = fitted.get_forecast(steps=n_test)
            pred_test   = fc_test.predicted_mean
            pred_test.index = test.index

            fc_all      = fitted.get_forecast(steps=n_test + horizon)
            pred_future = fc_all.predicted_mean.iloc[-horizon:]
            ci_future   = fc_all.conf_int().iloc[-horizon:]

            try:
                inferred_freq = pd.infer_freq(series.index) or freq or "D"
                future_idx = pd.date_range(start=series.index[-1],
                                           periods=horizon + 1, freq=inferred_freq)[1:]
            except Exception:
                future_idx = pd.RangeIndex(n, n + horizon)
            pred_future.index = future_idx
            ci_future.index   = future_idx

            # ── 평가지표 계산 ──────────────────────────────────────
            metrics = compute_metrics(
                test.values, pred_test.values, train.values, int(period)
            )

            # ── Naive 기준모델 ─────────────────────────────────────
            naive_key = naive_strategy.split(" ")[0]
            naive_pred = naive_forecast(train, n_test, naive_key, int(period))
            naive_metrics = compute_metrics(
                test.values, naive_pred, train.values, int(period)
            )

            # ══════════════════════════════════════════════════════
            st.header("④ 예측 결과 & 평가 대시보드")

            info1, info2, info3, info4 = st.columns(4)
            info1.info(f"**모델**: `{model_str}`")
            info2.info(f"**AIC**: `{fitted.aic:.2f}`")
            info3.info(f"**BIC**: `{fitted.bic:.2f}`")
            info4.info(f"**학습 / 테스트**: `{len(train)}` / `{n_test}`")

            # ── 예측 결과 시각화 ───────────────────────────────────
            st.subheader("예측 결과 시각화")
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(
                x=train.index, y=train.values, name="학습 데이터",
                line=dict(color="#1E88E5", width=2)))
            fig_fc.add_trace(go.Scatter(
                x=test.index, y=test.values, name="실제값 (테스트)",
                line=dict(color="#43A047", width=2)))
            fig_fc.add_trace(go.Scatter(
                x=pred_test.index, y=pred_test.values, name=f"예측값 ({model_str})",
                line=dict(color="#FB8C00", width=2, dash="dash")))
            fig_fc.add_trace(go.Scatter(
                x=test.index,
                y=naive_pred,
                name=f"Naive ({naive_key})",
                line=dict(color="#9E9E9E", width=1.5, dash="dot")))
            fig_fc.add_trace(go.Scatter(
                x=pred_future.index, y=pred_future.values,
                name=f"미래 예측 ({horizon}스텝)",
                line=dict(color="#E53935", width=2.5, dash="dot")))
            fig_fc.add_trace(go.Scatter(
                x=list(ci_future.index) + list(ci_future.index[::-1]),
                y=list(ci_future.iloc[:, 1]) + list(ci_future.iloc[:, 0][::-1]),
                fill="toself", fillcolor="rgba(229,57,53,0.12)",
                line=dict(color="rgba(0,0,0,0)"), name="95% 신뢰구간"))
            fig_fc.update_layout(
                height=520, hovermode="x unified",
                xaxis_title="시간", yaxis_title=value_col,
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left"),
                margin=dict(t=20, b=40))
            st.plotly_chart(fig_fc, use_container_width=True)

            # ── 평가지표 대시보드 ──────────────────────────────────
            st.subheader("평가지표 대시보드")

            # 지표 설명 가이드
            with st.expander("성능지표 선택 가이드 (강의록 기준)"):
                guide_df = pd.DataFrame({
                    "지표":     ["MAE", "MSE/RMSE", "MAPE", "SMAPE", "MASE", "RSFE", "TS"],
                    "스케일 의존": ["✅", "✅", "❌(%)", "❌(%)", "❌(비율)", "✅", "—"],
                    "이상치 민감": ["보통", "높음", "보통", "보통", "보통", "—", "—"],
                    "0 근방 안정": ["✅", "✅", "❌", "보통", "✅", "✅", "✅"],
                    "주요 용도": [
                        "일반적인 오차 크기 평가",
                        "큰 오차에 패널티 부여",
                        "서로 다른 척도 간 비교",
                        "MAPE의 비대칭 문제 보완",
                        "yt≈0인 경우에도 안정적",
                        "예측의 편향성 지표",
                        "편향 허용범위 검토 (|TS|>4 → 편향 의심)",
                    ],
                })
                st.dataframe(guide_df, hide_index=True, use_container_width=True)

            # 주요 지표 카드 (4+4)
            st.markdown("**Scale-Dependent & Percentage-Error Metrics**")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("MAE",  f"{metrics['MAE']:.4f}",
                      delta=f"Naive: {naive_metrics['MAE']:.4f}",
                      delta_color="inverse" if metrics['MAE'] < naive_metrics['MAE'] else "normal",
                      help="Mean Absolute Error: 예측 오차의 평균 크기")
            c2.metric("RMSE", f"{metrics['RMSE']:.4f}",
                      delta=f"Naive: {naive_metrics['RMSE']:.4f}",
                      delta_color="inverse" if metrics['RMSE'] < naive_metrics['RMSE'] else "normal",
                      help="Root Mean Squared Error: 큰 오차에 민감")
            c3.metric("MAPE", f"{metrics['MAPE']:.2f}%",
                      delta=f"Naive: {naive_metrics['MAPE']:.2f}%",
                      delta_color="inverse" if metrics['MAPE'] < naive_metrics['MAPE'] else "normal",
                      help="Mean Absolute Percentage Error (yt≈0이면 발산)")
            c4.metric("SMAPE", f"{metrics['SMAPE']:.2f}%",
                      delta=f"Naive: {naive_metrics['SMAPE']:.2f}%",
                      delta_color="inverse" if metrics['SMAPE'] < naive_metrics['SMAPE'] else "normal",
                      help="Symmetric MAPE: MAPE의 비대칭 문제 보완 (0~200%)")

            st.markdown("**Scale-Free & Bias Metrics**")
            c5, c6, c7, c8 = st.columns(4)
            c5.metric("MASE", f"{metrics['MASE']:.4f}",
                      delta=f"Naive: {naive_metrics['MASE']:.4f}",
                      delta_color="inverse" if metrics['MASE'] < naive_metrics['MASE'] else "normal",
                      help="Mean Absolute Scaled Error: <1이면 Naive보다 우수")
            c6.metric("R²",   f"{metrics['R2']:.4f}",
                      help="결정계수: 1에 가까울수록 좋음")
            c7.metric("RSFE", f"{metrics['RSFE']:.4f}",
                      help="Running Sum of Forecast Error: 편향성 지표 (0에 가까울수록 편향 없음)")
            c8.metric("TS (Tracking Signal)", f"{metrics['TS']:.4f}",
                      help="|TS| > 4이면 예측 편향 의심 (강의록 기준)")

            # TS 편향 경고
            ts_val = metrics['TS']
            if abs(ts_val) > 4:
                st.markdown(
                    f"""<div class="bias-warning">
                    <b>편향 경고:</b> TS = {ts_val:.2f} (|TS| > 4)<br>
                    예측이 지속적으로 <b>{'과대' if ts_val < 0 else '과소'} 예측</b>되고 있습니다.
                    모델 파라미터 조정이나 차분 수 변경을 권장합니다.
                    </div>""",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""<div class="bias-ok">
                    <b>편향 없음:</b> TS = {ts_val:.2f} (|TS| ≤ 4) — 예측 편향이 허용 범위 내입니다.
                    </div>""",
                    unsafe_allow_html=True
                )

            # ── 모델 vs Naive 비교 테이블 ──────────────────────────
            st.subheader("모델 vs Naive 기준모델 비교")
            compare_df = pd.DataFrame({
                "지표":          ["MAE", "MSE", "RMSE", "MAPE(%)", "SMAPE(%)", "MASE", "RSFE", "TS"],
                f"ARIMA ({model_str})": [
                    round(metrics['MAE'],  4), round(metrics['MSE'],   4),
                    round(metrics['RMSE'], 4), round(metrics['MAPE'],  2),
                    round(metrics['SMAPE'],2), round(metrics['MASE'],  4),
                    round(metrics['RSFE'], 4), round(metrics['TS'],    4),
                ],
                f"Naive ({naive_key})": [
                    round(naive_metrics['MAE'],  4), round(naive_metrics['MSE'],   4),
                    round(naive_metrics['RMSE'], 4), round(naive_metrics['MAPE'],  2),
                    round(naive_metrics['SMAPE'],2), round(naive_metrics['MASE'],  4),
                    round(naive_metrics['RSFE'], 4), round(naive_metrics['TS'],    4),
                ],
            })

            def highlight_better(row):
                """낮을수록 좋은 지표에서 모델이 더 좋으면 초록 강조"""
                model_val = row.iloc[1]
                naive_val = row.iloc[2]
                if row.iloc[0] in ["MAE","MSE","RMSE","MAPE(%)","SMAPE(%)","MASE"]:
                    color = "#d4edda" if model_val < naive_val else "#fff3cd"
                    return ["", f"background-color: {color}", ""]
                return ["", "", ""]

            st.dataframe(
                compare_df.style.apply(highlight_better, axis=1),
                hide_index=True, use_container_width=True
            )
            st.caption("🟢 초록: 모델이 Naive보다 우수 | 🟡 노랑: Naive보다 열등 | MASE < 1이면 Naive 대비 개선됨")

            # ── Rolling Horizon 교차검증 ───────────────────────────
            if eval_mode == "Rolling Horizon (교차검증)":
                st.subheader("Rolling Horizon 교차검증")
                with st.spinner("Rolling Horizon 평가 중..."):
                    rh_df = rolling_horizon_eval(series, order, s_order,
                                                  int(horizon), n_splits=5)
                if not rh_df.empty:
                    fig_rh = go.Figure()
                    fig_rh.add_trace(go.Bar(
                        x=rh_df["Fold"].astype(str), y=rh_df["MAE"],
                        marker_color="#1E88E5", name="MAE per Fold"
                    ))
                    fig_rh.add_hline(y=rh_df["MAE"].mean(), line_dash="dash",
                                      line_color="red",
                                      annotation_text=f"평균 MAE: {rh_df['MAE'].mean():.4f}")
                    fig_rh.update_layout(title="Fold별 MAE (Rolling Horizon)",
                                          height=300, margin=dict(t=40, b=20))
                    st.plotly_chart(fig_rh, use_container_width=True)
                    st.dataframe(rh_df, hide_index=True, use_container_width=True)
                else:
                    st.warning("데이터가 부족하여 Rolling Horizon 평가를 수행할 수 없습니다.")

            # ── 잔차 분석 ──────────────────────────────────────────
            st.subheader(" 잔차 분석 (Residual Analysis)")
            residuals = test.values - pred_test.values
            fig_res = make_subplots(rows=1, cols=3,
                                     subplot_titles=("잔차 시계열", "잔차 분포", "Q-Q Plot (정규성)"))
            fig_res.add_trace(
                go.Scatter(x=list(range(len(residuals))), y=residuals,
                           mode="lines+markers", marker=dict(size=4, color="#9C27B0"),
                           line=dict(color="#9C27B0"), name="잔차"), row=1, col=1)
            fig_res.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)
            fig_res.add_trace(
                go.Histogram(x=residuals, nbinsx=max(8, n_test // 3),
                             marker_color="#1E88E5", opacity=0.8, name="분포"), row=1, col=2)
            qq = stats.probplot(residuals, dist="norm")
            lx = np.array([qq[0][0].min(), qq[0][0].max()])
            fig_res.add_trace(
                go.Scatter(x=qq[0][0], y=qq[0][1], mode="markers",
                           marker=dict(color="#FB8C00", size=5), name="샘플"), row=1, col=3)
            fig_res.add_trace(
                go.Scatter(x=lx, y=qq[1][1] + qq[1][0] * lx, mode="lines",
                           line=dict(color="red", dash="dash"), showlegend=False), row=1, col=3)
            fig_res.update_layout(height=380, showlegend=False, margin=dict(t=40, b=20))
            st.plotly_chart(fig_res, use_container_width=True)
            st.caption("잔차가 정규분포(Q-Q 직선)에 가깝고 평균 0이면 모델이 데이터를 잘 설명합니다.")

            # ── 미래 예측값 테이블 & 다운로드 ─────────────────────
            st.subheader("미래 예측값 테이블")
            fc_df = pd.DataFrame({
                "예측값":      pred_future.values.round(4),
                "하한 (95%)": ci_future.iloc[:, 0].values.round(4),
                "상한 (95%)": ci_future.iloc[:, 1].values.round(4),
            }, index=future_idx)

            col_tbl, col_dl = st.columns([3, 1])
            with col_tbl:
                st.dataframe(fc_df, use_container_width=True)
            with col_dl:
                st.download_button(
                    "예측 결과 CSV",
                    data=fc_df.to_csv().encode("utf-8-sig"),
                    file_name="forecast_result.csv", mime="text/csv",
                    use_container_width=True,
                )
                metrics_export = pd.DataFrame({
                    "지표":  ["MAE","MSE","RMSE","MAPE(%)","SMAPE(%)","MASE","RSFE","TS","R²","AIC","BIC"],
                    "모델값": [
                        round(metrics["MAE"],4),  round(metrics["MSE"],4),
                        round(metrics["RMSE"],4), round(metrics["MAPE"],2),
                        round(metrics["SMAPE"],2),round(metrics["MASE"],4),
                        round(metrics["RSFE"],4), round(metrics["TS"],4),
                        round(metrics["R2"],4),   round(fitted.aic,2), round(fitted.bic,2),
                    ],
                    "Naive값": [
                        round(naive_metrics["MAE"],4),  round(naive_metrics["MSE"],4),
                        round(naive_metrics["RMSE"],4), round(naive_metrics["MAPE"],2),
                        round(naive_metrics["SMAPE"],2),round(naive_metrics["MASE"],4),
                        round(naive_metrics["RSFE"],4), round(naive_metrics["TS"],4),
                        "—", "—", "—",
                    ],
                })
                st.download_button(
                    " 평가지표 CSV",
                    data=metrics_export.to_csv(index=False).encode("utf-8-sig"),
                    file_name="metrics.csv", mime="text/csv",
                    use_container_width=True,
                )

        except Exception as e:
            st.error(f"모델 실행 중 오류 발생: {e}")
            with st.expander("오류 상세"):
                st.code(traceback.format_exc())
