from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import yfinance as yf


def _normalize_yf_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.loc[:, ~out.columns.duplicated()]
    if hasattr(out.index, "tz") and out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    return out.dropna(subset=["Close"])


def fetch_ohlcv_with_macro(symbol: str, period: str = "2y") -> Tuple[pd.DataFrame, str]:
    used_symbol = symbol
    stock = _normalize_yf_df(yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False))
    if stock.empty and symbol.endswith(".NS"):
        alt = symbol.replace(".NS", ".BO")
        stock = _normalize_yf_df(yf.download(alt, period=period, interval="1d", auto_adjust=True, progress=False))
        if not stock.empty:
            used_symbol = alt
    if stock.empty:
        return pd.DataFrame(), used_symbol

    nifty = _normalize_yf_df(yf.download("^NSEI", period=period, interval="1d", auto_adjust=True, progress=False))
    vix = _normalize_yf_df(yf.download("^INDIAVIX", period=period, interval="1d", auto_adjust=True, progress=False))

    df = stock[["Open", "High", "Low", "Close", "Volume"]].copy()
    if not nifty.empty:
        df["Nifty_Close"] = nifty["Close"].reindex(df.index).ffill().bfill()
    else:
        df["Nifty_Close"] = df["Close"]

    if not vix.empty:
        df["IndiaVIX"] = vix["Close"].reindex(df.index).ffill().bfill()
    else:
        n_ret = df["Nifty_Close"].pct_change()
        df["IndiaVIX"] = (n_ret.rolling(20, min_periods=5).std() * np.sqrt(252) * 100.0).bfill().fillna(14.5)

    return df.dropna(subset=["Close"]), used_symbol


def kalman_local_linear_trend(prices: pd.Series) -> pd.DataFrame:
    y = np.log(np.maximum(prices.values.astype(float), 1e-6))
    n = len(y)
    diffs = np.diff(y)
    base_var = max(float(np.var(diffs)) if len(diffs) > 5 else 1e-4, 1e-6)

    F = np.array([[1.0, 1.0], [0.0, 0.96]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[base_var * 0.25, 0.0], [0.0, base_var * 0.06]])
    R = np.array([[base_var * 0.85]])

    x = np.array([y[0], 0.0])
    P = np.eye(2) * base_var * 4.0

    levels = np.zeros(n)
    vels = np.zeros(n)
    innov_z = np.zeros(n)

    for t in range(n):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        S = float((H @ P_pred @ H.T + R)[0, 0])
        innov = float(y[t] - (H @ x_pred)[0])
        K = (P_pred @ H.T) / max(S, 1e-10)
        x = x_pred + K.flatten() * innov
        P = (np.eye(2) - K @ H) @ P_pred
        levels[t] = x[0]
        vels[t] = x[1]
        innov_z[t] = innov / np.sqrt(max(S, 1e-10))

    out = pd.DataFrame(index=prices.index)
    out["kalman_price"] = np.exp(levels)
    out["kalman_level_gap"] = y - levels
    out["kalman_velocity"] = vels
    out["kalman_accel"] = pd.Series(vels, index=prices.index).diff().fillna(0.0)
    out["kalman_innov_z"] = innov_z
    return out


def engineer_v4_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str], pd.Series]:
    c = df["Close"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    o = df["Open"].astype(float)
    v = df["Volume"].astype(float).replace(0, np.nan).ffill().fillna(1.0)
    vix = df["IndiaVIX"].astype(float)
    nifty = df["Nifty_Close"].astype(float)

    f = pd.DataFrame(index=df.index)
    log_c = np.log(np.maximum(c, 1e-6))
    log_r1 = log_c.diff()

    for d in [1, 2, 3, 5, 10, 20, 60]:
        f[f"ret_{d}d"] = log_c.diff(d)
    f["mom_20_5_spread"] = f["ret_20d"] - f["ret_5d"]

    kf = kalman_local_linear_trend(c)
    f["kalman_level_gap"] = kf["kalman_level_gap"]
    f["kalman_velocity"] = kf["kalman_velocity"]
    f["kalman_accel"] = kf["kalman_accel"]
    f["kalman_innov_z"] = kf["kalman_innov_z"]

    sma5 = c.rolling(5).mean()
    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    f["sma5_ratio"] = c / sma5 - 1.0
    f["sma20_ratio"] = c / sma20 - 1.0
    f["sma50_ratio"] = c / sma50 - 1.0
    f["macd_norm"] = (ema12 - ema26) / c

    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    rs = up / down.replace(0, np.nan)
    f["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    low14 = l.rolling(14).min()
    high14 = h.rolling(14).max()
    f["stoch_k_14"] = (c - low14) / (high14 - low14).replace(0, np.nan)
    tp = (h + l + c) / 3.0
    tp_sma = tp.rolling(20).mean()
    tp_mad = (tp - tp_sma).abs().rolling(20).mean()
    f["cci_20"] = (tp - tp_sma) / (0.015 * tp_mad.replace(0, np.nan))

    f["vol_5d"] = log_r1.rolling(5).std() * np.sqrt(252)
    f["vol_20d"] = log_r1.rolling(20).std() * np.sqrt(252)
    f["vol_ratio_5_20"] = f["vol_5d"] / f["vol_20d"].replace(0, np.nan)
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    f["atr_14_pct"] = tr.rolling(14).mean() / c
    hl_log = np.log(np.maximum(h / np.maximum(l, 1e-6), 1.0))
    f["parkinson_vol_10d"] = np.sqrt((hl_log ** 2).rolling(10).mean() / (4.0 * np.log(2.0))) * np.sqrt(252)
    bb_std = c.rolling(20).std()
    f["bb_width_20"] = (4.0 * bb_std) / sma20
    f["bb_pos_20"] = (c - (sma20 - 2.0 * bb_std)) / (4.0 * bb_std).replace(0, np.nan)

    vol_mean20 = v.rolling(20).mean()
    vol_std20 = v.rolling(20).std().replace(0, np.nan)
    f["vol_z_20"] = (v - vol_mean20) / vol_std20
    obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
    f["obv_slope_10"] = obv.diff(10) / (vol_mean20 * 10.0).replace(0, np.nan)
    f["intraday_range_pct"] = (h - l) / c
    f["gap_open_pct"] = o / c.shift(1) - 1.0
    f["close_loc_in_range"] = (c - l) / (h - l).replace(0, np.nan)

    f["vix_level"] = vix
    f["vix_chg_5d"] = vix.pct_change(5)
    f["vix_z_60"] = (vix - vix.rolling(60).mean()) / vix.rolling(60).std().replace(0, np.nan)
    f["nifty_ret_5d"] = np.log(np.maximum(nifty, 1e-6)).diff(5)
    f["rel_strength_20d"] = f["ret_20d"] - np.log(np.maximum(nifty, 1e-6)).diff(20)

    down_r = log_r1.where(log_r1 < 0, 0.0)
    f["downside_vol_20d"] = down_r.rolling(20).std() * np.sqrt(252)
    f["skew_20d"] = log_r1.rolling(20).skew()
    dow = pd.Series(df.index.dayofweek, index=df.index)
    f["dow_sin"] = np.sin(2.0 * np.pi * dow / 5.0)
    f["dow_cos"] = np.cos(2.0 * np.pi * dow / 5.0)

    f = f.replace([np.inf, -np.inf], np.nan)
    return f, list(f.columns), kf["kalman_price"]


def classify_indiavix_regime(vix_series: pd.Series) -> Dict[str, Any]:
    vix_now = float(vix_series.iloc[-1])
    vix_5d_chg = float(vix_series.iloc[-1] - vix_series.iloc[-min(6, len(vix_series))])
    pct_rank = float((vix_series <= vix_now).mean() * 100.0)

    if vix_now < 13.0:
        label, color, vol_mult, df_penalty = "Low-Vol Calm (<13)", "#059669", 0.92, 0.0
    elif vix_now < 18.0:
        label, color, vol_mult, df_penalty = "Normal Expansion (13-18)", "#4F46E5", 1.00, 1.0
    elif vix_now < 24.0:
        label, color, vol_mult, df_penalty = "Elevated Caution (18-24)", "#D97706", 1.15, 3.0
    else:
        label, color, vol_mult, df_penalty = "Stress / Crisis (>24)", "#E11D48", 1.32, 5.0

    return {
        "vix_now": round(vix_now, 2),
        "vix_5d_chg": round(vix_5d_chg, 2),
        "vix_pct_rank": round(pct_rank, 1),
        "regime_label": label,
        "regime_color": color,
        "vol_mult": vol_mult,
        "df_penalty": df_penalty,
    }


def _build_base_models(random_state: int = 42):
    hgb = HistGradientBoostingRegressor(
        max_iter=140, max_depth=4, learning_rate=0.05,
        min_samples_leaf=15, l2_regularization=1.0, random_state=random_state,
    )
    rf = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=140, max_depth=6, min_samples_leaf=10, n_jobs=-1, random_state=random_state)),
    ])
    ridge = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("ridge", Ridge(alpha=12.0)),
    ])
    return hgb, rf, ridge


def _fit_predict_ensemble_with_conformal(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    vol_scale_train: pd.Series,
    vol_scale_eval: pd.Series,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(X_train)
    cal_len = max(20, min(60, int(n * 0.22)))
    sub_n = n - cal_len
    X_sub, y_sub = X_train.iloc[:sub_n], y_train.iloc[:sub_n]
    X_cal, y_cal = X_train.iloc[sub_n:], y_train.iloc[sub_n:]

    hgb, rf, ridge = _build_base_models()
    hgb.fit(X_sub, y_sub)
    rf.fit(X_sub, y_sub)
    ridge.fit(X_sub, y_sub)

    def blend(X_in: pd.DataFrame) -> np.ndarray:
        return 0.42 * hgb.predict(X_in) + 0.33 * rf.predict(X_in) + 0.25 * ridge.predict(X_in)

    base_cal = blend(X_cal)
    resid_cal = y_cal.values - base_cal

    meta_cols = ["kalman_velocity", "vix_z_60", "vol_ratio_5_20", "rsi_14", "nifty_ret_5d"]
    meta_cal = np.column_stack([base_cal, X_cal[meta_cols].fillna(0.0).values])
    resid_ridge = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=15.0))])
    resid_ridge.fit(meta_cal, resid_cal)

    cal_corr = base_cal + 0.5 * resid_ridge.predict(meta_cal)
    cal_vol = np.maximum(vol_scale_train.iloc[sub_n:].fillna(0.02).values, 0.005)
    norm_scores = np.abs(y_cal.values - cal_corr) / cal_vol
    n_c = len(norm_scores)
    q_lvl = min(0.99, np.ceil((n_c + 1) * 0.90) / n_c)
    q_90 = float(np.quantile(norm_scores, q_lvl))

    base_eval = blend(X_eval)
    meta_eval = np.column_stack([base_eval, X_eval[meta_cols].fillna(0.0).values])
    pred_eval = base_eval + 0.5 * resid_ridge.predict(meta_eval)
    eval_vol = np.maximum(vol_scale_eval.fillna(0.02).values, 0.005)
    half_band = q_90 * eval_vol

    rf_est = rf.named_steps["rf"]
    return pred_eval, pred_eval - half_band, pred_eval + half_band, rf_est.feature_importances_


def run_v4_prediction_engine(
    symbol: str,
    horizon: int = 5,
    n_sims: int = 1000,
    period: str = "2y",
) -> Dict[str, Any]:
    df, used_symbol = fetch_ohlcv_with_macro(symbol, period=period)
    if df.empty or len(df) < 85:
        return {"ok": False, "error": f"Insufficient historical OHLCV bars for {symbol} ({len(df)} bars).", "symbol": used_symbol}

    feats, feat_names, kalman_px = engineer_v4_features(df)
    regime = classify_indiavix_regime(df["IndiaVIX"])

    y_fwd = np.log(df["Close"].shift(-horizon) / df["Close"])
    vol_scale = (feats["vol_20d"].fillna(0.25) / np.sqrt(252.0)) * np.sqrt(horizon)

    valid = feats.notna().sum(axis=1) >= int(len(feat_names) * 0.70)
    train_mask = valid & y_fwd.notna() & np.isfinite(y_fwd)
    X_all = feats.loc[train_mask]
    y_all = y_fwd.loc[train_mask]
    vol_all = vol_scale.loc[train_mask]

    if len(X_all) < 70:
        return {"ok": False, "error": f"Clean feature rows too small ({len(X_all)}) for {used_symbol}.", "symbol": used_symbol}

    wf_records = []
    n_tot = len(X_all)
    n_folds = 4 if n_tot >= 160 else 2
    fold_test = max(12, int(n_tot * 0.11))
    start_train = max(70, n_tot - n_folds * (fold_test + horizon))

    for k in range(n_folds):
        tr_end = start_train + k * fold_test
        te_start = tr_end + horizon
        te_end = min(n_tot, te_start + fold_test)
        if te_end - te_start < 5:
            continue
        p_hat, lo_90, hi_90, _ = _fit_predict_ensemble_with_conformal(
            X_all.iloc[:tr_end], y_all.iloc[:tr_end],
            X_all.iloc[te_start:te_end], vol_all.iloc[:tr_end], vol_all.iloc[te_start:te_end],
        )
        te_idx = X_all.index[te_start:te_end]
        px_base = df["Close"].loc[te_idx].values
        for j, dt in enumerate(te_idx):
            act_r = float(y_all.iloc[te_start + j])
            wf_records.append({
                "date": dt,
                "actual_ret": act_r,
                "pred_ret": float(p_hat[j]),
                "lower_90_ret": float(lo_90[j]),
                "upper_90_ret": float(hi_90[j]),
                "actual_price": float(px_base[j] * np.exp(act_r)),
                "pred_price": float(px_base[j] * np.exp(p_hat[j])),
                "lower_90_price": float(px_base[j] * np.exp(lo_90[j])),
                "upper_90_price": float(px_base[j] * np.exp(hi_90[j])),
            })

    wf_df = pd.DataFrame(wf_records)
    if not wf_df.empty:
        dir_acc = float((np.sign(wf_df["pred_ret"]) == np.sign(wf_df["actual_ret"])).mean() * 100.0)
        mae_pct = float(mean_absolute_error(wf_df["actual_ret"] * 100.0, wf_df["pred_ret"] * 100.0))
        rmse_pct = float(np.sqrt(mean_squared_error(wf_df["actual_ret"] * 100.0, wf_df["pred_ret"] * 100.0)))
        r2_val = float(r2_score(wf_df["actual_ret"], wf_df["pred_ret"]))
        ic_val = float(np.corrcoef(wf_df["pred_ret"], wf_df["actual_ret"])[0, 1]) if wf_df["pred_ret"].std() > 1e-8 else 0.0
        cov_90 = float(((wf_df["actual_ret"] >= wf_df["lower_90_ret"]) & (wf_df["actual_ret"] <= wf_df["upper_90_ret"])).mean() * 100.0)
        strat_rets = np.sign(wf_df["pred_ret"]) * wf_df["actual_ret"]
        sharpe = float((strat_rets.mean() / max(strat_rets.std(), 1e-6)) * np.sqrt(252.0 / horizon))
    else:
        dir_acc, mae_pct, rmse_pct, r2_val, ic_val, cov_90, sharpe = 50.0, 0.0, 0.0, 0.0, 0.0, 90.0, 0.0

    X_latest = feats.iloc[[-1]]
    vol_latest = vol_scale.iloc[[-1]]
    pred_ret, lo_ret, hi_ret, feat_imp = _fit_predict_ensemble_with_conformal(
        X_all, y_all, X_latest, vol_all, vol_latest
    )
    pred_log_h, lo_log_h, hi_log_h = float(pred_ret[0]), float(lo_ret[0]), float(hi_ret[0])

    last_price = float(df["Close"].iloc[-1])
    target_price = float(last_price * np.exp(pred_log_h))
    conformal_low = float(last_price * np.exp(lo_log_h))
    conformal_high = float(last_price * np.exp(hi_log_h))

    h_steps = np.arange(0, horizon + 1)
    frac = h_steps / float(horizon)
    sqrt_frac = np.sqrt(frac)
    conformal_path = last_price * np.exp(pred_log_h * frac)
    half_w = 0.5 * (hi_log_h - lo_log_h)
    conformal_lo_path = last_price * np.exp(pred_log_h * frac - half_w * sqrt_frac)
    conformal_hi_path = last_price * np.exp(pred_log_h * frac + half_w * sqrt_frac)

    hist_daily = np.log(df["Close"].pct_change().dropna() + 1.0).tail(252)
    try:
        fitted_df, _, _ = stats.t.fit(hist_daily.values)
        t_df = float(np.clip(fitted_df - regime["df_penalty"], 3.5, 25.0))
    except Exception:
        t_df = max(4.0, 10.0 - regime["df_penalty"])

    daily_vol = float(feats["vol_20d"].iloc[-1] / np.sqrt(252.0)) if pd.notna(feats["vol_20d"].iloc[-1]) else float(hist_daily.std())
    daily_vol = max(daily_vol * regime["vol_mult"], 0.004)
    mu_daily = pred_log_h / float(horizon)

    rng = np.random.default_rng(42)
    raw_t = rng.standard_t(df=t_df, size=(n_sims, horizon))
    norm_shocks = raw_t / np.sqrt(t_df / (t_df - 2.0))
    daily_sim_rets = mu_daily + daily_vol * norm_shocks
    mc_paths = np.column_stack([
        np.full(n_sims, last_price),
        last_price * np.exp(np.cumsum(daily_sim_rets, axis=1)),
    ])
    term_rets_pct = (mc_paths[:, -1] / last_price - 1.0) * 100.0
    var_5_pct = float(np.percentile(term_rets_pct, 5))
    tail = term_rets_pct[term_rets_pct <= var_5_pct]
    cvar_5_pct = float(tail.mean()) if len(tail) > 0 else var_5_pct
    cvar_5_price = float(last_price * (1.0 + cvar_5_pct / 100.0))
    prob_up = float((term_rets_pct > 0).mean() * 100.0)

    top_feats = pd.DataFrame({"feature": feat_names, "importance": feat_imp}).sort_values("importance", ascending=False).head(12).reset_index(drop=True)
    future_dates = pd.bdate_range(start=df.index[-1], periods=horizon + 1)

    return {
        "ok": True,
        "symbol": used_symbol,
        "n_features": len(feat_names),
        "n_bars": len(df),
        "horizon": horizon,
        "last_date": df.index[-1],
        "last_price": round(last_price, 2),
        "target_price": round(target_price, 2),
        "pred_ret_pct": round((target_price / last_price - 1.0) * 100.0, 2),
        "conformal_low": round(conformal_low, 2),
        "conformal_high": round(conformal_high, 2),
        "regime": regime,
        "kalman_df": pd.DataFrame({
            "date": df.index,
            "close": df["Close"].values,
            "kalman_price": kalman_px.values,
            "kalman_velocity": feats["kalman_velocity"].values,
            "rsi_14": feats["rsi_14"].values,
            "vol_z_20": feats["vol_z_20"].values,
        }),
        "future_dates": future_dates,
        "conformal_path": conformal_path,
        "conformal_lo_path": conformal_lo_path,
        "conformal_hi_path": conformal_hi_path,
        "mc_paths": mc_paths,
        "mc_t_df": round(t_df, 2),
        "mc_var_5_pct": round(var_5_pct, 2),
        "mc_cvar_5_pct": round(cvar_5_pct, 2),
        "mc_cvar_5_price": round(cvar_5_price, 2),
        "mc_prob_up": round(prob_up, 1),
        "wf_df": wf_df,
        "wf_metrics": {
            "directional_accuracy": round(dir_acc, 1),
            "mae_pct": round(mae_pct, 2),
            "rmse_pct": round(rmse_pct, 2),
            "r2": round(r2_val, 3),
            "ic": round(ic_val, 3),
            "conformal_90_coverage": round(cov_90, 1),
            "sharpe": round(sharpe, 2),
        },
        "top_features": top_feats,
        "market_snapshot": {
            "ret_1d": round(float((df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1.0) * 100.0), 2),
            "ret_5d": round(float((df["Close"].iloc[-1] / df["Close"].iloc[-min(6, len(df))] - 1.0) * 100.0), 2),
            "kalman_vel": float(feats["kalman_velocity"].iloc[-1]),
            "vol_z_20": float(feats["vol_z_20"].iloc[-1]) if pd.notna(feats["vol_z_20"].iloc[-1]) else 0.0,
            "rsi_14": float(feats["rsi_14"].iloc[-1]) if pd.notna(feats["rsi_14"].iloc[-1]) else 50.0,
        },
    }


def plot_kalman_conformal_chart(res: Dict[str, Any]) -> go.Figure:
    kdf = res["kalman_df"].tail(110)
    fdates = res["future_dates"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["close"], name="Close Price (₹)", line=dict(color="#0F172A", width=2.1)))
    fig.add_trace(go.Scatter(x=kdf["date"], y=kdf["kalman_price"], name="Kalman Filtered Trend", line=dict(color="#4F46E5", width=2.0, dash="dot")))
    fig.add_trace(go.Scatter(
        x=list(fdates) + list(fdates)[::-1],
        y=list(res["conformal_hi_path"]) + list(res["conformal_lo_path"])[::-1],
        fill="toself", fillcolor="rgba(79,70,229,0.14)", line=dict(color="rgba(255,255,255,0)"), name="Split Conformal 90% Band",
    ))
    fig.add_trace(go.Scatter(x=fdates, y=res["conformal_path"], name=f"v4.0 Corrected Forecast ({res['horizon']}D)", line=dict(color="#059669", width=2.6)))
    fig.update_layout(
        template="plotly_white", height=430,
        title=f"{res['symbol']} — Kalman State Filter & Split Conformal 90% Forecast",
        yaxis_title="Price (₹)", paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), margin=dict(l=12, r=12, t=54, b=14),
    )
    return fig


def plot_monte_carlo_fan_chart(res: Dict[str, Any]) -> go.Figure:
    paths = res["mc_paths"]
    fdates = res["future_dates"]
    p05, _, p25, p50, p75, _, p95 = np.percentile(paths, [5, 10, 25, 50, 75, 90, 95], axis=0)
    term_rets = (paths[:, -1] / res["last_price"] - 1.0) * 100.0

    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], subplot_titles=("1,000-Path Student-t Fan Chart", "Terminal Return & CVaR 5%"))
    for idx in range(min(35, paths.shape[0])):
        fig.add_trace(go.Scatter(x=fdates, y=paths[idx], mode="lines", line=dict(color="rgba(100,116,139,0.10)", width=1), showlegend=False, hoverinfo="skip"), row=1, col=1)
    for lo, hi, fill_c, nm in [(p05, p95, "rgba(99,102,241,0.13)", "5th-95th Fan"), (p25, p75, "rgba(79,70,229,0.24)", "25th-75th IQR")]:
        fig.add_trace(go.Scatter(x=list(fdates) + list(fdates)[::-1], y=list(hi) + list(lo)[::-1], fill="toself", fillcolor=fill_c, line=dict(color="rgba(0,0,0,0)"), name=nm), row=1, col=1)
    fig.add_trace(go.Scatter(x=fdates, y=p50, name="MC Median Path", line=dict(color="#0F172A", width=2.4)), row=1, col=1)
    fig.add_hline(y=res["mc_cvar_5_price"], line_dash="dash", line_color="#E11D48", annotation_text=f"CVaR 5%: ₹{res['mc_cvar_5_price']:,.1f}", row=1, col=1)
    fig.add_trace(go.Histogram(x=term_rets, nbinsx=36, marker_color="rgba(79,70,229,0.65)", name="Terminal Returns %"), row=1, col=2)
    fig.add_vline(x=res["mc_var_5_pct"], line_dash="dot", line_color="#D97706", annotation_text=f"VaR 5% ({res['mc_var_5_pct']:+.1f}%)", row=1, col=2)
    fig.add_vline(x=res["mc_cvar_5_pct"], line_dash="dash", line_color="#E11D48", annotation_text=f"CVaR 5% ({res['mc_cvar_5_pct']:+.1f}%)", row=1, col=2)
    fig.update_layout(template="plotly_white", height=400, paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)", margin=dict(l=12, r=12, t=48, b=14), legend=dict(orientation="h", y=-0.16))
    return fig


def plot_walk_forward_chart(res: Dict[str, Any]) -> go.Figure:
    wf = res["wf_df"]
    fig = go.Figure()
    if wf.empty:
        fig.update_layout(title="Walk-Forward Validation: Insufficient OOS samples", height=320)
        return fig
    fig.add_trace(go.Scatter(x=list(wf["date"]) + list(wf["date"])[::-1], y=list(wf["upper_90_price"]) + list(wf["lower_90_price"])[::-1], fill="toself", fillcolor="rgba(16,185,129,0.13)", line=dict(color="rgba(0,0,0,0)"), name="OOS 90% Conformal Band"))
    fig.add_trace(go.Scatter(x=wf["date"], y=wf["actual_price"], name="Realized Price", line=dict(color="#0F172A", width=2.0)))
    fig.add_trace(go.Scatter(x=wf["date"], y=wf["pred_price"], name="Walk-Forward Predicted", line=dict(color="#4F46E5", width=1.9, dash="dash")))
    fig.update_layout(template="plotly_white", height=360, title="Purged Walk-Forward Out-of-Sample Accuracy", yaxis_title="Price (₹)", paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)", margin=dict(l=12, r=12, t=46, b=14), legend=dict(orientation="h", y=1.04))
    return fig


def analyze_event_deeply(event: Dict[str, Any], pred_res: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    headline = str(event.get("headline", ""))
    summary = str(event.get("summary", headline))
    category = str(event.get("category", "Corporate Filing"))
    source = str(event.get("source", "Market Wire"))
    ts = str(event.get("timestamp_label", "Today"))
    sent_score = float(event.get("sentiment_score", 0.0))
    full_text = f"{headline}. {summary}"

    rupee_amounts = re.findall(r"₹\s?[\d,]+(?:\.\d+)?\s?(?:Cr|Crore|Lakh|lakhs|crores|K)?", full_text, re.I)
    pct_mentions = re.findall(r"[+-]?\d+(?:\.\d+)?%", full_text)
    reg_refs = re.findall(r"\b(?:SEBI|Regulation\s?\d+[A-Z]?|Section\s?\d+[A-Z]*|u/s\s?\d+[A-Z]*|NCLT|Bombay HC|High Court|GST|Income Tax|RBI|MoD|IAF|LODR|PIT|NCDs?)\b", full_text, re.I)
    verified_facts = [
        f"Source & Timestamp: {source} ({ts}) — {event.get('provenance', 'Live Feed')}",
        f"Primary Subject: {event.get('company', 'Issuer')} ({event.get('yf_symbol', '^NSEI')}) under {category}",
    ]
    if rupee_amounts:
        verified_facts.append(f"Financial Quantum Cited: {', '.join(dict.fromkeys(rupee_amounts))}")
    if pct_mentions:
        verified_facts.append(f"Quantitative Ratios / Price Moves: {', '.join(dict.fromkeys(pct_mentions))}")
    if reg_refs:
        verified_facts.append(f"Regulatory / Statutory Anchors: {', '.join(dict.fromkeys(reg_refs))}")

    regulators = sorted(set(re.findall(r"\b(?:SEBI|NCLT|Bombay HC|RBI|MoD|IAF|GST|Income Tax Dept|Power Grid|RSPCB|BSE|NSE)\b", full_text, re.I)))
    brokers = sorted(set(re.findall(r"\b(?:Nomura|Avendus|Motilal Oswal|Jefferies|JM Financial|Mirae Asset|CLSA|Morgan Stanley)\b", full_text, re.I)))
    instruments = sorted(set(re.findall(r"\b(?:NCDs?|Equity|Block Deal|Substation|Missile|JV|Buyback|GST Demand|SCN|Order|LoI)\b", full_text, re.I)))
    entities = {
        "Issuer / Ticker": f"{event.get('company', 'N/A')} ({event.get('yf_symbol', 'N/A')})",
        "Sector": str(event.get("sector", "Diversified")),
        "Regulators & Counterparties": ", ".join(regulators) if regulators else "Exchange / Corporate Counterparty",
        "Brokerages / Analysts": ", ".join(brokers) if brokers else "None cited",
        "Instruments / Mechanisms": ", ".join(instruments) if instruments else category,
    }

    low = full_text.lower()
    if "tax" in category.lower() or "penalty" in low or "gst" in low:
        if "stays" in low or "dropped" in low:
            chain = [
                "1st Order (Immediate): Contingent liability overhang shrinks or is legally stayed; sharp relief re-rating of risk premium.",
                "2nd Order (Quarterly): No immediate cash outflow; audit provisions & credit-rating stability preserved.",
                "3rd Order (Structural): Litigation timeline shifts to CIT(A)/Appellate tribunal; valuation discount normalizes toward sector median.",
            ]
        else:
            chain = [
                "1st Order (Immediate): Headline tax/GST SCN triggers risk-off knee-jerk and short-term volatility expansion.",
                "2nd Order (Quarterly): Contingent liability disclosure rises; legal/appeal deposit (7.5-10%) affects free cash.",
                "3rd Order (Structural): Unless upheld at tribunal/HC, core EBITDA power stays intact if management guides no material impact.",
            ]
    elif any(k in low for k in ["order", "loi", "bags", "wins", "expands", "missile"]):
        chain = [
            "1st Order (Immediate): Book-to-bill ratio and multi-year revenue visibility expand, attracting institutional momentum flows.",
            "2nd Order (Quarterly): Execution ramp lifts capacity utilization & operating leverage, though working-capital needs rise.",
            "3rd Order (Structural): Strengthens moat in defence/grid/capex cycle, supporting higher forward EV/EBITDA multiples.",
        ]
    elif "brokerage" in category.lower() or any(k in low for k in ["buy call", "target", "nomura", "avendus"]):
        chain = [
            "1st Order (Immediate): Institutional desk circulation drives opening-session volume & gap sensitivity.",
            "2nd Order (Quarterly): Earnings revision narrative anchors consensus FY27 EPS & margin expectations.",
            "3rd Order (Structural): Sustained re-rating depends on delivery of guided revenue/margin milestones in next 2 quarters.",
        ]
    else:
        chain = [
            "1st Order (Immediate): Liquidity & price discovery adjust to Regulation 30 / corporate capital structure update.",
            "2nd Order (Quarterly): Balance-sheet leverage, governance perception, or peer sentiment recalibrates.",
            "3rd Order (Structural): Long-term compounding hinges on capital allocation ROIC and minority shareholder alignment.",
        ]

    contradictions: List[str] = []
    c_score = 10
    if pred_res and pred_res.get("ok"):
        snap = pred_res["market_snapshot"]
        r1, r5, kvel, vol_z = snap["ret_1d"], snap["ret_5d"], snap["kalman_vel"], snap["vol_z_20"]
        vix_now, model_ret = pred_res["regime"]["vix_now"], pred_res["pred_ret_pct"]
        if sent_score > 0.12 and (r1 < -1.0 or r5 < -2.0):
            c_score += 38
            contradictions.append(f"Bullish Headline vs Bearish Tape: Sentiment {sent_score:+.2f}, yet stock is {r1:+.2f}% (1D) / {r5:+.2f}% (5D).")
        if sent_score < -0.12 and (r1 > 0.8 or r5 > 1.5):
            c_score += 34
            contradictions.append(f"Bearish Headline vs Resilient Tape: Negative news ({sent_score:+.2f}) met with {r1:+.2f}% (1D) / {r5:+.2f}% (5D) strength.")
        if sent_score > 0.12 and kvel < -0.001:
            c_score += 20
            contradictions.append("Kalman Velocity Divergence: Positive headline against negative Kalman trend velocity.")
        if sent_score > 0.12 and model_ret < -0.5:
            c_score += 22
            contradictions.append(f"Quant Model Divergence: v4.0 ensemble projects {model_ret:+.2f}% over {pred_res['horizon']}D.")
        if vix_now >= 18.0:
            c_score += 12
            contradictions.append(f"Elevated ^INDIAVIX ({vix_now}): Macro volatility can override single-stock catalysts.")
        if abs(vol_z) > 1.8:
            contradictions.append(f"Abnormal Volume Confirmation (Z={vol_z:+.2f}): Institutional participation is actively repricing this event.")
    else:
        contradictions.append("Live yfinance quant tape unavailable for this symbol; contradiction score reflects text consistency.")

    if not contradictions:
        contradictions.append("Narrative & Tape Aligned: News polarity, Kalman velocity, and v4.0 ensemble direction agree.")

    c_score = min(100, c_score)
    stance = "Strong Contradiction" if c_score >= 60 else "Mild Divergence" if c_score >= 30 else "Narrative-Tape Aligned"

    if pred_res and pred_res.get("ok"):
        px, lo, hi, tgt, cvar_p, h_days = pred_res["last_price"], pred_res["conformal_low"], pred_res["conformal_high"], pred_res["target_price"], pred_res["mc_cvar_5_price"], pred_res["horizon"]
        scenarios = pd.DataFrame([
            {"Scenario": "Bull Case", "Prob %": "25%" if sent_score <= 0 else "35%", "Horizon": f"{h_days}D", "Target Range": f"₹{tgt:,.2f} - ₹{hi:,.2f}", "Implied Move": f"{(hi / px - 1) * 100:+.2f}%", "Trigger": "Volume follow-through (Z > 1.5), legal/order clarity, VIX cooling."},
            {"Scenario": "Base Case", "Prob %": "50%" if sent_score <= 0 else "45%", "Horizon": f"{h_days}D", "Target Range": f"₹{lo:,.2f} - ₹{tgt:,.2f}", "Implied Move": f"{(tgt / px - 1) * 100:+.2f}%", "Trigger": "Absorbed within Kalman trend and Split Conformal 90% envelope."},
            {"Scenario": "Bear Case", "Prob %": "25%" if sent_score <= 0 else "20%", "Horizon": f"{h_days}D", "Target Range": f"₹{cvar_p:,.2f} - ₹{lo:,.2f}", "Implied Move": f"{(cvar_p / px - 1) * 100:+.2f}% (CVaR 5%)", "Trigger": "Adverse regulatory order, margin squeeze, or ^INDIAVIX > 20."},
        ])
    else:
        scenarios = pd.DataFrame([
            {"Scenario": "Bull Case", "Prob %": "30%", "Horizon": "5D", "Target Range": "+3% to +8%", "Implied Move": "+5.5%", "Trigger": "Positive execution / stay confirmation"},
            {"Scenario": "Base Case", "Prob %": "45%", "Horizon": "5D", "Target Range": "-1.5% to +2.5%", "Implied Move": "+0.5%", "Trigger": "Range-bound absorption"},
            {"Scenario": "Bear Case", "Prob %": "25%", "Horizon": "5D", "Target Range": "-3% to -7%", "Implied Move": "-5.0%", "Trigger": "Materiality shock or sector selloff"},
        ])

    unknowns = [
        "Exact quarterly P&L / EBITDA margin impact not yet audited in exchange filing.",
        "Counterparty execution timelines or appellate court / NCLT / SEBI disposal dates remain open.",
    ]
    if "tax" in category.lower() or "gst" in low:
        unknowns.append("Pre-deposit requirement for appeal and final adjudication penalty waiver probability are unquantified.")
    if "jv" in low or "calls off" in low:
        unknowns.append("Long-term technology licensing fee terms and capex payback schedule post-JV termination need management call clarity.")
    if pred_res and pred_res.get("ok") and pred_res["wf_metrics"]["directional_accuracy"] < 52.0:
        unknowns.append(f"Walk-forward hit rate is modest ({pred_res['wf_metrics']['directional_accuracy']}%), indicating noisy event-driven price action.")

    return {
        "verified_facts": verified_facts,
        "entities": entities,
        "transmission_chain": chain,
        "contradiction_score": c_score,
        "contradiction_stance": stance,
        "contradictions": contradictions,
        "scenarios": scenarios,
        "risks_unknowns": unknowns,
    }
