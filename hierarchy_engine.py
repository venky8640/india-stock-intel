from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

NSE_TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "Financials & NBFCs": {
        "Private & PSU Banks": ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "AXISBANK.NS", "YESBANK.NS"],
        "NBFCs & Housing Finance": ["IIFL.NS", "MUTHOOTFIN.NS", "SHRIRAMFIN.NS", "CHOLAFIN.NS", "IRFC.NS", "EDELWEISS.NS"],
        "Life Insurance": ["LICI.NS", "ICICIPRULI.NS"],
    },
    "IT & Digital Tech": {
        "IT Services & AI": ["TCS.NS", "INFY.NS", "HCLTECH.NS", "WIPRO.NS"],
        "Telecom & Networking": ["BHARTIARTL.NS", "TEJASNET.NS"],
    },
    "Industrials, Defence & Infra": {
        "Defence & Aerospace": ["BDL.NS", "HAL.NS", "BEL.NS", "PREMEXPLN.NS"],
        "Power, Grid & Railways": ["CGPOWER.NS", "KEC.NS", "SPMLINFRA.NS", "RVNL.NS", "IRCON.NS", "AZAD.NS"],
    },
    "Auto & Manufacturing": {
        "Auto OEMs & CV": ["TATAMOTORS.NS", "ASHOKLEY.NS", "M&M.NS"],
        "Auto Ancillaries & EMS": ["MINDACORP.NS", "DIXON.NS", "BOSCHLTD.NS"],
    },
    "Metals, Energy & Chemicals": {
        "Metals & Conglomerates": ["HINDALCO.NS", "TATASTEEL.NS", "ADANIENT.NS"],
        "Oil, Gas & Chemicals": ["RELIANCE.NS", "IOC.NS", "VINATIORGA.NS", "JSWCEMENT.NS"],
    },
    "Consumer, Hospitality & Media": {
        "Consumer & Hospitality": ["ETERNAL.NS", "INDHOTEL.NS", "GILLETTE.NS"],
        "Media & Agri": ["NDTV.NS", "EIDPARRY.NS", "DBOL.NS"],
    },
    "Real Estate & Pharma": {
        "Real Estate": ["DLF.NS", "ARVSMART.NS"],
        "Pharma & Healthcare": ["SUNPHARMA.NS", "GLAND.NS"],
    },
}


def _flatten_taxonomy(events_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    known_tickers = set()
    for sector, industries in NSE_TAXONOMY.items():
        for industry, tickers in industries.items():
            for t in tickers:
                known_tickers.add(t)
                rows.append({
                    "market": "NSE India Universe",
                    "sector": sector,
                    "industry": industry,
                    "ticker": t,
                    "label": t.replace(".NS", "").replace(".BO", ""),
                })

    if events_df is not None and not events_df.empty:
        for _, r in events_df.iterrows():
            sym = str(r.get("yf_symbol", "")).strip()
            if sym and sym != "^NSEI" and sym not in known_tickers:
                known_tickers.add(sym)
                sec = str(r.get("sector", "Real Estate & Pharma"))
                if sec not in NSE_TAXONOMY:
                    sec = "Industrials, Defence & Infra" if "Infra" in sec else "Consumer, Hospitality & Media"
                rows.append({
                    "market": "NSE India Universe",
                    "sector": sec,
                    "industry": str(r.get("category", "Live Event Movers")),
                    "ticker": sym,
                    "label": sym.replace(".NS", "").replace(".BO", ""),
                })
    return pd.DataFrame(rows)


def fetch_nse_hierarchy_data(events_df: pd.DataFrame) -> pd.DataFrame:
    base = _flatten_taxonomy(events_df)
    tickers = base["ticker"].unique().tolist()

    raw = pd.DataFrame()
    try:
        raw = yf.download(
            tickers=tickers,
            period="3mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
    except Exception:
        raw = pd.DataFrame()

    event_stats: Dict[str, Tuple[int, float]] = {}
    if events_df is not None and not events_df.empty:
        grp = events_df.groupby("yf_symbol").agg(
            cnt=("headline", "count"),
            sent=("sentiment_score", "mean"),
        )
        for sym, row in grp.iterrows():
            event_stats[sym] = (int(row["cnt"]), float(row["sent"]))

    metrics = []
    for _, row in base.iterrows():
        sym = row["ticker"]
        close_s = pd.Series(dtype=float)
        vol_s = pd.Series(dtype=float)
        if not raw.empty:
            try:
                if isinstance(raw.columns, pd.MultiIndex) and sym in raw.columns.get_level_values(0):
                    sub = raw[sym].dropna(how="all")
                elif not isinstance(raw.columns, pd.MultiIndex) and len(tickers) == 1:
                    sub = raw.dropna(how="all")
                else:
                    sub = pd.DataFrame()
                if not sub.empty and "Close" in sub.columns:
                    close_s = sub["Close"].dropna()
                    vol_s = sub["Volume"].dropna() if "Volume" in sub.columns else pd.Series(dtype=float)
            except Exception:
                pass

        if len(close_s) >= 2:
            last_px = float(close_s.iloc[-1])
            ret_1d = float((close_s.iloc[-1] / close_s.iloc[-2] - 1.0) * 100.0)
            ret_5d = float((close_s.iloc[-1] / close_s.iloc[-min(6, len(close_s))] - 1.0) * 100.0)
            ret_20d = float((close_s.iloc[-1] / close_s.iloc[-min(21, len(close_s))] - 1.0) * 100.0)
            rets = close_s.pct_change().dropna()
            ann_vol = float(rets.tail(20).std() * np.sqrt(252) * 100.0) if len(rets) >= 5 else 22.0
            avg_vol = float(vol_s.tail(20).mean()) if len(vol_s) >= 5 else 1e5
            dollar_vol_cr = max(1.0, (last_px * avg_vol) / 1e7)
            spark = [round(float(x), 2) for x in close_s.tail(20).tolist()]
        else:
            last_px, ret_1d, ret_5d, ret_20d, ann_vol, dollar_vol_cr = 0.0, 0.0, 0.0, 0.0, 20.0, 5.0
            spark = []

        for val_name in ("last_px", "ret_1d", "ret_5d", "ret_20d", "ann_vol", "dollar_vol_cr"):
            pass
        if not np.isfinite(ret_1d): ret_1d = 0.0
        if not np.isfinite(ret_5d): ret_5d = 0.0
        if not np.isfinite(ret_20d): ret_20d = 0.0
        if not np.isfinite(ann_vol): ann_vol = 20.0
        if not np.isfinite(dollar_vol_cr): dollar_vol_cr = 5.0

        ev_cnt, avg_sent = event_stats.get(sym, (0, 0.0))
        weight_score = max(4.0, float(np.log1p(dollar_vol_cr) * 10.0 + ev_cnt * 12.0))
        metrics.append({
            "last_price": round(last_px, 2),
            "ret_1d": round(ret_1d, 2),
            "ret_5d": round(ret_5d, 2),
            "ret_20d": round(ret_20d, 2),
            "ann_vol_20d": round(ann_vol, 2),
            "dollar_volume_cr": round(dollar_vol_cr, 2),
            "event_count": ev_cnt,
            "avg_sentiment": round(avg_sent, 3),
            "weight_score": round(weight_score, 2),
            "sparkline": spark,
        })

    return pd.concat([base.reset_index(drop=True), pd.DataFrame(metrics)], axis=1)


def _style_plotly(fig: go.Figure, height: int = 600) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=14, r=14, t=42, b=14),
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="rgba(255,255,255,0.0)",
        font=dict(family="Inter, system-ui, sans-serif", color="#0F172A", size=12),
    )
    return fig


def build_sankey_figure(df: pd.DataFrame, color_metric: str = "ret_1d") -> go.Figure:
    top_tickers = df.sort_values(["event_count", "weight_score"], ascending=False).head(26)
    labels: List[str] = []
    node_idx: Dict[str, int] = {}

    def get_id(name: str) -> int:
        if name not in node_idx:
            node_idx[name] = len(labels)
            labels.append(name)
        return node_idx[name]

    sources, targets, values, link_colors = [], [], [], []

    for sec, grp in top_tickers.groupby("sector"):
        sources.append(get_id("NSE India Universe"))
        targets.append(get_id(sec))
        values.append(float(grp["weight_score"].sum()))
        val = float(grp[color_metric].mean())
        link_colors.append("rgba(16,185,129,0.34)" if val > 0.1 else "rgba(244,63,94,0.34)" if val < -0.1 else "rgba(99,102,241,0.28)")

    for (sec, ind), grp in top_tickers.groupby(["sector", "industry"]):
        sources.append(get_id(sec))
        targets.append(get_id(ind))
        values.append(float(grp["weight_score"].sum()))
        val = float(grp[color_metric].mean())
        link_colors.append("rgba(16,185,129,0.30)" if val > 0.1 else "rgba(244,63,94,0.30)" if val < -0.1 else "rgba(148,163,184,0.30)")

    for _, r in top_tickers.iterrows():
        sources.append(get_id(r["industry"]))
        targets.append(get_id(f"{r['label']} ({r['ret_1d']:+.1f}%)"))
        values.append(float(r["weight_score"]))
        val = float(r[color_metric])
        link_colors.append("rgba(5,150,105,0.45)" if val > 0 else "rgba(225,29,72,0.45)" if val < 0 else "rgba(100,116,139,0.35)")

    node_colors = ["#4F46E5" if i == 0 else "#334155" for i in range(len(labels))]
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(
            pad=14,
            thickness=16,
            line=dict(color="rgba(255,255,255,0.85)", width=1.2),
            label=labels,
            color=node_colors,
        ),
        link=dict(source=sources, target=targets, value=values, color=link_colors),
    ))
    fig.update_layout(title="NSE Capital & News-Flow Sankey (Market -> Sector -> Industry -> Ticker)")
    return _style_plotly(fig, height=620)


def build_sunburst_figure(df: pd.DataFrame, color_metric: str = "ret_1d") -> go.Figure:
    fig = px.sunburst(
        df,
        path=["market", "sector", "industry", "label"],
        values="weight_score",
        color=color_metric,
        color_continuous_scale=["#E11D48", "#E2E8F0", "#059669"],
        color_continuous_midpoint=0.0,
        hover_data={"last_price": ":.2f", "ret_1d": ":+.2f", "ret_5d": ":+.2f", "event_count": True},
        title=f"NSE Hierarchy Sunburst (Colored by {color_metric})",
    )
    fig.update_traces(textinfo="label+percent parent")
    return _style_plotly(fig, height=620)


def build_treemap_figure(df: pd.DataFrame, color_metric: str = "ret_1d") -> go.Figure:
    fig = px.treemap(
        df,
        path=["market", "sector", "industry", "label"],
        values="weight_score",
        color=color_metric,
        color_continuous_scale=["#E11D48", "#F1F5F9", "#059669"],
        color_continuous_midpoint=0.0,
        hover_data={"last_price": ":.2f", "ret_1d": ":+.2f", "ret_5d": ":+.2f", "ann_vol_20d": ":.1f", "event_count": True},
        title=f"NSE Hierarchy Treemap (Size: Liquidity+Event Weight | Color: {color_metric})",
    )
    fig.update_traces(marker=dict(line=dict(width=1.4, color="rgba(255,255,255,0.85)")))
    return _style_plotly(fig, height=620)


def build_icicle_figure(df: pd.DataFrame, color_metric: str = "ret_1d") -> go.Figure:
    fig = px.icicle(
        df,
        path=["market", "sector", "industry", "label"],
        values="weight_score",
        color=color_metric,
        color_continuous_scale=["#E11D48", "#E2E8F0", "#059669"],
        color_continuous_midpoint=0.0,
        hover_data={"last_price": ":.2f", "ret_1d": ":+.2f", "ret_5d": ":+.2f", "event_count": True},
        title=f"NSE Structural Icicle Partition ({color_metric})",
    )
    return _style_plotly(fig, height=620)


def render_accordion_tree(df: pd.DataFrame, events_df: pd.DataFrame) -> Optional[str]:
    selected = None
    for sector, sec_grp in df.groupby("sector"):
        sec_ret = sec_grp["ret_1d"].mean()
        sec_ev = int(sec_grp["event_count"].sum())
        badge = f"{sec_ret:+.2f}% | {len(sec_grp)} stocks | {sec_ev} live events"
        with st.expander(f"{sector}  —  ({badge})", expanded=(sec_ev > 0)):
            for industry, ind_grp in sec_grp.groupby("industry"):
                st.markdown(f"**{industry}** (`{ind_grp['ret_1d'].mean():+.2f}%` avg 1D)")
                cols = st.columns(min(4, max(1, len(ind_grp))))
                for idx, (_, row) in enumerate(ind_grp.iterrows()):
                    col = cols[idx % len(cols)]
                    delta_clr = "#059669" if row["ret_1d"] >= 0 else "#E11D48"
                    ev_tag = f" | {int(row['event_count'])} news" if row["event_count"] > 0 else ""
                    with col:
                        st.markdown(
                            f"<div class='glass-mini'>"
                            f"<b>{row['label']}</b> <span style='color:{delta_clr};font-weight:700;'>{row['ret_1d']:+.2f}%</span><br/>"
                            f"<span style='font-size:0.80rem;color:#475569;'>₹{row['last_price']:,.2f} | 5D {row['ret_5d']:+.1f}%{ev_tag}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                        if st.button(f"Predict {row['label']}", key=f"tree_{row['ticker']}_{idx}", use_container_width=True):
                            selected = row["ticker"]
            if events_df is not None and not events_df.empty:
                sec_news = events_df[events_df["yf_symbol"].isin(sec_grp["ticker"])]
                if not sec_news.empty:
                    for _, nr in sec_news.head(3).iterrows():
                        st.caption(f"• [{nr['source']}] **{nr['ticker_raw']}**: {nr['headline']}")
    return selected


def render_card_grid(df: pd.DataFrame, events_df: pd.DataFrame) -> Optional[str]:
    sorted_df = df.sort_values(["event_count", "dollar_volume_cr"], ascending=False).reset_index(drop=True)
    selected = None
    cols = st.columns(3)
    for idx, row in sorted_df.iterrows():
        col = cols[idx % 3]
        c1d = "#059669" if row["ret_1d"] >= 0 else "#E11D48"
        c5d = "#059669" if row["ret_5d"] >= 0 else "#E11D48"
        sent = row["avg_sentiment"]
        pill_cls = "pill-bull" if sent >= 0.1 else "pill-bear" if sent <= -0.1 else "pill-neutral"
        sent_txt = "Bullish News" if sent >= 0.1 else "Bearish News" if sent <= -0.1 else "Neutral"
        with col:
            st.markdown(
                f"<div class='glass-card' style='padding:14px 16px;margin-bottom:10px;'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='font-size:1.05rem;font-weight:700;color:#0F172A;'>{row['label']}</span>"
                f"<span class='{pill_cls}'>{sent_txt} ({int(row['event_count'])})</span>"
                f"</div>"
                f"<div style='font-size:0.78rem;color:#64748B;margin:2px 0 8px 0;'>{row['sector']} · {row['industry']}</div>"
                f"<div style='display:flex;justify-content:space-between;align-items:baseline;'>"
                f"<span style='font-size:1.22rem;font-weight:800;color:#0F172A;'>₹{row['last_price']:,.2f}</span>"
                f"<span style='font-size:0.86rem;font-weight:700;color:{c1d};'>1D: {row['ret_1d']:+.2f}%</span>"
                f"<span style='font-size:0.86rem;font-weight:600;color:{c5d};'>5D: {row['ret_5d']:+.2f}%</span>"
                f"</div>"
                f"<div style='font-size:0.76rem;color:#475569;margin-top:6px;'>20D Ann Vol: {row['ann_vol_20d']:.1f}% | Turnover: ₹{row['dollar_volume_cr']:,.1f} Cr</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if st.button(f"Open v4.0 Quant -> {row['label']}", key=f"grid_{row['ticker']}_{idx}", use_container_width=True):
                selected = row["ticker"]
    return selected
