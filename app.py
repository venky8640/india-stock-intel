from __future__ import annotations

import os
import sys
import pandas as pd
import streamlit as st

from scraper_engine import (
    RAW_TO_YF,
    check_selenium_binaries,
    get_live_market_events,
    resolve_yf_symbol,
    score_financial_sentiment,
)
from hierarchy_engine import (
    build_icicle_figure,
    build_sankey_figure,
    build_sunburst_figure,
    build_treemap_figure,
    fetch_nse_hierarchy_data,
    render_accordion_tree,
    render_card_grid,
)
from quant_event_engine import (
    analyze_event_deeply,
    plot_kalman_conformal_chart,
    plot_monte_carlo_fan_chart,
    plot_walk_forward_chart,
    run_v4_prediction_engine,
)

st.set_page_config(
    page_title="India Stock Intel v4.0",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

SOFT_PLATINUM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(199, 210, 254, 0.36) 0%, transparent 42%),
        radial-gradient(circle at 88% 12%, rgba(167, 243, 208, 0.28) 0%, transparent 38%),
        linear-gradient(155deg, #F8FAFC 0%, #EEF2F7 52%, #E5EBF3 100%);
    color: #0F172A;
}
[data-testid="stSidebar"] {
    background: rgba(248, 250, 252, 0.80);
    backdrop-filter: blur(18px);
    border-right: 1px solid rgba(148, 163, 184, 0.26);
}
.glass-card {
    background: rgba(255, 255, 255, 0.72);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.88);
    box-shadow: 0 8px 30px rgba(15, 23, 42, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
}
.glass-mini {
    background: rgba(255, 255, 255, 0.66);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(203, 213, 225, 0.55);
    border-radius: 12px;
    padding: 10px 12px;
    margin-bottom: 6px;
}
.hero-banner {
    background: linear-gradient(125deg, rgba(255,255,255,0.85) 0%, rgba(238,242,255,0.78) 100%);
    backdrop-filter: blur(18px);
    border: 1px solid rgba(255,255,255,0.95);
    border-radius: 18px;
    padding: 20px 24px;
    box-shadow: 0 10px 34px rgba(15, 23, 42, 0.07);
    margin-bottom: 16px;
}
.pill-bull { background: rgba(16,185,129,0.14); color: #047857; border: 1px solid rgba(16,185,129,0.30); padding: 2px 9px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }
.pill-bear { background: rgba(244,63,94,0.14); color: #BE123C; border: 1px solid rgba(244,63,94,0.30); padding: 2px 9px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }
.pill-neutral { background: rgba(100,116,139,0.13); color: #334155; border: 1px solid rgba(100,116,139,0.28); padding: 2px 9px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }
.pill-indigo { background: rgba(79,70,229,0.12); color: #4338CA; border: 1px solid rgba(79,70,229,0.25); padding: 2px 9px; border-radius: 999px; font-size: 0.74rem; font-weight: 700; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; background: rgba(255,255,255,0.55); padding: 6px; border-radius: 14px; border: 1px solid rgba(203,213,225,0.55); }
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 8px 16px; font-weight: 600; }
.stTabs [aria-selected="true"] { background: rgba(255,255,255,0.92) !important; box-shadow: 0 2px 10px rgba(15,23,42,0.08); color: #4F46E5 !important; }
</style>
"""
st.markdown(SOFT_PLATINUM_CSS, unsafe_allow_html=True)


def detect_runtime_env() -> str:
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        return "Google Colab"
    if os.path.exists("/mount/src"):
        return "Streamlit Cloud"
    return "Local / Custom Container"


@st.cache_data(ttl=300, show_spinner=False)
def cached_scrape(enable_sw: bool, enable_maps: bool, use_sel: bool):
    return get_live_market_events(enable_sw, enable_maps, use_sel)


@st.cache_data(ttl=300, show_spinner=False)
def cached_hierarchy(edf: pd.DataFrame):
    return fetch_nse_hierarchy_data(edf)


@st.cache_data(ttl=600, show_spinner=False)
def cached_prediction(symbol: str, horizon: int, n_sims: int, period: str):
    return run_v4_prediction_engine(symbol=symbol, horizon=horizon, n_sims=n_sims, period=period)


if "active_symbol" not in st.session_state:
    st.session_state["active_symbol"] = "IIFL.NS"
if "active_event_idx" not in st.session_state:
    st.session_state["active_event_idx"] = 0

with st.sidebar:
    st.markdown("### 🇮🇳 India Stock Intel v4.0")
    st.caption(f"Runtime: **{detect_runtime_env()}**")
    enable_sw = st.checkbox("StockWatch India (Live Filings)", value=True)
    enable_maps = st.checkbox("Mirae Asset MAPS (Market Wire)", value=True)
    use_sel = st.checkbox("Chromium Selenium Fallback", value=True)
    if st.button("Force Live Scrape & Cache Clear", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.markdown("#### v4.0 Quant Parameters")
    horizon = st.select_slider("Forecast Horizon (Trading Days)", options=[1, 3, 5, 10, 15, 20], value=5)
    period = st.selectbox("Historical Training Window", options=["1y", "2y", "3y"], index=1)
    n_sims = st.slider("Student-t Monte Carlo Paths", min_value=500, max_value=2000, value=1000, step=250)
    hier_metric = st.selectbox("Hierarchy Color Metric", options=["ret_1d", "ret_5d", "ret_20d", "avg_sentiment"], index=0)
    st.divider()
    bins = check_selenium_binaries()
    st.caption(f"Chromium: `{'Ready' if bins['chrome'] else 'Not found'}`")
    st.caption(f"Driver: `{'Ready' if bins['chromedriver'] else 'Not found'}`")

with st.spinner("Ingesting StockWatch India & Mirae Asset MAPS feeds..."):
    events_df, telemetry = cached_scrape(enable_sw, enable_maps, use_sel)

dynamic_syms = sorted(set(
    [s for s in events_df["yf_symbol"].tolist() if s and s != "^NSEI"] if not events_df.empty else []
) | set(RAW_TO_YF.values()))

with st.sidebar:
    st.divider()
    default_idx = dynamic_syms.index(st.session_state["active_symbol"]) if st.session_state["active_symbol"] in dynamic_syms else 0
    chosen = st.selectbox("Active NSE/BSE Ticker", options=dynamic_syms, index=default_idx)
    custom_sym = st.text_input("Or Custom Ticker (e.g. RELIANCE.NS)", value="")
    st.session_state["active_symbol"] = custom_sym.strip().upper() if custom_sym.strip() else chosen

active_sym = st.session_state["active_symbol"]

st.markdown(
    f"<div class='hero-banner'>"
    f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;'>"
    f"<div><span class='pill-indigo'>SOFT-PLATINUM NEO-GLASS · QUANT v4.0</span>"
    f"<h2 style='margin:6px 0 2px 0;color:#0F172A;'>India Stock Intel — Live Event, NSE Hierarchy & Conformal Quant</h2>"
    f"<span style='color:#475569;font-size:0.92rem;'>Dual-Source Filings (StockWatch + Mirae Asset MAPS) · Kalman + 40-Feature Ensemble + Split Conformal 90% + Student-t CVaR</span></div>"
    f"<div style='text-align:right;font-size:0.82rem;color:#334155;'>"
    f"<b>StockWatch:</b> {telemetry.get('StockWatch')}<br/>"
    f"<b>MAPS:</b> {telemetry.get('Mirae Asset MAPS')}<br/>"
    f"<b>Focus:</b> <code>{active_sym}</code></div></div></div>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Live Intelligence Feed",
    "NSE Hierarchy (6 Views)",
    "v4.0 Prediction Engine",
    "Event Analysis & Contradictions",
    "Colab & Runtime Diagnostics",
])

with tab1:
    if events_df.empty:
        st.warning("No events returned from enabled sources.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Live Events", len(events_df))
        c2.metric("StockWatch Filings", int((events_df["source"] == "StockWatch").sum()))
        c3.metric("MAPS Market Wire", int((events_df["source"] == "Mirae Asset MAPS").sum()))
        avg_s = float(events_df["sentiment_score"].mean())
        c4.metric("Net Wire Sentiment", f"{avg_s:+.2f}", "Bullish" if avg_s > 0.08 else "Bearish" if avg_s < -0.08 else "Balanced")

        fc1, fc2, fc3 = st.columns([2, 1, 1])
        q_txt = fc1.text_input("Filter by company, ticker, or keyword", "")
        src_flt = fc2.multiselect("Source", options=events_df["source"].unique().tolist(), default=events_df["source"].unique().tolist())
        sent_flt = fc3.multiselect("Sentiment", options=["Bullish", "Neutral", "Bearish"], default=["Bullish", "Neutral", "Bearish"])

        fdf = events_df[events_df["source"].isin(src_flt) & events_df["sentiment_label"].isin(sent_flt)].copy()
        if q_txt.strip():
            m = fdf["headline"].str.contains(q_txt, case=False, na=False) | fdf["ticker_raw"].str.contains(q_txt, case=False, na=False) | fdf["summary"].str.contains(q_txt, case=False, na=False)
            fdf = fdf[m]

        for idx, row in fdf.reset_index(drop=True).iterrows():
            pill = "pill-bull" if row["sentiment_label"] == "Bullish" else "pill-bear" if row["sentiment_label"] == "Bearish" else "pill-neutral"
            ltp_badge = f"<span class='pill-indigo'>{row['ltp_text']}</span>" if row.get("ltp_text") else ""
            st.markdown(
                f"<div class='glass-card'>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;'>"
                f"<div><span class='pill-indigo'>{row['source']}</span> <span class='pill-neutral'>{row['category']}</span> {ltp_badge} "
                f"<b style='margin-left:6px;color:#0F172A;'>{row['ticker_raw']}</b> · <span style='color:#64748B;font-size:0.84rem;'>{row['timestamp_label']}</span></div>"
                f"<span class='{pill}'>{row['sentiment_label']} ({row['sentiment_score']:+.2f})</span></div>"
                f"<h4 style='margin:8px 0 4px 0;color:#0F172A;'>{row['headline']}</h4>"
                f"<p style='margin:0;color:#334155;font-size:0.92rem;line-height:1.48;'>{row['summary']}</p></div>",
                unsafe_allow_html=True,
            )
            if st.button(f"Load {row['yf_symbol']} into Quant & Event Lab", key=f"ev_btn_{idx}"):
                st.session_state["active_symbol"] = row["yf_symbol"]
                orig_idx = events_df.index[events_df["headline"] == row["headline"]].tolist()
                if orig_idx:
                    st.session_state["active_event_idx"] = orig_idx[0]
                st.success(f"Loaded {row['yf_symbol']} & event into Tabs 3 & 4!")

with tab2:
    with st.spinner("Building yfinance NSE Hierarchy & Sector Liquidity Metrics..."):
        hier_df = cached_hierarchy(events_df)
    st.markdown("<div class='glass-card'><b>6 Synchronized NSE Hierarchy Views</b> — Macro -> Sector -> Industry -> Ticker (.NS/.BO), enriched with live <code>yfinance</code> returns, 20D volatility, turnover weight, and StockWatch/MAPS news overlay.</div>", unsafe_allow_html=True)
    view_mode = st.radio(
        "Select Hierarchy View",
        ["1. Accordion Tree", "2. Plotly Sankey", "3. Sunburst", "4. Treemap", "5. Icicle", "6. Neo-Glass Card Grid"],
        horizontal=True,
    )
    picked_sym = None
    if view_mode == "1. Accordion Tree":
        picked_sym = render_accordion_tree(hier_df, events_df)
    elif view_mode == "2. Plotly Sankey":
        st.plotly_chart(build_sankey_figure(hier_df, color_metric=hier_metric), use_container_width=True)
    elif view_mode == "3. Sunburst":
        st.plotly_chart(build_sunburst_figure(hier_df, color_metric=hier_metric), use_container_width=True)
    elif view_mode == "4. Treemap":
        st.plotly_chart(build_treemap_figure(hier_df, color_metric=hier_metric), use_container_width=True)
    elif view_mode == "5. Icicle":
        st.plotly_chart(build_icicle_figure(hier_df, color_metric=hier_metric), use_container_width=True)
    else:
        picked_sym = render_card_grid(hier_df, events_df)
    if picked_sym:
        st.session_state["active_symbol"] = picked_sym
        st.success(f"Selected **{picked_sym}** for Tab 3 & Tab 4.")

with tab3:
    with st.spinner(f"Running v4.0 Prediction Engine on {active_sym} ({horizon}D horizon)..."):
        pred_res = cached_prediction(active_sym, horizon, n_sims, period)
    if not pred_res.get("ok"):
        st.error(pred_res.get("error", "Prediction error."))
    else:
        reg, wf = pred_res["regime"], pred_res["wf_metrics"]
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Last Price", f"₹{pred_res['last_price']:,.2f}", f"{pred_res['market_snapshot']['ret_1d']:+.2f}% 1D")
        k2.metric(f"{horizon}D Forecast", f"₹{pred_res['target_price']:,.2f}", f"{pred_res['pred_ret_pct']:+.2f}%")
        k3.metric("Conformal 90% Band", f"₹{pred_res['conformal_low']:,.0f}-₹{pred_res['conformal_high']:,.0f}", f"Cov {wf['conformal_90_coverage']:.0f}%")
        k4.metric("^INDIAVIX Regime", f"{reg['vix_now']}", reg["regime_label"].split(" (")[0])
        k5.metric("MC CVaR 5%", f"₹{pred_res['mc_cvar_5_price']:,.1f}", f"{pred_res['mc_cvar_5_pct']:+.2f}% (df={pred_res['mc_t_df']})")
        k6.metric("WF Hit Rate", f"{wf['directional_accuracy']:.1f}%", f"Sharpe {wf['sharpe']:+.2f}")

        st.plotly_chart(plot_kalman_conformal_chart(pred_res), use_container_width=True)
        st.plotly_chart(plot_monte_carlo_fan_chart(pred_res), use_container_width=True)

        col_wf, col_fi = st.columns([1.45, 1.0])
        with col_wf:
            st.plotly_chart(plot_walk_forward_chart(pred_res), use_container_width=True)
            st.markdown(
                f"<div class='glass-card'><b>Walk-Forward OOS Telemetry ({pred_res['n_features']} Features)</b><br/>"
                f"Directional Hit Rate: <b>{wf['directional_accuracy']}%</b> · MAE: <b>{wf['mae_pct']}%</b> · "
                f"RMSE: <b>{wf['rmse_pct']}%</b> · IC: <b>{wf['ic']}</b> · "
                f"Empirical 90% Coverage: <b>{wf['conformal_90_coverage']}%</b> · OOS Sharpe: <b>{wf['sharpe']}</b></div>",
                unsafe_allow_html=True,
            )
        with col_fi:
            st.markdown("#### Top Ensemble Drivers")
            st.dataframe(pred_res["top_features"], use_container_width=True, hide_index=True, height=360)

with tab4:
    st.markdown("#### Select Live Event or Enter Custom Corporate Catalyst")
    use_custom = st.checkbox("Analyze Custom Headline / Ticker", value=False)
    if use_custom or events_df.empty:
        cc1, cc2 = st.columns([1, 3])
        c_tick = cc1.text_input("Ticker", active_sym.replace(".NS", ""))
        c_cat = cc1.selectbox("Category", ["Order Win", "Tax & Penalty", "Merger", "Brokerage Call", "Loan & Debt"])
        c_head = cc2.text_input("Headline", f"{c_tick} wins ₹450 Cr infrastructure contract")
        c_sum = cc2.text_area("Filing / News Summary", f"{c_tick} announced receipt of LoI worth ₹450 Cr executable over 18 months.")
        sc, lb = score_financial_sentiment(c_head, c_sum, c_cat)
        sel_event = {
            "source": "Custom Input", "ticker_raw": c_tick, "yf_symbol": resolve_yf_symbol(c_tick, c_head),
            "company": c_tick, "sector": "Custom", "category": c_cat, "timestamp_label": "Manual",
            "headline": c_head, "summary": c_sum, "sentiment_score": sc, "sentiment_label": lb, "provenance": "Analyst Custom Scenario",
        }
    else:
        options = [f"[{r['source']}] {r['ticker_raw']} — {r['headline'][:78]}" for _, r in events_df.iterrows()]
        def_i = min(st.session_state["active_event_idx"], len(options) - 1)
        picked_i = st.selectbox("Live Event", range(len(options)), index=def_i, format_func=lambda x: options[x])
        sel_event = events_df.iloc[picked_i].to_dict()

    ev_sym = sel_event.get("yf_symbol", active_sym)
    with st.spinner(f"Cross-checking event against {ev_sym} live tape & v4.0 quant forecast..."):
        ev_pred = cached_prediction(ev_sym, horizon, n_sims, period)
        analysis = analyze_event_deeply(sel_event, ev_pred)

    st.markdown(
        f"<div class='glass-card'><span class='pill-indigo'>{sel_event['source']}</span> <span class='pill-neutral'>{sel_event['category']}</span>"
        f"<h3 style='margin:8px 0 4px 0;'>{sel_event['headline']}</h3><p style='margin:0;color:#334155;'>{sel_event['summary']}</p></div>",
        unsafe_allow_html=True,
    )
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("<div class='glass-card'><b>1. Verified Facts & Provenance</b><ul>" + "".join(f"<li>{x}</li>" for x in analysis["verified_facts"]) + "</ul></div>", unsafe_allow_html=True)
        st.markdown("<div class='glass-card'><b>3. 1st / 2nd / 3rd-Order Transmission Chain</b><ul>" + "".join(f"<li>{x}</li>" for x in analysis["transmission_chain"]) + "</ul></div>", unsafe_allow_html=True)
    with p2:
        ent_html = "".join(f"<li><b>{k}:</b> {v}</li>" for k, v in analysis["entities"].items())
        st.markdown(f"<div class='glass-card'><b>2. Extracted Entities</b><ul>{ent_html}</ul></div>", unsafe_allow_html=True)
        c_clr = "#E11D48" if analysis["contradiction_score"] >= 60 else "#D97706" if analysis["contradiction_score"] >= 30 else "#059669"
        c_bullets = "".join(f"<li>{x}</li>" for x in analysis["contradictions"])
        st.markdown(
            f"<div class='glass-card'><b>4. Contradiction Engine</b> — "
            f"<span style='color:{c_clr};font-weight:800;'>{analysis['contradiction_stance']} ({analysis['contradiction_score']}/100)</span><ul>{c_bullets}</ul></div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### 5. Bull / Base / Bear Scenario Matrix")
    st.dataframe(analysis["scenarios"], use_container_width=True, hide_index=True)
    st.markdown("<div class='glass-card'><b>6. Risk & Unknowns Diligence Checklist</b><ul>" + "".join(f"<li>{x}</li>" for x in analysis["risks_unknowns"]) + "</ul></div>", unsafe_allow_html=True)

with tab5:
    st.markdown("#### Runtime & Selenium Headless Chromium Telemetry")
    st.json({
        "environment": detect_runtime_env(),
        "python": sys.version.split()[0],
        "chromium_binary": bins["chrome"],
        "chromedriver_binary": bins["chromedriver"],
        "scrape_telemetry": telemetry,
        "active_symbol": active_sym,
    })
    st.markdown("#### 1-Cell Google Colab Launcher (Zero-Token Cloudflare Tunnel)")
    st.code(
        "!apt-get update -qq && apt-get install -y -qq chromium-browser chromium-chromedriver\n"
        "!pip install -q -r requirements.txt\n"
        "!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared\n"
        "!streamlit run app.py --server.port 8501 --server.headless true &\n"
        "!./cloudflared tunnel --url http://localhost:8501",
        language="bash",
    )
