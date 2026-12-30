import json
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(
    page_title="India Stock Intel & Buy-Zone Platform",
    page_icon="📈",
    layout="wide",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-IN,en-US;q=0.9,en;q=0.8",
}

COMMON_NSE_MAP = {
    "reliance": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "tata consultancy": "TCS.NS",
    "hdfc bank": "HDFCBANK.NS",
    "icici bank": "ICICIBANK.NS",
    "icici life": "ICICIPRULI.NS",
    "infosys": "INFY.NS",
    "sbi": "SBIN.NS",
    "state bank": "SBIN.NS",
    "bharti airtel": "BHARTIARTL.NS",
    "airtel": "BHARTIARTL.NS",
    "itc": "ITC.NS",
    "l&t": "LT.NS",
    "larsen": "LT.NS",
    "tata motors": "TATAMOTORS.NS",
    "tata steel": "TATASTEEL.NS",
    "bajaj finance": "BAJFINANCE.NS",
    "maruti": "MARUTI.NS",
    "sun pharma": "SUNPHARMA.NS",
    "adani enterprises": "ADANIENT.NS",
    "adani ports": "ADANIPORTS.NS",
    "wipro": "WIPRO.NS",
    "hcl tech": "HCLTECH.NS",
    "axis bank": "AXISBANK.NS",
    "kotak": "KOTAKBANK.NS",
    "ntpc": "NTPC.NS",
    "ongc": "ONGC.NS",
    "zomato": "ETERNAL.NS",
    "eternal": "ETERNAL.NS",
    "titan": "TITAN.NS",
    "ultratech": "ULTRACEMCO.NS",
    "asian paints": "ASIANPAINT.NS",
    "vinati organics": "VINATIORGA.NS",
    "dixon": "DIXON.NS",
    "ashok leyland": "ASHOKLEY.NS",
    "kec international": "KEC.NS",
    "jsw cement": "JSWCEMENT.NS",
    "gillette": "GILLETTE.NS",
    "muthoot": "MUTHOOTFIN.NS",
    "iifl": "IIFL.NS",
    "minda": "MINDACORP.NS",
    "irfc": "IRFC.NS",
    "lic": "LICI.NS",
    "tejas networks": "TEJASNET.NS",
    "premier explosives": "PREMEXPLN.NS",
    "spml infra": "SPMLINFRA.NS",
    "bondada": "BONDADA.BO",
    "eid parry": "EIDPARRY.NS",
    "magellanic": "MCLOUD.NS",
    "hindalco": "HINDALCO.NS",
    "cg power": "CGPOWER.NS",
    "indian hotels": "INDHOTEL.NS",
    "ndtv": "NDTV.NS",
    "edelweiss": "EDELWEISS.NS",
    "azad engineering": "AZAD.NS",
    "yes bank": "YESBANK.NS",
    "ioc": "IOC.NS",
    "rvnl": "RVNL.NS",
    "ircon": "IRCON.NS",
    "gland pharma": "GLAND.NS",
    "waaree": "WAAREEENER.NS",
}

NOISE_PHRASES = (
    "open demat",
    "terms of use",
    "privacy policy",
    "mutual fund directory",
    "copyright ©",
    "download our app",
    "investor charter",
    "sebi stock broker",
    "fake groups impersonating",
    "become a partner",
    "financial calculators",
)

POSITIVE_KEYWORDS = [
    "profit", "surge", "rally", "order win", "wins", "bags", "contract", "dividend",
    "buyback", "expansion", "partnership", "upgrade", "beat", "growth", "approval",
    "approves", "record", "acquisition", "outperform", "strong", "buy call", "buy rating",
    "overweight", "target price", "lists at", "premium", "dropped", "stays it", "intact",
]

NEGATIVE_KEYWORDS = [
    "loss", "fall", "drop", "plunge", "downgrade", "sell", "penalty", "fine", "gst demand",
    "tax demand", "scn", "probe", "investigation", "sebi issues warning", "default",
    "miss", "decline", "weak", "margin pressure", "resignation", "delay", "litigation",
    "debt", "sell-off", "cuts", "revocation", "revoked", "stress", "called off",
]

vader = SentimentIntensityAnalyzer()


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _is_noise(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in NOISE_PHRASES)


@lru_cache(maxsize=256)
def search_yahoo_indian_ticker(query: str) -> Optional[str]:
    """Resolves a company name or symbol into a Yahoo Finance .NS or .BO ticker."""
    q_clean = query.strip()
    if not q_clean:
        return None
    if q_clean.upper().endswith((".NS", ".BO")):
        return q_clean.upper()

    low = q_clean.lower()
    for key, sym in COMMON_NSE_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", low):
            return sym

    url = "https://query2.finance.yahoo.com/v1/finance/search"
    try:
        resp = requests.get(
            url,
            params={"q": q_clean, "quotesCount": 6, "newsCount": 0},
            headers={"User-Agent": HEADERS["User-Agent"]},
            timeout=6,
        )
        resp.raise_for_status()
        quotes = resp.json().get("quotes", [])
        for suffix in (".NS", ".BO"):
            for item in quotes:
                symbol = item.get("symbol", "")
                if symbol.endswith(suffix) and item.get("quoteType") == "EQUITY":
                    return symbol
    except Exception:
        pass
    return None


def extract_ticker_from_text(text: str) -> Optional[str]:
    """Extracts an Indian stock ticker from scraped headline/summary text."""
    low = text.lower()
    for key, sym in COMMON_NSE_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", low):
            return sym

    # Detect explicit uppercase exchange symbols like IIFL, MINDACORP, BONDADA
    skip_caps = {
        "BSE", "NSE", "SEBI", "GST", "NCLT", "IPO", "AGM", "EGM", "NCD", "FY",
        "QIP", "USA", "INR", "USD", "CEO", "CFO", "KMP", "ROC", "MTF", "ETF",
        "LIVE", "NEWS", "HOME", "INDIA", "MAPS", "LIMITED", "LTD", "LTP", "CR",
        "MO", "AWO", "MOD", "HC", "SCN", "CLIP", "AI", "EV", "CV", "MHCV",
    }
    caps = re.findall(r"\b([A-Z]{3,12})\b", text)
    for token in caps:
        if token in skip_caps:
            continue
        if token.lower() in COMMON_NSE_MAP:
            return COMMON_NSE_MAP[token.lower()]

    # Try capitalized multi-word company names via Yahoo Finance search
    phrases = re.findall(r"\b([A-Z][a-zA-Z&]+(?:\s+[A-Z][a-zA-Z&]+){1,2})\b", text)
    for phrase in phrases[:3]:
        if any(w in phrase for w in ("India", "Stock", "Market", "Live", "News", "Today", "Board")):
            continue
        found = search_yahoo_indian_ticker(phrase)
        if found:
            return found
    return None


def _extract_next_data_items(soup: BeautifulSoup, source: str, base_url: str) -> List[Dict[str, str]]:
    """Extracts structured news/events from Next.js __NEXT_DATA__ JSON if present."""
    script = soup.find("script", id="__NEXT_DATA__")
    if not script or not script.string:
        return []
    try:
        data = json.loads(script.string)
    except Exception:
        return []

    found: List[Dict[str, str]] = []
    seen = set()

    def walk(node: Any):
        if isinstance(node, dict):
            title = node.get("title") or node.get("headline") or node.get("subject")
            summary = node.get("summary") or node.get("description") or node.get("body") or ""
            symbol = node.get("symbol") or node.get("nseSymbol") or node.get("ticker") or ""
            ts = node.get("publishedAt") or node.get("createdAt") or node.get("date") or "Live"
            if isinstance(title, str) and len(title.strip()) > 15 and title not in seen:
                seen.add(title)
                full_text = _clean_text(f"{symbol} {title} {summary}")
                ticker = f"{symbol.strip().upper()}.NS" if isinstance(symbol, str) and re.fullmatch(r"[A-Z0-9&-]{2,15}", symbol.strip().upper()) else extract_ticker_from_text(full_text)
                found.append({
                    "source": source,
                    "title": _clean_text(title),
                    "summary": _clean_text(str(summary)) or _clean_text(title),
                    "timestamp": str(ts)[:22],
                    "ticker": ticker,
                    "url": base_url,
                })
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(data)
    return found


def _scrape_site(url: str, source_name: str, limit: int = 25) -> Dict[str, Any]:
    """Scrapes SSR HTML + __NEXT_DATA__ from a target financial news URL."""
    items: List[Dict[str, str]] = []
    error_msg = None
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        # 1. Try Next.js structured JSON first
        next_items = _extract_next_data_items(soup, source_name, url)
        items.extend(next_items[:limit])

        # 2. Parse visible HTML cards/articles
        seen_titles = {x["title"] for x in items}
        selectors = "article, [class*='card'], [class*='news'], [class*='event'], [class*='story'], [class*='item']"
        for block in soup.select(selectors):
            text = _clean_text(block.get_text(" "))
            if len(text) < 35 or len(text) > 1000 or _is_noise(text):
                continue

            heading = block.find(["h1", "h2", "h3", "h4", "strong", "a"])
            title = _clean_text(heading.get_text(" ")) if heading else text[:110]
            if len(title) < 12 or title in seen_titles or _is_noise(title):
                continue

            link_tag = block.find("a", href=True)
            item_url = link_tag["href"] if link_tag else url
            if item_url.startswith("/"):
                base = "/".join(url.split("/")[:3])
                item_url = f"{base}{item_url}"

            time_tag = block.find("time") or block.find(class_=re.compile(r"time|date|ago", re.I))
            timestamp = _clean_text(time_tag.get_text()) if time_tag else "Live"

            seen_titles.add(title)
            items.append({
                "source": source_name,
                "title": title,
                "summary": text,
                "timestamp": timestamp[:25],
                "ticker": extract_ticker_from_text(f"{title} {text}"),
                "url": item_url,
            })
            if len(items) >= limit:
                break
    except Exception as e:
        error_msg = str(e)

    return {"items": items, "error": error_msg}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_all_live_news() -> Dict[str, Any]:
    sw = _scrape_site("https://www.stockwatch.live/in", "StockWatch India")
    ma = _scrape_site("https://www.miraeassetmaps.in/market-insights/live-stock-market-news", "Mirae Asset MAPS")
    errors = {}
    if sw["error"]:
        errors["StockWatch India"] = sw["error"]
    if ma["error"]:
        errors["Mirae Asset MAPS"] = ma["error"]
    return {
        "items": sw["items"] + ma["items"],
        "errors": errors,
    }


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyze_news_influences(news_items: List[Dict[str, str]]) -> Dict[str, Any]:
    positives, negatives, scores = [], [], []
    for item in news_items:
        text = f"{item.get('title', '')}. {item.get('summary', '')}"
        low = text.lower()
        score = vader.polarity_scores(text)["compound"]

        pos_hits = [kw for kw in POSITIVE_KEYWORDS if kw in low]
        neg_hits = [kw for kw in NEGATIVE_KEYWORDS if kw in low]
        score += 0.14 * len(pos_hits) - 0.14 * len(neg_hits)
        scores.append(score)

        headline = item.get("title", "").strip()
        src = item.get("source", "")
        if score >= 0.08 or (pos_hits and not neg_hits):
            tag = f" *({', '.join(pos_hits[:2])})*" if pos_hits else ""
            positives.append(f"**[{src}]** {headline}{tag}")
        elif score <= -0.08 or (neg_hits and not pos_hits):
            tag = f" *({', '.join(neg_hits[:2])})*" if neg_hits else ""
            negatives.append(f"**[{src}]** {headline}{tag}")

    return {
        "avg_sentiment": round(float(np.mean(scores)), 3) if scores else 0.0,
        "news_positives": positives,
        "news_negatives": negatives,
    }


@st.cache_data(ttl=120, show_spinner=False)
def analyze_stock(ticker: str, news_tuple: tuple) -> Dict[str, Any]:
    related_news = [dict(x) for x in news_tuple]
    stock = yf.Ticker(ticker)
    hist = stock.history(period="6mo", interval="1d")

    if hist.empty or len(hist) < 20:
        raise ValueError(f"Not enough Yahoo Finance price data for '{ticker}'. Try adding '.NS' or '.BO'.")

    hist["SMA20"] = hist["Close"].rolling(20).mean()
    hist["SMA50"] = hist["Close"].rolling(50).mean()
    hist["RSI14"] = _compute_rsi(hist["Close"], 14)

    high_low = hist["High"] - hist["Low"]
    high_close = (hist["High"] - hist["Close"].shift()).abs()
    low_close = (hist["Low"] - hist["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr14 = float(tr.rolling(14).mean().iloc[-1])

    live_price = float(hist["Close"].iloc[-1])
    prev_close = float(hist["Close"].iloc[-2])
    pct_change = ((live_price - prev_close) / prev_close) * 100

    sma20 = float(hist["SMA20"].iloc[-1])
    sma50 = float(hist["SMA50"].iloc[-1]) if not np.isnan(hist["SMA50"].iloc[-1]) else sma20
    rsi14 = float(hist["RSI14"].iloc[-1]) if not np.isnan(hist["RSI14"].iloc[-1]) else 50.0

    support_20d = float(hist["Low"].tail(20).min())
    resistance_20d = float(hist["High"].tail(20).max())
    low_52w = float(hist["Low"].min())

    sent = analyze_news_influences(related_news)
    positives = list(sent["news_positives"])
    negatives = list(sent["news_negatives"])
    reasons = []

    if live_price > sma20 > sma50:
        positives.append(f"**[Technicals]** Uptrend: Price (₹{live_price:,.2f}) is above 20-SMA (₹{sma20:,.2f}) and 50-SMA (₹{sma50:,.2f}).")
        reasons.append("Bullish trend structure favors accumulating on dips toward the 20-day moving average.")
    elif live_price < sma20 and live_price < sma50:
        negatives.append(f"**[Technicals]** Downtrend: Price is below 20-SMA (₹{sma20:,.2f}) and 50-SMA (₹{sma50:,.2f}).")
        reasons.append("Price is trading below key moving averages; wait for support confirmation near the 20-day low.")
    else:
        reasons.append("Consolidating between moving averages; entries near short-term support give better risk-reward.")

    if rsi14 < 35:
        positives.append(f"**[Momentum]** Oversold RSI ({rsi14:.1f}): High probability of a technical bounce.")
        reasons.append(f"RSI at {rsi14:.1f} signals oversold territory.")
    elif rsi14 > 70:
        negatives.append(f"**[Momentum]** Overbought RSI ({rsi14:.1f}): Risk of near-term profit booking.")
        reasons.append(f"RSI at {rsi14:.1f} is stretched; avoid chasing highs and wait for a pullback.")
    else:
        positives.append(f"**[Momentum]** Balanced RSI ({rsi14:.1f}): Room for steady upside without extreme exhaustion.")

    # Compute Buy Zone, Stop-Loss, Target
    if live_price > sma20 and rsi14 <= 68:
        ideal_high = min(live_price, sma20 + 0.35 * atr14)
        ideal_low = max(support_20d, sma20 - 0.5 * atr14)
        action_bias = "BUY ON DIP"
    elif rsi14 > 70:
        ideal_high = sma20 + 0.25 * atr14
        ideal_low = sma20 - 0.5 * atr14
        action_bias = "WAIT FOR PULLBACK"
    else:
        ideal_high = min(live_price, support_20d + 0.6 * atr14)
        ideal_low = max(low_52w, support_20d - 0.3 * atr14)
        action_bias = "ACCUMULATE AT SUPPORT"

    buy_low = round(min(ideal_low, ideal_high), 2)
    buy_high = round(max(ideal_low, ideal_high), 2)
    mid_entry = (buy_low + buy_high) / 2
    stop_loss = round(max(0.05, buy_low - 1.25 * atr14), 2)
    target_price = round(max(resistance_20d, mid_entry + 2.5 * atr14), 2)

    if sent["avg_sentiment"] <= -0.25:
        action_bias = "CAUTION / AVOID"
        reasons.append("Negative news catalysts increase short-term downside risk.")
    elif sent["avg_sentiment"] >= 0.20 and rsi14 < 68:
        reasons.append("Positive news sentiment adds momentum support.")

    avg_vol = float(hist["Volume"].tail(20).mean())
    curr_vol = float(hist["Volume"].iloc[-1])
    if avg_vol > 0 and curr_vol > 1.5 * avg_vol:
        positives.append(f"**[Volume]** High institutional/retail interest: Volume is {curr_vol / avg_vol:.1f}x the 20-day average.")

    try:
        info = stock.info
        company_name = info.get("longName") or info.get("shortName") or ticker
        sector = info.get("sector", "N/A")
        pe_ratio = info.get("trailingPE")
    except Exception:
        company_name, sector, pe_ratio = ticker, "N/A", None

    return {
        "ticker": ticker,
        "company_name": company_name,
        "sector": sector,
        "pe_ratio": round(pe_ratio, 2) if isinstance(pe_ratio, (int, float)) else "N/A",
        "live_price": round(live_price, 2),
        "pct_change": round(pct_change, 2),
        "action_bias": action_bias,
        "buy_zone": (buy_low, buy_high),
        "stop_loss": stop_loss,
        "target_price": target_price,
        "rsi14": round(rsi14, 1),
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "reasons": reasons,
        "positives": positives or ["No major positive catalysts detected yet."],
        "negatives": negatives or ["No major negative risks detected yet."],
        "history": hist,
    }


# ==================== UI ====================
st.title("📈 India Live Stock News & Buy-Zone Platform")
st.caption(
    "Scrapes live updates from **StockWatch.live/in** & **Mirae Asset MAPS**, pulls live NSE/BSE prices via **yfinance**, "
    "and calculates Buy Zone, Target, Stop-Loss, Reasoning & Positive/Negative Influences. *(Educational use only — not SEBI advice.)*"
)

with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🔄 Refresh Live Scraped News", use_container_width=True):
        fetch_all_live_news.clear()

    st.divider()
    st.subheader("🔍 Analyze Any Indian Stock")
    manual_input = st.text_input(
        "Ticker or Company Name",
        value="RELIANCE.NS",
        help="Examples: RELIANCE.NS, DIXON.NS, TATAMOTORS.NS, 'HDFC Bank', 'Vinati Organics'",
    )
    st.caption("Popular quick picks: `RELIANCE.NS`, `DIXON.NS`, `INFY.NS`, `ASHOKLEY.NS`, `TATAMOTORS.NS`")

with st.spinner("Loading live news from StockWatch India & Mirae Asset MAPS..."):
    feed_data = fetch_all_live_news()

news_feed = feed_data["items"]
if feed_data["errors"]:
    with st.expander("⚠️ Scraper status notices"):
        for src, err in feed_data["errors"].items():
            st.warning(f"{src}: {err}")

tab1, tab2 = st.tabs(["🎯 Buy-Zone, Reason & Influences", "📰 Live Scraped News Feed"])

with tab1:
    detected_tickers = sorted({item["ticker"] for item in news_feed if item.get("ticker")})
    selected_ticker = search_yahoo_indian_ticker(manual_input) or manual_input.strip().upper()

    if detected_tickers:
        choice = st.selectbox(
            f"📌 {len(detected_tickers)} Stocks Detected in Today's Scraped News (or use sidebar input):",
            ["(Use Sidebar Search)"] + detected_tickers,
        )
        if choice != "(Use Sidebar Search)":
            selected_ticker = choice

    if selected_ticker:
        related_news = [n for n in news_feed if n.get("ticker") == selected_ticker]
        news_tuple = tuple(tuple(sorted((k, str(v)) for k, v in n.items())) for n in related_news)
        try:
            with st.spinner(f"Fetching live yfinance data for {selected_ticker}..."):
                res = analyze_stock(selected_ticker, news_tuple)

            st.subheader(f"{res['company_name']} (`{res['ticker']}`) · {res['sector']}")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Live Price", f"₹{res['live_price']:,.2f}", f"{res['pct_change']:+.2f}%")
            c2.metric("Suggested Buy Zone", f"₹{res['buy_zone'][0]:,.2f} – ₹{res['buy_zone'][1]:,.2f}")
            c3.metric("Target Price", f"₹{res['target_price']:,.2f}")
            c4.metric("Stop-Loss", f"₹{res['stop_loss']:,.2f}")
            c5.metric("Bias", res["action_bias"])

            st.info("**Why This Price & Setup:** " + " ".join(res["reasons"]))

            col_p, col_n = st.columns(2)
            with col_p:
                st.success("### ✅ Positive Influences")
                for item in res["positives"]:
                    st.markdown(f"- {item}")
            with col_n:
                st.error("### ⚠️ Negative Influences & Risks")
                for item in res["negatives"]:
                    st.markdown(f"- {item}")

            hist = res["history"].tail(90)
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=hist.index, open=hist["Open"], high=hist["High"], low=hist["Low"], close=hist["Close"], name="Price"
            ))
            fig.add_trace(go.Scatter(x=hist.index, y=hist["SMA20"], line=dict(color="orange", width=1.5), name="20-SMA"))
            fig.add_trace(go.Scatter(x=hist.index, y=hist["SMA50"], line=dict(color="royalblue", width=1.5), name="50-SMA"))
            fig.add_hrect(
                y0=res["buy_zone"][0], y1=res["buy_zone"][1],
                fillcolor="rgba(0, 200, 100, 0.18)", line_width=0,
                annotation_text="Buy Zone", annotation_position="top left",
            )
            fig.add_hline(y=res["target_price"], line_dash="dash", line_color="green", annotation_text=f"Target ₹{res['target_price']:,.2f}")
            fig.add_hline(y=res["stop_loss"], line_dash="dash", line_color="red", annotation_text=f"Stop-Loss ₹{res['stop_loss']:,.2f}")
            fig.update_layout(
                height=500,
                xaxis_rangeslider_visible=False,
                title=f"{res['ticker']} · 90-Day Chart (RSI: {res['rsi14']} | P/E: {res['pe_ratio']})",
                yaxis_title="Price (INR)",
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Unable to load `{selected_ticker}`: {e}")

with tab2:
    if not news_feed:
        st.warning("No news items returned right now (one of the sites may be blocking cloud IPs). You can still analyze any stock using the sidebar!")
    else:
        sources = sorted({n["source"] for n in news_feed})
        chosen_sources = st.multiselect("Filter by Source", options=sources, default=sources)
        filtered = [n for n in news_feed if n["source"] in chosen_sources]
        df_news = pd.DataFrame(filtered)
        st.dataframe(df_news[["source", "ticker", "timestamp", "title", "url"]], use_container_width=True, hide_index=True)
