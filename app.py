import html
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
    page_title="India Stock Intel · Soft Platinum Neo-Glass",
    page_icon="📈",
    layout="wide",
)

# ==================== LIGHT SOFT-PLATINUM NEUMORPHISM + GLASSMORPHISM ====================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0f172a;
    }

    /* Soft Platinum Background with Subtle Pastel Orbs for Glass Refraction */
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at 10% 16%, rgba(16, 185, 129, 0.14) 0%, transparent 38%),
            radial-gradient(circle at 88% 12%, rgba(56, 189, 248, 0.18) 0%, transparent 40%),
            radial-gradient(circle at 52% 88%, rgba(139, 92, 246, 0.10) 0%, transparent 42%),
            linear-gradient(145deg, #eef3f9 0%, #e4ebf5 55%, #dfe7f2 100%) !important;
        background-attachment: fixed;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Force crisp dark-slate text across Streamlit widgets regardless of OS dark mode */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stCaptionContainer"],
    label,
    .stSelectbox label,
    .stTextInput label,
    .stMultiSelect label {
        color: #1e293b !important;
    }

    /* Frosted Platinum Glass Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(241, 245, 251, 0.68) !important;
        backdrop-filter: blur(22px) saturate(160%);
        -webkit-backdrop-filter: blur(22px) saturate(160%);
        border-right: 1px solid rgba(255, 255, 255, 0.85);
        box-shadow: 10px 0 28px rgba(148, 163, 184, 0.28);
    }

    /* Hero Platinum Glass Header */
    .neo-hero {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.78), rgba(235, 241, 249, 0.56));
        backdrop-filter: blur(18px) saturate(150%);
        -webkit-backdrop-filter: blur(18px) saturate(150%);
        border: 1px solid rgba(255, 255, 255, 0.90);
        border-radius: 24px;
        padding: 24px 28px;
        margin-bottom: 18px;
        box-shadow:
            12px 12px 26px rgba(163, 177, 198, 0.50),
            -10px -10px 24px rgba(255, 255, 255, 0.92),
            inset 1px 1px 2px rgba(255, 255, 255, 0.95);
    }
    .neo-hero h1 {
        margin: 0 0 6px 0;
        font-size: 1.75rem;
        font-weight: 700;
        background: linear-gradient(90deg, #0f172a, #059669, #0284c7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .neo-hero p {
        margin: 0;
        font-size: 0.92rem;
        color: #475569 !important;
        line-height: 1.5;
    }

    /* Raised Soft-Platinum KPI Metric Tiles */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.78), rgba(232, 238, 247, 0.62));
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.88);
        border-radius: 20px;
        padding: 16px 18px;
        box-shadow:
            9px 9px 20px rgba(163, 177, 198, 0.50),
            -8px -8px 18px rgba(255, 255, 255, 0.92),
            inset 1px 1px 1px rgba(255, 255, 255, 0.95);
        transition: transform 0.22s ease, box-shadow 0.22s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow:
            12px 14px 26px rgba(163, 177, 198, 0.58),
            -10px -10px 22px rgba(255, 255, 255, 0.96);
    }
    [data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    [data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-size: 1.35rem !important;
        font-weight: 700 !important;
    }

    /* Tactile Platinum Neumorphic Buttons */
    div.stButton > button {
        background: linear-gradient(145deg, #f8fafd, #dce4f0) !important;
        color: #0f172a !important;
        border: 1px solid rgba(255, 255, 255, 0.90) !important;
        border-radius: 14px !important;
        padding: 0.60rem 1.1rem;
        font-weight: 600;
        box-shadow:
            6px 6px 14px rgba(163, 177, 198, 0.55),
            -6px -6px 14px rgba(255, 255, 255, 0.92);
        transition: all 0.18s ease;
    }
    div.stButton > button:hover {
        color: #059669 !important;
        border-color: rgba(16, 185, 129, 0.40) !important;
        transform: translateY(-1px);
    }
    div.stButton > button:active {
        transform: translateY(1px);
        box-shadow:
            inset 5px 5px 10px rgba(163, 177, 198, 0.62),
            inset -5px -5px 10px rgba(255, 255, 255, 0.90) !important;
    }

    /* Inset Neumorphic Wells for Inputs & Selectboxes */
    [data-testid="stTextInput"] input,
    [data-baseweb="select"] > div {
        background: rgba(229, 236, 246, 0.85) !important;
        color: #0f172a !important;
        border: 1px solid rgba(255, 255, 255, 0.70) !important;
        border-radius: 14px !important;
        box-shadow:
            inset 4px 4px 9px rgba(163, 177, 198, 0.55),
            inset -4px -4px 9px rgba(255, 255, 255, 0.92) !important;
    }
    [data-baseweb="select"] span {
        color: #0f172a !important;
    }

    /* Inset Neumorphic Pill Track for Tabs */
    [data-baseweb="tab-list"] {
        background: rgba(226, 233, 244, 0.78);
        backdrop-filter: blur(12px);
        padding: 6px;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.75);
        box-shadow:
            inset 4px 4px 10px rgba(163, 177, 198, 0.55),
            inset -4px -4px 10px rgba(255, 255, 255, 0.92);
        gap: 6px;
    }
    [data-baseweb="tab"] {
        border-radius: 13px !important;
        padding: 8px 18px !important;
        color: #475569 !important;
        font-weight: 600 !important;
    }
    [aria-selected="true"][data-baseweb="tab"] {
        background: linear-gradient(145deg, #ffffff, #e6edf7) !important;
        color: #059669 !important;
        border: 1px solid rgba(255, 255, 255, 0.95) !important;
        box-shadow:
            5px 5px 12px rgba(163, 177, 198, 0.50),
            -4px -4px 10px rgba(255, 255, 255, 0.95);
    }

    /* Custom Soft-Platinum Glass Cards */
    .glass-card {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.76), rgba(235, 241, 249, 0.56));
        backdrop-filter: blur(18px) saturate(150%);
        -webkit-backdrop-filter: blur(18px) saturate(150%);
        border: 1px solid rgba(255, 255, 255, 0.88);
        border-radius: 22px;
        padding: 18px 22px;
        margin: 12px 0;
        box-shadow:
            10px 10px 22px rgba(163, 177, 198, 0.50),
            -8px -8px 20px rgba(255, 255, 255, 0.92),
            inset 1px 1px 2px rgba(255, 255, 255, 0.95);
    }
    .glass-reason {
        border-left: 5px solid #0284c7;
        background: linear-gradient(135deg, rgba(240, 249, 255, 0.84), rgba(232, 241, 250, 0.65));
        color: #0f172a;
    }
    .glass-pos {
        border-top: 3px solid rgba(16, 185, 129, 0.65);
        background: linear-gradient(145deg, rgba(240, 253, 248, 0.80), rgba(232, 243, 245, 0.60));
        min-height: 220px;
    }
    .glass-neg {
        border-top: 3px solid rgba(239, 68, 68, 0.60);
        background: linear-gradient(145deg, rgba(254, 242, 242, 0.80), rgba(242, 236, 242, 0.60));
        min-height: 220px;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 12px;
        letter-spacing: 0.01em;
    }
    .inf-item {
        padding: 9px 12px;
        margin-bottom: 9px;
        border-radius: 13px;
        background: rgba(255, 255, 255, 0.62);
        border: 1px solid rgba(255, 255, 255, 0.88);
        box-shadow:
            3px 3px 8px rgba(163, 177, 198, 0.25),
            -2px -2px 6px rgba(255, 255, 255, 0.85);
        font-size: 0.90rem;
        line-height: 1.45;
        color: #1e293b;
    }
    .pill {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-right: 7px;
        letter-spacing: 0.03em;
    }
    .pill-pos {
        background: rgba(16, 185, 129, 0.16);
        color: #047857;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .pill-neg {
        background: rgba(239, 68, 68, 0.14);
        color: #b91c1c;
        border: 1px solid rgba(239, 68, 68, 0.32);
    }
    .stock-banner {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin: 10px 0 16px 0;
    }
    .stock-name {
        font-size: 1.38rem;
        font-weight: 700;
        color: #0f172a;
    }
    .stock-meta {
        font-size: 0.85rem;
        font-weight: 600;
        color: #334155;
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.85), rgba(226, 234, 246, 0.75));
        padding: 6px 14px;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.90);
        box-shadow:
            4px 4px 10px rgba(163, 177, 198, 0.40),
            -3px -3px 8px rgba(255, 255, 255, 0.90);
    }

    /* Glass Chart & Table Containers */
    [data-testid="stPlotlyChart"],
    [data-testid="stDataFrame"] {
        background: linear-gradient(145deg, rgba(255, 255, 255, 0.75), rgba(233, 240, 249, 0.58));
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.90);
        border-radius: 22px;
        padding: 14px;
        box-shadow:
            10px 10px 24px rgba(163, 177, 198, 0.52),
            -8px -8px 20px rgba(255, 255, 255, 0.92);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================== SCRAPER & RESOLVER CONFIG ====================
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
    "open demat", "terms of use", "privacy policy", "mutual fund directory",
    "copyright ©", "download our app", "investor charter", "sebi stock broker",
    "fake groups impersonating", "become a partner", "financial calculators",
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
    low = text.lower()
    for key, sym in COMMON_NSE_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", low):
            return sym

    skip_caps = {
        "BSE", "NSE", "SEBI", "GST", "NCLT", "IPO", "AGM", "EGM", "NCD", "FY",
        "QIP", "USA", "INR", "USD", "CEO", "CFO", "KMP", "ROC", "MTF", "ETF",
        "LIVE", "NEWS", "HOME", "INDIA", "MAPS", "LIMITED", "LTD", "LTP", "CR",
        "MO", "AWO", "MOD", "HC", "SCN", "CLIP", "AI", "EV", "CV", "MHCV",
    }
    for token in re.findall(r"\b([A-Z]{3,12})\b", text):
        if token not in skip_caps and token.lower() in COMMON_NSE_MAP:
            return COMMON_NSE_MAP[token.lower()]

    phrases = re.findall(r"\b([A-Z][a-zA-Z&]+(?:\s+[A-Z][a-zA-Z&]+){1,2})\b", text)
    for phrase in phrases[:3]:
        if any(w in phrase for w in ("India", "Stock", "Market", "Live", "News", "Today", "Board")):
            continue
        found = search_yahoo_indian_ticker(phrase)
        if found:
            return found
    return None


def _extract_next_data_items(soup: BeautifulSoup, source: str, base_url: str) -> List[Dict[str, str]]:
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
                ticker = (
                    f"{symbol.strip().upper()}.NS"
                    if isinstance(symbol, str) and re.fullmatch(r"[A-Z0-9&-]{2,15}", symbol.strip().upper())
                    else extract_ticker_from_text(full_text)
                )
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
    items: List[Dict[str, str]] = []
    error_msg = None
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        next_items = _extract_next_data_items(soup, source_name, url)
        items.extend(next_items[:limit])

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
    return {"items": sw["items"] + ma["items"], "errors": errors}


# ==================== ANALYZER ====================
def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def analyze_news_influences(news_items: List[Dict[str, str]]) -> Dict[str, Any]:
    positives: List[Dict[str, str]] = []
    negatives: List[Dict[str, str]] = []
    scores: List[float] = []

    for item in news_items:
        text = f"{item.get('title', '')}. {item.get('summary', '')}"
        low = text.lower()
        score = vader.polarity_scores(text)["compound"]

        pos_hits = [kw for kw in POSITIVE_KEYWORDS if kw in low]
        neg_hits = [kw for kw in NEGATIVE_KEYWORDS if kw in low]
        score += 0.14 * len(pos_hits) - 0.14 * len(neg_hits)
        scores.append(score)

        headline = item.get("title", "").strip()
        src = item.get("source", "News")
        if score >= 0.08 or (pos_hits and not neg_hits):
            tag_suffix = f" ({', '.join(pos_hits[:2])})" if pos_hits else ""
            positives.append({"tag": src, "text": f"{headline}{tag_suffix}"})
        elif score <= -0.08 or (neg_hits and not pos_hits):
            tag_suffix = f" ({', '.join(neg_hits[:2])})" if neg_hits else ""
            negatives.append({"tag": src, "text": f"{headline}{tag_suffix}"})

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
        positives.append({
            "tag": "Technicals",
            "text": f"Bullish alignment: Price (₹{live_price:,.2f}) trades above 20-SMA (₹{sma20:,.2f}) and 50-SMA (₹{sma50:,.2f}).",
        })
        reasons.append("Bullish trend structure favors accumulating on dips toward the 20-day moving average.")
    elif live_price < sma20 and live_price < sma50:
        negatives.append({
            "tag": "Technicals",
            "text": f"Downtrend pressure: Price sits below 20-SMA (₹{sma20:,.2f}) and 50-SMA (₹{sma50:,.2f}).",
        })
        reasons.append("Trading below key averages; wait for support confirmation near the 20-day low.")
    else:
        reasons.append("Range-bound between moving averages; entries near short-term support give better risk-reward.")

    if rsi14 < 35:
        positives.append({"tag": "Momentum", "text": f"Oversold RSI ({rsi14:.1f}) signals strong mean-reversion bounce potential."})
        reasons.append(f"RSI at {rsi14:.1f} reflects oversold territory.")
    elif rsi14 > 70:
        negatives.append({"tag": "Momentum", "text": f"Overbought RSI ({rsi14:.1f}) raises near-term profit-booking risk."})
        reasons.append(f"RSI at {rsi14:.1f} is stretched; avoid chasing highs and wait for a pullback.")
    else:
        positives.append({"tag": "Momentum", "text": f"Balanced RSI ({rsi14:.1f}) leaves healthy upside room."})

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
        action_bias = "ACCUMULATE SUPPORT"

    buy_low = round(min(ideal_low, ideal_high), 2)
    buy_high = round(max(ideal_low, ideal_high), 2)
    mid_entry = (buy_low + buy_high) / 2
    stop_loss = round(max(0.05, buy_low - 1.25 * atr14), 2)
    target_price = round(max(resistance_20d, mid_entry + 2.5 * atr14), 2)

    if sent["avg_sentiment"] <= -0.25:
        action_bias = "CAUTION / AVOID"
        reasons.append("Negative news sentiment increases short-term downside volatility risk.")
    elif sent["avg_sentiment"] >= 0.20 and rsi14 < 68:
        reasons.append("Positive news catalysts reinforce upside momentum.")

    avg_vol = float(hist["Volume"].tail(20).mean())
    curr_vol = float(hist["Volume"].iloc[-1])
    if avg_vol > 0 and curr_vol > 1.5 * avg_vol:
        positives.append({"tag": "Volume", "text": f"High participation: Today's volume is {curr_vol / avg_vol:.1f}x the 20-day average."})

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
        "positives": positives or [{"tag": "Status", "text": "No major positive catalysts detected yet."}],
        "negatives": negatives or [{"tag": "Status", "text": "No major negative risks detected yet."}],
        "history": hist,
    }


def render_influence_card(title: str, items: List[Dict[str, str]], positive: bool = True) -> str:
    card_cls = "glass-pos" if positive else "glass-neg"
    pill_cls = "pill-pos" if positive else "pill-neg"
    rows = []
    for item in items:
        tag = html.escape(item.get("tag", "Info"))
        txt = html.escape(item.get("text", ""))
        rows.append(f'<div class="inf-item"><span class="pill {pill_cls}">{tag}</span>{txt}</div>')
    return (
        f'<div class="glass-card {card_cls}">'
        f'<div class="card-title">{html.escape(title)}</div>'
        f'{"".join(rows)}'
        f'</div>'
    )


# ==================== UI ====================
st.markdown(
    """
    <div class="neo-hero">
        <h1>📈 India Live Stock Intel · Soft Platinum</h1>
        <p>
            Scrapes live market updates from <b>StockWatch.live/in</b> &amp; <b>Mirae Asset MAPS</b>,
            streams NSE/BSE prices via <b>yfinance</b>, and computes Buy Zones, Targets, Stop-Loss,
            Price Reasons &amp; Positive/Negative Catalysts. <i>(Educational use only — not SEBI advice.)</i>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ⚙️ Control Deck")
    if st.button("🔄 Refresh Live Scraped News", use_container_width=True):
        fetch_all_live_news.clear()

    st.divider()
    st.markdown("### 🔍 Search Any Stock")
    manual_input = st.text_input(
        "Ticker or Company Name",
        value="RELIANCE.NS",
        help="Examples: RELIANCE.NS, DIXON.NS, TATAMOTORS.NS, 'HDFC Bank', 'Vinati Organics'",
    )
    st.caption("Quick picks: `RELIANCE.NS`, `DIXON.NS`, `INFY.NS`, `ASHOKLEY.NS`, `TATAMOTORS.NS`")

with st.spinner("Syncing live feeds from StockWatch India & Mirae Asset MAPS..."):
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
            f"📌 {len(detected_tickers)} Stocks Detected in Live Scraped News (or use sidebar search)",
            ["(Use Sidebar Search)"] + detected_tickers,
        )
        if choice != "(Use Sidebar Search)":
            selected_ticker = choice

    if selected_ticker:
        related_news = [n for n in news_feed if n.get("ticker") == selected_ticker]
        news_tuple = tuple(tuple(sorted((k, str(v)) for k, v in n.items())) for n in related_news)
        try:
            with st.spinner(f"Analyzing {selected_ticker} via yfinance..."):
                res = analyze_stock(selected_ticker, news_tuple)

            st.markdown(
                f"""
                <div class="stock-banner">
                    <div class="stock-name">{html.escape(res['company_name'])} <span style="color:#059669;">({html.escape(res['ticker'])})</span></div>
                    <div class="stock-meta">Sector: {html.escape(str(res['sector']))} · RSI: {res['rsi14']} · P/E: {html.escape(str(res['pe_ratio']))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Live Price", f"₹{res['live_price']:,.2f}", f"{res['pct_change']:+.2f}%")
            c2.metric("Buy Zone", f"₹{res['buy_zone'][0]:,.2f} – ₹{res['buy_zone'][1]:,.2f}")
            c3.metric("Target Price", f"₹{res['target_price']:,.2f}")
            c4.metric("Stop-Loss", f"₹{res['stop_loss']:,.2f}")
            c5.metric("Bias", res["action_bias"])

            reason_text = html.escape(" ".join(res["reasons"]))
            st.markdown(
                f'<div class="glass-card glass-reason"><b>💡 Why This Price &amp; Setup:</b> {reason_text}</div>',
                unsafe_allow_html=True,
            )

            col_p, col_n = st.columns(2)
            with col_p:
                st.markdown(render_influence_card("✅ Positive Influences", res["positives"], positive=True), unsafe_allow_html=True)
            with col_n:
                st.markdown(render_influence_card("⚠️ Negative Influences & Risks", res["negatives"], positive=False), unsafe_allow_html=True)

            hist = res["history"].tail(90)
            fig = go.Figure()
            fig.add_trace(go.Candlestick(
                x=hist.index,
                open=hist["Open"],
                high=hist["High"],
                low=hist["Low"],
                close=hist["Close"],
                increasing_line_color="#059669",
                decreasing_line_color="#e11d48",
                name="Price",
            ))
            fig.add_trace(go.Scatter(x=hist.index, y=hist["SMA20"], line=dict(color="#d97706", width=1.8), name="20-SMA"))
            fig.add_trace(go.Scatter(x=hist.index, y=hist["SMA50"], line=dict(color="#0284c7", width=1.8), name="50-SMA"))

            fig.add_hrect(
                y0=res["buy_zone"][0],
                y1=res["buy_zone"][1],
                fillcolor="rgba(16, 185, 129, 0.16)",
                line_width=0,
                annotation_text="Buy Zone",
                annotation_position="top left",
                annotation_font_color="#047857",
            )
            fig.add_hline(
                y=res["target_price"],
                line_dash="dash",
                line_color="#059669",
                annotation_text=f"Target ₹{res['target_price']:,.2f}",
                annotation_font_color="#047857",
            )
            fig.add_hline(
                y=res["stop_loss"],
                line_dash="dash",
                line_color="#e11d48",
                annotation_text=f"Stop-Loss ₹{res['stop_loss']:,.2f}",
                annotation_font_color="#be123c",
            )
            fig.update_layout(
                template="plotly_white",
                height=500,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255, 255, 255, 0.45)",
                xaxis_rangeslider_visible=False,
                title=f"{res['ticker']} · 90-Day Price Action & Suggested Levels",
                yaxis_title="Price (INR)",
                font=dict(color="#1e293b"),
                xaxis=dict(gridcolor="rgba(148, 163, 184, 0.22)"),
                yaxis=dict(gridcolor="rgba(148, 163, 184, 0.22)"),
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Unable to load `{selected_ticker}`: {e}")

with tab2:
    if not news_feed:
        st.warning("No news items returned right now. You can still analyze any stock using the sidebar!")
    else:
        sources = sorted({n["source"] for n in news_feed})
        chosen_sources = st.multiselect("Filter by Source", options=sources, default=sources)
        filtered = [n for n in news_feed if n["source"] in chosen_sources]
        df_news = pd.DataFrame(filtered)
        st.dataframe(df_news[["source", "ticker", "timestamp", "title", "url"]], use_container_width=True, hide_index=True)
