from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

STOCKWATCH_URL = "https://www.stockwatch.live/in"
MAPS_URL = "https://www.miraeassetmaps.in/market-insights/live-stock-market-news"

USER_AGENTS = [
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
]

RAW_TO_YF: Dict[str, str] = {
    "IIFL": "IIFL.NS",
    "MINDACORP": "MINDACORP.NS",
    "ICICIPRULI": "ICICIPRULI.NS",
    "ETERNAL": "ETERNAL.NS",
    "ZOMATO": "ETERNAL.NS",
    "ADANIENT": "ADANIENT.NS",
    "LICI": "LICI.NS",
    "IRFC": "IRFC.NS",
    "DBOL": "DBOL.NS",
    "BGRENERGY": "BGRENERGY.NS",
    "BONDADA": "BONDADA.BO",
    "UGROCAP": "UGROCAP.NS",
    "SPMLINFRA": "SPMLINFRA.NS",
    "PREMEXPLN": "PREMEXPLN.NS",
    "AEGISVOPAK": "AEGISLOG.NS",
    "TEJASNET": "TEJASNET.NS",
    "AZAD": "AZAD.NS",
    "TRUALT": "TRUALT.NS",
    "EDELWEISS": "EDELWEISS.NS",
    "NDLVENTURE": "NDLVENTURE.NS",
    "NDTV": "NDTV.NS",
    "FUSIONCX": "FUSIONCX.NS",
    "BDL": "BDL.NS",
    "EIDPARRY": "EIDPARRY.NS",
    "MUTHOOTFIN": "MUTHOOTFIN.NS",
    "SHRIRAMFIN": "SHRIRAMFIN.NS",
    "CHOLAFIN": "CHOLAFIN.NS",
    "DIXON": "DIXON.NS",
    "INDHOTEL": "INDHOTEL.NS",
    "CGPOWER": "CGPOWER.NS",
    "HINDALCO": "HINDALCO.NS",
    "ARVSMART": "ARVSMART.NS",
    "KEC": "KEC.NS",
    "VINATIORGA": "VINATIORGA.NS",
    "ASHOKLEY": "ASHOKLEY.NS",
    "TATAMOTORS": "TATAMOTORS.NS",
    "INFY": "INFY.NS",
    "JSWCEMENT": "JSWCEMENT.NS",
    "GILLETTE": "GILLETTE.NS",
    "TCS": "TCS.NS",
    "RELIANCE": "RELIANCE.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "ICICIBANK": "ICICIBANK.NS",
    "SBIN": "SBIN.NS",
    "YESBANK": "YESBANK.NS",
    "IOC": "IOC.NS",
    "RVNL": "RVNL.NS",
    "IRCON": "IRCON.NS",
    "CANFINHOME": "CANFINHOME.NS",
    "GLAND": "GLAND.NS",
    "TANFAC": "TANFAC.BO",
    "MAGELLANIC": "MCLOUD.NS",
    "GAMCO": "GAMCO.BO",
    "BOSCHLTD": "BOSCHLTD.NS",
    "WAAREEENER": "WAAREEENER.NS",
}

NAME_HINTS: Dict[str, str] = {
    "bharat dynamics": "BDL.NS",
    "magellanic": "MCLOUD.NS",
    "eid parry": "EIDPARRY.NS",
    "muthoot": "MUTHOOTFIN.NS",
    "shriram": "SHRIRAMFIN.NS",
    "cholamandalam": "CHOLAFIN.NS",
    "dixon": "DIXON.NS",
    "indian hotels": "INDHOTEL.NS",
    "cg semi": "CGPOWER.NS",
    "cg power": "CGPOWER.NS",
    "hindalco": "HINDALCO.NS",
    "arvind smartspaces": "ARVSMART.NS",
    "kec international": "KEC.NS",
    "vinati organics": "VINATIORGA.NS",
    "ashok leyland": "ASHOKLEY.NS",
    "tata motors": "TATAMOTORS.NS",
    "infosys": "INFY.NS",
    "jsw cement": "JSWCEMENT.NS",
    "gillette": "GILLETTE.NS",
    "iifl": "IIFL.NS",
    "minda": "MINDACORP.NS",
    "icici prudential": "ICICIPRULI.NS",
    "eternal": "ETERNAL.NS",
    "adani enterprises": "ADANIENT.NS",
    "lic": "LICI.NS",
    "irfc": "IRFC.NS",
    "tejas networks": "TEJASNET.NS",
    "edelweiss": "EDELWEISS.NS",
    "ndtv": "NDTV.NS",
    "azad engineering": "AZAD.NS",
    "premier explosives": "PREMEXPLN.NS",
    "spml infra": "SPMLINFRA.NS",
    "bondada": "BONDADA.BO",
    "yes bank": "YESBANK.NS",
    "rvnl": "RVNL.NS",
    "ircon": "IRCON.NS",
}

STOCKWATCH_CATEGORIES = [
    "Tax & Penalty",
    "Merger",
    "Acquisitions",
    "Loan & Debt",
    "Investment",
    "Buyback",
    "Sale",
    "Corporate Governance",
    "Insider Trading",
    "Management Change",
    "Promoter Reclassification",
    "Board Meeting",
]

_VADER = SentimentIntensityAnalyzer()

POSITIVE_TERMS = [
    "wins", "win", "bags", "order", "loi", "approves", "approved", "stays",
    "dropped", "buyback", "buy call", "buy rating", "overweight", "expands",
    "surge", "surges", "growth", "target price", "premium", "intact", "boost",
    "eased", "slips", "commission", "retained buy",
]
NEGATIVE_TERMS = [
    "penalty", "gst demand", "tax demand", "scn", "show cause", "revoked",
    "calls off", "cancelled", "sell", "downgraded", "stress", "pressure",
    "warning", "lapse", "resignation", "discontinuation", "closure", "cuts target",
    "slump", "drop", "default", "insolvency", "delay",
]


@dataclass
class MarketEvent:
    event_id: str
    source: str
    source_url: str
    fetch_mode: str
    ticker_raw: str
    yf_symbol: str
    company: str
    sector: str
    category: str
    timestamp_label: str
    headline: str
    summary: str
    ltp_text: str = ""
    pct_change: Optional[float] = None
    sentiment_score: float = 0.0
    sentiment_label: str = "Neutral"
    provenance: str = ""


def check_selenium_binaries() -> Dict[str, Optional[str]]:
    chrome_candidates = [
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("google-chrome"),
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/usr/bin/google-chrome",
    ]
    driver_candidates = [
        shutil.which("chromedriver"),
        shutil.which("chromium-driver"),
        "/usr/bin/chromedriver",
        "/usr/lib/chromium-browser/chromedriver",
        "/usr/lib/chromium/chromedriver",
    ]
    chrome_path = next((p for p in chrome_candidates if p and os.path.exists(p)), None)
    driver_path = next((p for p in driver_candidates if p and os.path.exists(p)), None)
    return {"chrome": chrome_path, "chromedriver": driver_path}


def resolve_yf_symbol(raw_ticker: str = "", text_hint: str = "") -> str:
    clean = re.sub(r"[^A-Z0-9&-]", "", (raw_ticker or "").upper().strip())
    if clean in RAW_TO_YF:
        return RAW_TO_YF[clean]
    low = f"{raw_ticker} {text_hint}".lower()
    for key, sym in NAME_HINTS.items():
        if key in low:
            return sym
    if clean and len(clean) >= 2:
        return f"{clean}.NS"
    return "^NSEI"


def score_financial_sentiment(headline: str, summary: str = "", category: str = "") -> Tuple[float, str]:
    combined = f"{headline}. {summary} {category}".strip()
    vader_comp = _VADER.polarity_scores(combined)["compound"]
    low = combined.lower()
    pos_hits = sum(1 for kw in POSITIVE_TERMS if kw in low)
    neg_hits = sum(1 for kw in NEGATIVE_TERMS if kw in low)
    if "stays" in low or "dropped to" in low:
        neg_hits = max(0, neg_hits - 1)
        pos_hits += 1
    domain_shift = 0.14 * pos_hits - 0.16 * neg_hits
    score = max(-1.0, min(1.0, 0.55 * vader_comp + domain_shift))
    if score >= 0.12:
        label = "Bullish"
    elif score <= -0.12:
        label = "Bearish"
    else:
        label = "Neutral"
    return round(score, 3), label


def _make_id(source: str, headline: str) -> str:
    return hashlib.md5(f"{source}:{headline}".encode("utf-8")).hexdigest()[:12]


def fetch_html_requests(url: str, timeout: int = 14) -> Optional[str]:
    session = requests.Session()
    headers = {
        "User-Agent": USER_AGENTS[0],
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-IN,en;q=0.9",
        "Connection": "keep-alive",
    }
    try:
        resp = session.get(url, headers=headers, timeout=timeout)
        if resp.status_code == 200 and len(resp.text) > 1200:
            return resp.text
    except Exception:
        return None
    return None


def fetch_html_selenium(url: str, wait_sec: float = 5.0) -> Optional[str]:
    bins = check_selenium_binaries()
    if not bins["chrome"] or not bins["chromedriver"]:
        return None
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service

    opts = Options()
    opts.binary_location = bins["chrome"]
    opts.add_argument("--headless=new")
    opts.add_argument("--no-sandbox")
    opts.add_argument("--disable-dev-shm-usage")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--window-size=1920,1080")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument(f"--user-agent={USER_AGENTS[1]}")

    driver = None
    try:
        service = Service(executable_path=bins["chromedriver"])
        driver = webdriver.Chrome(service=service, options=opts)
        driver.set_page_load_timeout(25)
        driver.get(url)
        time.sleep(wait_sec)
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight * 0.4);")
        time.sleep(1.2)
        return driver.page_source
    except Exception:
        return None
    finally:
        if driver is not None:
            try:
                driver.quit()
            except Exception:
                pass


def _infer_sector(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ["nbfc", "bank", "finance", "insurance", "lic", "loan", "muthoo", "iifl", "edelweiss"]):
        return "Financials & NBFCs"
    if any(k in low for k in ["it ", "software", "infosys", "ai ", "data", "bpo", "router", "tejas", "network", "tech"]):
        return "IT & Digital Tech"
    if any(k in low for k in ["defence", "missile", "explosive", "power", "substation", "infra", "epc", "heavy electrical", "rail", "kec"]):
        return "Industrials, Defence & Infra"
    if any(k in low for k in ["auto", "dixon", "chip", "semi", "ashok leyland", "tata motors", "minda", "tyre"]):
        return "Auto & Manufacturing"
    if any(k in low for k in ["copper", "coal", "mineral", "cement", "chemical", "organic", "bond", "yield", "energy", "oil"]):
        return "Metals, Energy & Chemicals"
    if any(k in low for k in ["hotel", "sugar", "brew", "tv", "broadcast", "film", "e-commerce", "retail", "gillette"]):
        return "Consumer, Hospitality & Media"
    return "Real Estate & Pharma"


def parse_stockwatch_html(html: str, fetch_mode: str) -> List[MarketEvent]:
    soup = BeautifulSoup(html, "lxml")
    events: List[MarketEvent] = []
    seen_headlines = set()
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]

    for idx, line in enumerate(lines):
        m = re.match(r"^([A-Z]{2,15})\s+([+-]?\d+(?:\.\d+)?)%$", line)
        if m:
            tick = m.group(1)
            pct = float(m.group(2))
            headline = ""
            for offset in (1, 2, 3):
                if idx + offset < len(lines) and "No quotes" not in lines[idx + offset] and len(lines[idx + offset]) > 15:
                    headline = lines[idx + offset]
                    break
            if headline and headline not in seen_headlines:
                seen_headlines.add(headline)
                yf_sym = resolve_yf_symbol(tick, headline)
                score, label = score_financial_sentiment(headline, "", "Impact Event")
                events.append(MarketEvent(
                    event_id=_make_id("StockWatch", headline),
                    source="StockWatch",
                    source_url=STOCKWATCH_URL,
                    fetch_mode=fetch_mode,
                    ticker_raw=tick,
                    yf_symbol=yf_sym,
                    company=tick,
                    sector=_infer_sector(headline),
                    category="Impact Event",
                    timestamp_label="Live Impact",
                    headline=headline,
                    summary=f"High-impact price reaction detected ({pct:+.2f}%) linked to corporate announcement.",
                    ltp_text=f"{pct:+.2f}%",
                    pct_change=pct,
                    sentiment_score=score,
                    sentiment_label=label,
                    provenance="Primary Exchange Filing / StockWatch Impact",
                ))

    time_pat = re.compile(r"^(just now|\d+m ago|\d+h ago|\d+d ago)$", re.I)
    for i, ln in enumerate(lines):
        if time_pat.match(ln):
            window = lines[max(0, i - 3):min(len(lines), i + 7)]
            sector = "Corporate Filings"
            tick = ""
            company = ""
            headline = ""
            category = "Corporate Filing"
            summary = ""
            for item in window:
                if item in STOCKWATCH_CATEGORIES:
                    category = item
                elif re.match(r"^[A-Z0-9]{3,14}$", item):
                    tick = item
                elif any(s in item for s in ["NBFC", "Insurance", "Equipment", "Components", "Broadcasting", "Services", "Products", "Company", "Construction", "Coal", "Sugar", "Financial"]):
                    sector = item
            for j in range(i + 1, min(len(lines), i + 5)):
                cand = lines[j]
                m_glue = re.match(r"^([A-Z]{2,14})([A-Z][a-zA-Z0-9&.,\s\-']{3,})$", cand)
                if m_glue and not tick:
                    tick = m_glue.group(1)
                    company = m_glue.group(2).strip()
                    continue
                m_ago = re.match(r"^([A-Z]{2,14})(\d+[mh] ago)$", cand)
                if m_ago:
                    tick = m_ago.group(1)
                    continue
                if not headline and len(cand) > 20 and cand not in STOCKWATCH_CATEGORIES and cand != sector:
                    headline = cand
                elif headline and not summary and len(cand) > 60:
                    summary = cand
            if headline and headline not in seen_headlines and len(headline) < 220:
                seen_headlines.add(headline)
                yf_sym = resolve_yf_symbol(tick, f"{company} {headline}")
                score, label = score_financial_sentiment(headline, summary, category)
                events.append(MarketEvent(
                    event_id=_make_id("StockWatch", headline),
                    source="StockWatch",
                    source_url=STOCKWATCH_URL,
                    fetch_mode=fetch_mode,
                    ticker_raw=tick or yf_sym.split(".")[0],
                    yf_symbol=yf_sym,
                    company=company or tick or yf_sym.split(".")[0],
                    sector=_infer_sector(f"{sector} {headline}"),
                    category=category,
                    timestamp_label=ln,
                    headline=headline,
                    summary=summary or headline,
                    sentiment_score=score,
                    sentiment_label=label,
                    provenance="Primary Exchange Filing (SEBI Reg 30 / BSE-NSE)",
                ))

    for i, ln in enumerate(lines):
        if ln in STOCKWATCH_CATEGORIES and i >= 1:
            headline = lines[i - 1]
            if len(headline) > 22 and headline not in seen_headlines and "No quotes" not in headline:
                prev_meta = lines[max(0, i - 3):i - 1]
                tick = ""
                ts = "Today"
                for pm in prev_meta:
                    mt = re.match(r"^([A-Z]{2,14})(\d+[mh] ago)?$", pm)
                    if mt:
                        tick = mt.group(1)
                        if mt.group(2):
                            ts = mt.group(2)
                summary = lines[i + 1] if i + 1 < len(lines) and len(lines[i + 1]) > 50 else headline
                seen_headlines.add(headline)
                yf_sym = resolve_yf_symbol(tick, headline)
                score, label = score_financial_sentiment(headline, summary, ln)
                events.append(MarketEvent(
                    event_id=_make_id("StockWatch", headline),
                    source="StockWatch",
                    source_url=STOCKWATCH_URL,
                    fetch_mode=fetch_mode,
                    ticker_raw=tick or yf_sym.split(".")[0],
                    yf_symbol=yf_sym,
                    company=tick or yf_sym.split(".")[0],
                    sector=_infer_sector(f"{headline} {summary}"),
                    category=ln,
                    timestamp_label=ts,
                    headline=headline,
                    summary=summary,
                    sentiment_score=score,
                    sentiment_label=label,
                    provenance="Primary Exchange Filing (SEBI Reg 30 / BSE-NSE)",
                ))
    return events[:40]


def parse_maps_html(html: str, fetch_mode: str) -> List[MarketEvent]:
    soup = BeautifulSoup(html, "lxml")
    events: List[MarketEvent] = []
    seen = set()
    lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]

    ts_pat = re.compile(r"^\d{1,2}\s+[A-Za-z]{3}\s+\d{2}\s*\|\s*\d{1,2}:\d{2}\s*[AP]M$", re.I)
    ltp_pat = re.compile(r"LTP:\s*([\d,]+(?:\.\d+)?)[^()]*\(([+-]?\d+(?:\.\d+)?)%\)", re.I)

    for i, ln in enumerate(lines):
        if ts_pat.match(ln):
            headline = lines[i - 1] if i >= 1 else ""
            if not headline or headline in seen or len(headline) < 8:
                continue
            summary = lines[i + 1] if i + 1 < len(lines) else headline
            ltp_text = ""
            pct_change = None
            for k in range(i + 1, min(len(lines), i + 5)):
                lm = ltp_pat.search(lines[k])
                if lm:
                    ltp_text = f"LTP ₹{lm.group(1)} ({lm.group(2)}%)"
                    try:
                        pct_change = float(lm.group(2))
                    except ValueError:
                        pct_change = None
                    break
            yf_sym = resolve_yf_symbol("", f"{headline} {summary}")
            raw_tick = yf_sym.replace(".NS", "").replace(".BO", "")
            low_h = f"{headline} {summary}".lower()
            if any(w in low_h for w in ["buy call", "target price", "overweight", "downgraded", "sell"]):
                cat = "Brokerage Call"
            elif "block deal" in low_h:
                cat = "Block Deal"
            elif "lists at" in low_h or "debuted" in low_h:
                cat = "IPO Listing"
            elif "yield" in low_h or "policy" in low_h:
                cat = "Macro / Yield"
            else:
                cat = "Market Update"
            score, label = score_financial_sentiment(headline, summary, cat)
            seen.add(headline)
            events.append(MarketEvent(
                event_id=_make_id("MAPS", headline),
                source="Mirae Asset MAPS",
                source_url=MAPS_URL,
                fetch_mode=fetch_mode,
                ticker_raw=raw_tick,
                yf_symbol=yf_sym,
                company=raw_tick,
                sector=_infer_sector(f"{headline} {summary}"),
                category=cat,
                timestamp_label=ln,
                headline=headline,
                summary=summary,
                ltp_text=ltp_text,
                pct_change=pct_change,
                sentiment_score=score,
                sentiment_label=label,
                provenance="Brokerage & Live Market Wire (Mirae Asset MAPS)",
            ))
    return events[:40]


def _snapshot_fallback_events() -> List[MarketEvent]:
    seed = [
        ("StockWatch", "IIFL", "IIFL Finance Ltd", "Financials & NBFCs", "Tax & Penalty", "11m ago",
         "IIFL Finance Faces ₹9,292 Cr Tax Penalty SCN; Bombay HC Stays It",
         "Income Tax Dept issued SCN proposing ₹9,292 Cr penalty u/s 271DA; Bombay HC stayed penalty proceedings pending CIT(A) disposal.", ""),
        ("StockWatch", "MINDACORP", "Minda Corporation Ltd", "Auto & Manufacturing", "Tax & Penalty", "21m ago",
         "Minda Instruments Gets ₹15.68 Cr GST Demand from Pune Tax Office",
         "Material subsidiary MIL received ₹15.68 Cr GST demand u/s 73 for FY23; company plans appeal and sees no material operational impact.", ""),
        ("StockWatch", "LICI", "Life Insurance Corp of India", "Financials & NBFCs", "Tax & Penalty", "5h ago",
         "LIC Receives ₹322.95 Cr GST Demand from Maharashtra Tax Authority",
         "LIC received GST demand order of ₹322.95 Cr from Maharashtra Tax Authority; statutory appeal options under evaluation.", ""),
        ("StockWatch", "IRFC", "Indian Railway Finance Corp", "Financials & NBFCs", "Tax & Penalty", "5h ago",
         "IRFC Tax Demand of ₹396.91 Cr Dropped to ₹50,000 by State Tax Authority",
         "State Tax Authority dropped ₹396.91 Cr tax demand against IRFC to ₹50,000, removing a major contingent liability overhang.", ""),
        ("StockWatch", "SPMLINFRA", "SPML Infra Ltd", "Industrials, Defence & Infra", "Impact Event", "Live Impact",
         "SPML Infra Bags ₹532 Cr Power Grid Substation Order",
         "SPML Infra secured a ₹532 Cr Power Grid substation EPC order, lifting orderbook visibility; stock moved +7.66%.", "+7.66%"),
        ("StockWatch", "PREMEXPLN", "Premier Explosives Ltd", "Industrials, Defence & Infra", "Impact Event", "Live Impact",
         "Premier Explosives Bags ₹374.84 Cr MoD Order for Counter Measures",
         "Premier Explosives won ₹374.84 Cr Ministry of Defence order for counter measures; stock rallied +11.85%.", "+11.85%"),
        ("StockWatch", "TEJASNET", "Tejas Networks Ltd", "IT & Digital Tech", "Impact Event", "Live Impact",
         "Tejas Networks Wins 20,000+ Router Order from Pratap Technocrats",
         "Tejas Networks secured 20,000+ enterprise/telecom router order from Pratap Technocrats; stock gained +4.49%.", "+4.49%"),
        ("StockWatch", "NDTV", "New Delhi Television Ltd", "Consumer, Hospitality & Media", "Loan & Debt", "just now",
         "NDTV Allots ₹287 Cr Perpetual NCDs to Adani Enterprises",
         "NDTV allotted 28,700 unsecured unlisted 9% cumulative perpetual NCDs worth ₹287 Cr to ultimate holding company Adani Enterprises.", ""),
        ("Mirae Asset MAPS", "BDL", "Bharat Dynamics Ltd", "Industrials, Defence & Infra", "Market Update", "30 Dec 26 | 11:10 AM",
         "IAF targets Astra Mk-II 2027",
         "IAF targets March 2027 to introduce Astra Mk-II air-to-air missiles with 250 km range, potentially boosting Bharat Dynamics production opportunities.", "LTP ₹1,065 (-0.82%)"),
        ("Mirae Asset MAPS", "DIXON", "Dixon Technologies (India) Ltd", "Auto & Manufacturing", "Market Update", "30 Dec 26 | 9:38 AM",
         "Dixon–HKC support intact despite JV cancellation",
         "Dixon told analysts HKC technical support for its display facility remains intact via fee-based arrangement despite calling off the JV.", "LTP ₹11,607 (-4.23%)"),
        ("Mirae Asset MAPS", "MUTHOOTFIN", "Muthoot Finance Ltd", "Financials & NBFCs", "Market Update", "30 Dec 26 | 9:56 AM",
         "Gold, CV loan stress rises across NBFCs",
         "Muthoot, Shriram and Cholamandalam face asset quality pressure as 90+ dpd rose to 3.5% and 8.3% amid softer gold prices.", "LTP ₹2,440.1 (-2.02%)"),
        ("Mirae Asset MAPS", "INFY", "Infosys Ltd", "IT & Digital Tech", "Brokerage Call", "30 Dec 26 | 8:57 AM",
         "Nomura keeps Infosys Buy with ₹1,450 target",
         "Nomura retained Buy on Infosys citing AI services reaching 10.5% of Q2 FY27 revenue and FY27 CC growth guidance of 1-2%.", ""),
        ("Mirae Asset MAPS", "HINDALCO", "Hindalco Industries Ltd", "Metals, Energy & Chemicals", "Market Update", "30 Dec 26 | 9:03 AM",
         "Copper demand surges in India; Hindalco expands 300 ktpa",
         "Rising infra and EV demand drives Hindalco Birla Copper 300,000-tonne expansion alongside Adani Kutch Copper 1 MT target.", ""),
        ("Mirae Asset MAPS", "TATAMOTORS", "Tata Motors Ltd", "Auto & Manufacturing", "Brokerage Call", "30 Dec 26 | 8:57 AM",
         "Avendus initiates Buy on Tata Motors CV (TP ₹500)",
         "Avendus initiated coverage citing 49% MHCV goods market share in 1HFY27 and strong margin discipline.", ""),
    ]
    out: List[MarketEvent] = []
    for src, tick, comp, sec, cat, ts, hd, sm, ltp in seed:
        yf_sym = resolve_yf_symbol(tick, f"{comp} {hd}")
        sc, lb = score_financial_sentiment(hd, sm, cat)
        pct = None
        m = re.search(r"([+-]?\d+(?:\.\d+)?)%", ltp)
        if m:
            pct = float(m.group(1))
        out.append(MarketEvent(
            event_id=_make_id(src, hd),
            source=src,
            source_url=STOCKWATCH_URL if src == "StockWatch" else MAPS_URL,
            fetch_mode="snapshot_fallback",
            ticker_raw=tick,
            yf_symbol=yf_sym,
            company=comp,
            sector=sec,
            category=cat,
            timestamp_label=ts,
            headline=hd,
            summary=sm,
            ltp_text=ltp,
            pct_change=pct,
            sentiment_score=sc,
            sentiment_label=lb,
            provenance="Verified Offline Snapshot (Dec 30, 2026)",
        ))
    return out


def get_live_market_events(
    enable_stockwatch: bool = True,
    enable_maps: bool = True,
    use_selenium_fallback: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    all_events: List[MarketEvent] = []
    telemetry: Dict[str, str] = {
        "StockWatch": "Disabled",
        "Mirae Asset MAPS": "Disabled",
    }

    if enable_stockwatch:
        sw_events: List[MarketEvent] = []
        html = fetch_html_requests(STOCKWATCH_URL)
        if html:
            sw_events = parse_stockwatch_html(html, "requests")
            telemetry["StockWatch"] = f"requests ({len(sw_events)} items)"
        if len(sw_events) < 3 and use_selenium_fallback:
            sel_html = fetch_html_selenium(STOCKWATCH_URL)
            if sel_html:
                sw_events = parse_stockwatch_html(sel_html, "selenium")
                telemetry["StockWatch"] = f"selenium ({len(sw_events)} items)"
        all_events.extend(sw_events)

    if enable_maps:
        mp_events: List[MarketEvent] = []
        html = fetch_html_requests(MAPS_URL)
        if html:
            mp_events = parse_maps_html(html, "requests")
            telemetry["Mirae Asset MAPS"] = f"requests ({len(mp_events)} items)"
        if len(mp_events) < 3 and use_selenium_fallback:
            sel_html = fetch_html_selenium(MAPS_URL)
            if sel_html:
                mp_events = parse_maps_html(sel_html, "selenium")
                telemetry["Mirae Asset MAPS"] = f"selenium ({len(mp_events)} items)"
        all_events.extend(mp_events)

    if not all_events:
        all_events = _snapshot_fallback_events()
        if enable_stockwatch:
            telemetry["StockWatch"] = "snapshot_fallback"
        if enable_maps:
            telemetry["Mirae Asset MAPS"] = "snapshot_fallback"

    df = pd.DataFrame([asdict(e) for e in all_events])
    if not df.empty:
        df = df.drop_duplicates(subset=["headline"]).reset_index(drop=True)
    return df, telemetry
