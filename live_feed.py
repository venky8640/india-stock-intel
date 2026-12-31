"""Live page: BSE corporate announcements."""
import html
from datetime import datetime, timedelta, timezone

import requests
import streamlit as st

API = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
PDF = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/",
           "Origin": "https://www.bseindia.com", "Accept": "application/json"}


@st.cache_data(ttl=60, show_spinner=False)
def fetch(page: int) -> list:
    today = datetime.now(timezone(timedelta(hours=5, minutes=30)))
    params = {"pageno": page, "strCat": "-1", "strPrevDate": (today - timedelta(days=1)).strftime("%Y%m%d"),
              "strScrip": "", "strSearch": "P", "strToDate": today.strftime("%Y%m%d"),
              "strType": "C", "subcategory": "-1"}
    r = requests.get(API, params=params, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return r.json()["Table"]


def card_html(a: dict) -> str:
    def esc(key):
        return html.escape(str(a.get(key) or "")).replace("$", "&#36;")

    pdf = f" · <a href='{PDF}{esc('ATTACHMENTNAME')}' target='_blank'>Open filing</a>" if a.get("ATTACHMENTNAME") else ""
    when = esc("NEWS_DT").replace("T", " ")[:16]
    return (f"<div class='card'><span class='tag'>{esc('CATEGORYNAME') or 'Other'}</span>"
            f"<span class='muted'>{when} IST{pdf}</span><br><b>{esc('SLONGNAME')}</b> "
            f"<span class='muted'>{esc('SCRIP_CD')}</span><br>{esc('HEADLINE') or esc('NEWSSUB')}</div>")


@st.fragment(run_every=60)
def render():
    st.title("Live")
    search, page_box = st.columns([3, 1])
    query = search.text_input("Search company, code or category").lower()
    page = page_box.number_input("Page", min_value=1, value=1)
    try:
        rows = fetch(int(page))
    except Exception as exc:
        st.error(f"Could not load BSE announcements ({type(exc).__name__}). BSE may be blocking this server.")
        st.link_button("Open announcements on BSE", "https://www.bseindia.com/corporates/ann.html")
        return
    keys = ("SLONGNAME", "SCRIP_CD", "CATEGORYNAME", "HEADLINE")
    shown = [a for a in rows if query in " ".join(str(a.get(k)) for k in keys).lower()]
    if not shown:
        st.info("No announcements match on this page.")
    for a in shown:
        st.markdown(card_html(a), unsafe_allow_html=True)
