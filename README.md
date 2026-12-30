# India Stock Intel

India Financial Intelligence Engine — a Streamlit dashboard for Indian listed companies.

## What it does

- **Dashboard** — NIFTY 50 and India VIX metrics plus the latest live market events.
- **Stock** — live price (auto-refreshes every 60s), news feed, event analysis, historical analogues, and a quant forecast (Kalman filter + conformal prediction + Monte Carlo fan chart + walk-forward validation).
- **Events** — searchable feed of corporate filings scraped from StockWatch and Mirae Asset MAPS with financial sentiment scoring.
- **Sectors** — NSE hierarchy treemap sized by turnover and news weight, coloured by 1-day return.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI and page routing |
| `scraper_engine.py` | Live event scraping, ticker resolution, sentiment scoring |
| `hierarchy_engine.py` | NSE sector taxonomy, treemap/sunburst/sankey builders |
| `quant_event_engine.py` | Feature engineering, prediction ensemble, event analysis |
| `requirements.txt` | Python dependencies |
| `packages` | System packages (Chromium for headless scraping) |
| `.streamlit/config.toml` | Theme settings |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

Push to GitHub and deploy on Streamlit Community Cloud, or run on any host with Python 3.10+.
The `packages` file declares Chromium packages for Streamlit Cloud so the Selenium fallback works.

## Notes

- Price data comes from Yahoo Finance and may be delayed.
- The forecast is a statistical model output, not a guarantee.
- When live feeds fail, a built-in snapshot is used and labelled in the sidebar's "Feed status".
