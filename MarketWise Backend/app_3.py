import os
import math
import json
import time
import logging
from datetime import datetime, timedelta, timezone
import random
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from html import unescape

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dateutil import tz
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_cors import cross_origin

app = Flask(__name__)          # <-- keep ONLY this one
CORS(
    app,
    resources={r"/predict": {"origins": ["http://localhost:5500", "http://127.0.0.1:5500"]}},
    supports_credentials=False
)

# --- Load .env early so all env vars are available ---
from dotenv import load_dotenv
load_dotenv()

# Fast mode toggle (default ON). Set FAST_MODE=0 to restore full mode.
FAST_MODE = os.getenv("FAST_MODE", "1") == "1"

# NEW: force RSS fallback (skip NewsAPI completely) - kept for compatibility, not used now
FORCE_RSS = os.getenv("FORCE_RSS", "0") == "1"

# --- NewsAPI rate-limit guard (unused now but kept for compatibility) ---
_NEWSAPI_COOLDOWN_UNTIL = 0  # unix seconds until which we must skip NewsAPI
_NEWSAPI_COOLDOWN_SEC = int(os.getenv("NEWSAPI_COOLDOWN_SEC", "300"))  # default 15 minutes

# --- Optional heavy imports (handled gracefully) ---
USE_FINBERT = True
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
except Exception:
    USE_FINBERT = False

# In fast mode, skip FinBERT download/compute and use VADER
if FAST_MODE:
    USE_FINBERT = False

# Light sentiment always available
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

from sklearn.linear_model import LogisticRegression  # (kept; not used after switch)
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

# Extra provider for fallback daily data (Stooq)
try:
    from pandas_datareader import data as pdr
    _HAS_PDR = True
except Exception:
    _HAS_PDR = False

# ====================
# Zerodha / KiteConnect (NEW)
# ====================
from kiteconnect import KiteConnect, KiteTicker
import threading
from collections import deque

# --------------------
# Config & Globals
# --------------------
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")          # kept for compatibility (unused now)
ALPHAVANTAGE_KEY = os.getenv("ALPHAVANTAGE_KEY")  # optional fallback

# Zerodha env
ZERODHA_API_KEY = os.getenv("ZERODHA_API_KEY")
ZERODHA_API_SECRET = os.getenv("ZERODHA_API_SECRET")
ZERODHA_ENCTOKEN = os.getenv("ZERODHA_ENCTOKEN")
ZERODHA_ACCESS_TOKEN = os.getenv("ZERODHA_ACCESS_TOKEN")  # optional cache

# Google Gemini
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()

_kite = None
_kite_instruments = {}   # {(exchange, tradingsymbol): instrument_token}
_live_ticks = {}         # {tradingsymbol: deque of recent ticks}
_ws_thread = None
_ws_running = False

FINBERT_MODEL_NAME = "yiyanghkust/finbert-tone"
_finbert_tokenizer = None
_finbert_model = None
_vader = None

# Cache simple stuff to avoid rate limits
_price_cache = {}
_news_cache = {}

# --- Hardcoded Zerodha index tokens (avoid INDICES CSV flakiness) ---
INDEX_TOKENS = {
    "NIFTY 50": 256265,
    "NIFTY BANK": 260105,
    "NIFTY FIN SERVICE": 257801,
    "NIFTY NEXT 50": 270825,
    "NIFTY MIDCAP 50": 131329,
}

# --------------------
# Utilities
# --------------------
def now_utc():
    return datetime.now(timezone.utc)

def to_utc(ts):
    if isinstance(ts, str):
        try:
            return pd.to_datetime(ts, utc=True)
        except Exception:
            return None
    if isinstance(ts, datetime):
        return ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    return None

def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default

def rsi(series, period=14):
    delta = series.diff()
    up = (delta.clip(lower=0)).ewm(alpha=1/period, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = up / (down + 1e-12)
    return 100 - (100 / (1 + rs))

def zscore(series, window=20):
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / (std + 1e-12)

def pct_change(series, periods=1):
    return series.pct_change(periods=periods).replace([np.inf, -np.inf], np.nan)

def log_return(series, periods=1):
    return np.log(series / series.shift(periods))

def ema(series, span=10):
    return series.ewm(span=span, adjust=False).mean()

def fillna_df(df):
    return df.replace([np.inf, -np.inf], np.nan).fillna(method="ffill").fillna(method="bfill")

# --------------------
# Init Sentiment
# --------------------
def ensure_vader():
    global _vader
    if _vader is None:
        try:
            _vader = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon")
            _vader = SentimentIntensityAnalyzer()
    return _vader

def ensure_finbert():
    global _finbert_model, _finbert_tokenizer, USE_FINBERT
    if not USE_FINBERT:
        return None, None, False
    if _finbert_model is None or _finbert_tokenizer is None:
        try:
            _finbert_tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL_NAME)
            _finbert_model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL_NAME)
            _finbert_model.eval()
        except Exception as e:
            app.logger.warning(f"Falling back to VADER (FinBERT load failed: {e})")
            USE_FINBERT = False
            return None, None, False
    return _finbert_model, _finbert_tokenizer, True

def finbert_score(headlines):
    """
    Returns list of dicts: [{'label': 'positive|neutral|negative', 'scores': {...}}, ...]
    """
    model, tok, ok = ensure_finbert()
    if not ok or len(headlines) == 0:
        # fallback: map VADER compound to 3-way
        vader = ensure_vader()
        out = []
        for h in headlines:
            c = vader.polarity_scores(h or "")["compound"]
            if c > 0.05:
                lbl = "positive"
            elif c < -0.05:
                lbl = "negative"
            else:
                lbl = "neutral"
            out.append({"label": lbl, "scores": {"positive": max(c,0), "negative": max(-c,0), "neutral": 1-abs(c)}})
        return out

    # batch tokenize to be efficient
    with torch.no_grad():
        inputs = tok(headlines, padding=True, truncation=True, return_tensors="pt")
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    # FinBERT labels order: [negative, neutral, positive]
    out = []
    for p in probs:
        out.append({
            "label": ["negative", "neutral", "positive"][int(np.argmax(p))],
            "scores": {"negative": float(p[0]), "neutral": float(p[1]), "positive": float(p[2])}
        })
    return out

# --------------------
# Data: Prices (Multi-provider)
# --------------------
def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    df = df.rename(columns=str.lower)
    idx = pd.to_datetime(df.index, utc=True, errors="coerce")
    df.index = idx
    if "adj close" in df.columns and "close" not in df.columns:
        df["close"] = df["adj close"]
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    if not keep:
        return None
    return df[keep].dropna(how="any")

def _fetch_yahoo(ticker: str, interval: str, lookback_days: int) -> pd.DataFrame | None:
    period = f"{lookback_days}d"
    try:
        df = yf.Ticker(ticker).history(
            period=period, interval=interval, auto_adjust=True, prepost=True, actions=False
        )
        out = _clean_ohlcv(df)
        if out is not None and not out.empty:
            return out
    except Exception:
        pass
    try:
        df2 = yf.download(
            tickers=ticker, period=period, interval=interval,
            auto_adjust=True, prepost=True, progress=False
        )
        return _clean_ohlcv(df2)
    except Exception:
        return None

def _fetch_stooq_daily(ticker: str) -> pd.DataFrame | None:
    if not _HAS_PDR:
        return None
    try:
        df = pdr.DataReader(ticker, "stooq")  # newest -> oldest
        df = df.sort_index()
        return _clean_ohlcv(df)
    except Exception:
        return None

def _fetch_alpha_vantage_daily(ticker: str) -> pd.DataFrame | None:
    if not ALPHAVANTAGE_KEY:
        return None
    try:
        url = ("https://www.alphavantage.co/query?function=TIME_SERIES_DAILY_ADJUSTED"
               f"&symbol={ticker}&outputsize=full&apikey={ALPHAVANTAGE_KEY}")
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        js = r.json()
        ts = js.get("Time Series (Daily)") or {}
        if not ts:
            return None
        df = pd.DataFrame.from_dict(ts, orient="index")
        df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
        df = df.rename(columns={
            "1. open": "open",
            "2. high": "high",
            "3. low": "low",
            "4. close": "close",
            "5. adjusted close": "adj close",
            "6. volume": "volume"
        })
        # cast numerics
        for c in ["open", "high", "low", "close", "volume"] in [["open","high","low","close","volume"]]:
            for col in c:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[["open", "high", "low", "close", "volume"]].sort_index()
        return _clean_ohlcv(df)
    except Exception:
        return None

def _fetch_binance_crypto(symbol_ccy: str, interval: str, lookback_days: int) -> pd.DataFrame | None:
    # symbol_ccy like 'BTC-USD' -> Binance 'BTCUSDT'
    try:
        base = symbol_ccy.split("-")[0]
        sym = base.upper() + "USDT"
        iv = "1h" if interval == "1h" else "1d"
        limit = min(1500 if iv == "1h" else 1000, lookback_days * (24 if iv == "1h" else 1))
        if limit <= 0:
            limit = 200
        url = f"https://api.binance.com/api/v3/klines?symbol={sym}&interval={iv}&limit={limit}"
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return None
        arr = r.json()
        if not arr:
            return None
        rows = []
        for k in arr:
            rows.append({
                "ts": pd.to_datetime(k[0], unit="ms", utc=True),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            })
        df = pd.DataFrame(rows).set_index("ts").sort_index()
        return _clean_ohlcv(df)
    except Exception:
        return None

def fetch_prices_yf(ticker: str, interval: str = "1h", lookback_days: int = 60) -> pd.DataFrame:
    """
    Multi-provider fetch:
      - Yahoo (intraday/daily)
      - Stooq daily fallback (no key)
      - Alpha Vantage daily fallback (free key)
      - Binance for crypto (BTC-USD/ETH-USD etc.)
    Returns cleaned OHLCV with UTC index.
    """
    cache_key = (ticker, interval, lookback_days)
    if cache_key in _price_cache and (now_utc() - _price_cache[cache_key]["ts"]).seconds < 180:
        return _price_cache[cache_key]["df"].copy()

    attempts = []

    # Crypto path if looks like crypto (e.g., BTC-USD)
    if "-USD" in ticker.upper():
        dfc = _fetch_yahoo(ticker, interval, lookback_days)
        if dfc is None:
            attempts.append("yahoo-empty")
            dfc = _fetch_binance_crypto(ticker, interval, lookback_days)
        if dfc is not None:
            _price_cache[cache_key] = {"df": dfc.copy(), "ts": now_utc()}
            return dfc
        attempts.append("binance-empty")
        raise ValueError(f"No price data for {ticker} with interval={interval}. Attempts={attempts}.")

    # Stocks: Yahoo first
    df = _fetch_yahoo(ticker, interval, lookback_days)
    if df is None:
        attempts.append("yahoo-empty")

    # If intraday requested OR Yahoo failed, try daily fallbacks
    if (df is None) or (interval != "1d"):
        dfd = _fetch_stooq_daily(ticker)
        if dfd is not None:
            df = dfd
        else:
            attempts.append("stooq-empty" if _HAS_PDR else "stooq-unavailable")

        if df is None:
            dfa = _fetch_alpha_vantage_daily(ticker)
            if dfa is not None:
                df = dfa
            else:
                attempts.append("alphavantage-empty-or-key-missing")

    if df is not None and not df.empty:
        _price_cache[cache_key] = {"df": df.copy(), "ts": now_utc()}
        return df

    hint = ""
    if "." not in ticker and "-" not in ticker:
        hint = " Tip: NSE needs .NS (e.g., RELIANCE.NS); crypto needs -USD (e.g., BTC-USD)."
    raise ValueError(f"No price data for {ticker} with interval={interval}. Attempts={attempts}.{hint}")

# --------------------
# Zerodha helpers (NEW)
# --------------------
def _kite_client():
    """
    Return a ready KiteConnect client using official OAuth access token.
    NOTE: Your installed kiteconnect does NOT accept 'enctoken' in the constructor.
    If you only have ZERODHA_ENCTOKEN and no ZERODHA_ACCESS_TOKEN,
    this function will raise a clear error.
    """
    global _kite, ZERODHA_API_KEY, ZERODHA_ACCESS_TOKEN, ZERODHA_ENCTOKEN
    if _kite is not None:
        return _kite

    if not ZERODHA_API_KEY:
        raise RuntimeError("ZERODHA_API_KEY not set")

    # Build client
    kc = KiteConnect(api_key=ZERODHA_API_KEY)

    # If user tried to rely on ENCTOKEN only (common), explain requirement.
    if ZERODHA_ENCTOKEN and not ZERODHA_ACCESS_TOKEN:
        raise RuntimeError(
            "ZERODHA_ENCTOKEN provided but your 'kiteconnect' package doesn't support passing enctoken "
            "to KiteConnect. Use official OAuth to obtain ZERODHA_ACCESS_TOKEN (preferred), "
            "or switch to an unofficial client (e.g., 'kite_trade') for enctoken-only flows."
        )

    if not ZERODHA_ACCESS_TOKEN:
        raise RuntimeError("ZERODHA_ACCESS_TOKEN not set (complete OAuth exchange or set it in .env)")

    kc.set_access_token(ZERODHA_ACCESS_TOKEN)
    _kite = kc
    return kc

def kite_login_url():
    """
    Step 1: use this URL to login and get request_token.
    """
    if not ZERODHA_API_KEY or not ZERODHA_API_SECRET:
        raise RuntimeError("Set ZERODHA_API_KEY and ZERODHA_API_SECRET for access-token flow")
    kc = KiteConnect(api_key=ZERODHA_API_KEY)
    return kc.login_url()

def kite_exchange_request_token(request_token: str) -> str:
    """
    Step 2: exchange request_token -> access_token (print/save it).
    """
    kc = KiteConnect(api_key=ZERODHA_API_KEY)
    data = kc.generate_session(request_token, api_secret=ZERODHA_API_SECRET)
    access_token = data["access_token"]
    return access_token

def _kite_load_instruments(exchanges=("NSE","NFO","BSE")):
    """
    Load instrument dump and index by (exchange, tradingsymbol).
    (Skip 'INDICES' here to avoid S3 AccessDenied XML issues.)
    """
    global _kite_instruments
    if _kite_instruments:
        return
    kc = _kite_client()
    tmp = {}
    for ex in exchanges:
        try:
            rows = kc.instruments(ex)
            for r in rows:
                ts = r.get("tradingsymbol")
                token = r.get("instrument_token")
                if ts and token:
                    tmp[(ex, ts.upper())] = token
        except Exception as e:
            app.logger.warning(f"Failed to load instruments for {ex}: {e}")
    _kite_instruments = tmp

def _kite_token_for_symbol(symbol: str, exchange="NSE"):
    """
    Resolve Zerodha instrument_token from symbol. Tries:
      a) hardcoded INDEX_TOKENS (for indices)
      b) loaded instruments() map (NSE/NFO/BSE)
      c) previously-populated INDICES map, if present
    """
    symu = (symbol or "").upper()

    # a) known indices without hitting instruments("INDICES")
    if symu in INDEX_TOKENS:
        return INDEX_TOKENS[symu]

    # b) regular exchanges
    _kite_load_instruments(("NSE","NFO","BSE"))
    tok = _kite_instruments.get((exchange, symu))
    if tok is None:
        tok = _kite_instruments.get(("NSE", symu))

    # c) last resort: if INDICES ever got loaded earlier, use it
    if tok is None:
        tok = _kite_instruments.get(("INDICES", symu))
    return tok

def _fetch_zerodha_candles(symbol: str, interval: str, lookback_days: int, exchange="NSE",
                           instrument_token: int | None = None) -> pd.DataFrame | None:
    """
    Use Zerodha historical_data.
    interval: map '1d' -> 'day', '1h' -> '60minute'
    NOTE: Zerodha caps historical ranges to ~2000 days per request.
          We chunk into ≤1990-day slices and stitch results.
    If instrument_token is provided, use it directly (useful for indices).
    """
    try:
        kc = _kite_client()
        token = instrument_token or _kite_token_for_symbol(symbol, exchange=exchange)
        if not token:
            return None

        iv = "day" if interval == "1d" else "60minute"
        to_dt = datetime.now(tz=timezone.utc)
        total_days = max(lookback_days, 60)

        MAX_DAYS_PER_CALL = 1990  # safely below Zerodha's 2000-day cap
        start_dt = to_dt - timedelta(days=total_days)

        all_rows = []
        cur_start = start_dt

        while cur_start < to_dt:
            cur_end = min(cur_start + timedelta(days=MAX_DAYS_PER_CALL - 1), to_dt)
            chunk = kc.historical_data(
                instrument_token=token,
                from_date=cur_start,
                to_date=cur_end,
                interval=iv,
                continuous=False,
                oi=False
            )
            if chunk:
                all_rows.extend(chunk)
            # advance to the day after cur_end to avoid overlap
            cur_start = cur_end + timedelta(days=1)

        if not all_rows:
            return None

        df = pd.DataFrame(all_rows)
        if "date" not in df.columns:
            return None

        df["ts"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        df = df.rename(columns=str.lower).set_index("ts")
        keep = [c for c in ["open","high","low","close","volume"] if c in df.columns]
        df = df[keep].dropna(how="any")

        # De-dup & sort in case chunks overlapped on boundaries
        df = df[~df.index.duplicated(keep="last")].sort_index()

        return df if not df.empty else None

    except Exception as e:
        app.logger.warning(f"Zerodha historical fetch failed for {symbol}: {e}")
        return None


def _ensure_ws(symbols: list[str], exchange="NSE", maxlen=300):
    """
    Start or extend a KiteTicker WS subscription for given symbols.
    Stores recent ticks in _live_ticks[tradingsymbol].
    Requires ACCESS_TOKEN (official WS).
    """
    global _ws_thread, _ws_running, _live_ticks

    kc = _kite_client()  # will raise if ACCESS_TOKEN missing
    _kite_load_instruments(("NSE","NFO","BSE"))

    tokens = []
    for s in symbols:
        tkn = _kite_token_for_symbol(s, exchange=exchange)
        if tkn:
            tokens.append(tkn)
            _live_ticks.setdefault(s.upper(), deque(maxlen=maxlen))

    if not tokens:
        raise RuntimeError("No instrument tokens resolved for subscription")

    def run_ws():
        # Only official WS with access_token
        kt = KiteTicker(api_key=ZERODHA_API_KEY, access_token=kc._access_token)

        def on_ticks(ws, ticks):
            now = datetime.now(timezone.utc)
            for t in ticks:
                token = t.get("instrument_token")
                sym = None
                for (ex, ts), tok in _kite_instruments.items():
                    if tok == token:
                        sym = ts
                        break
                if sym:
                    _live_ticks[sym].append({
                        "ts": now.isoformat(),
                        "lp": t.get("last_price"),
                        "vol": t.get("volume_traded"),
                        "oi": t.get("oi"),
                    })

        def on_connect(ws, response):
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_LTP, tokens)  # LTP; use MODE_FULL for full depth

        def on_close(ws, code, reason):
            pass

        kt.on_ticks = on_ticks
        kt.on_connect = on_connect
        kt.on_close = on_close

        try:
            kt.connect(threaded=False, reconnect=True, interval=5, reconnect_tries=50)
        except Exception as e:
            app.logger.warning(f"Kite WS stopped: {e}")

    if not _ws_running:
        _ws_running = True
        _ws_thread = threading.Thread(target=run_ws, daemon=True)
        _ws_thread.start()

# Provider multiplexer (NEW)
def fetch_prices(ticker: str, interval: str, lookback_days: int, provider: str | None = None) -> pd.DataFrame:
    """
    Provider multiplexer:
      - provider == 'zerodha': use Zerodha (expects NSE symbols like 'RELIANCE', 'TCS', 'INFY')
      - else: existing multi-provider (Yahoo/Stooq/Alpha/crypto)
    """
    if provider == "zerodha":
        sym = ticker.replace(".NS", "").upper()
        dfz = _fetch_zerodha_candles(sym, interval, lookback_days, exchange="NSE")
        if dfz is not None and not dfz.empty:
            return dfz
        return fetch_prices_yf(ticker, interval=interval, lookback_days=lookback_days)

    return fetch_prices_yf(ticker, interval=interval, lookback_days=lookback_days)

# --------------------
# Data: News (RSS-only)
# --------------------
def _parse_rss_items(xml_text: str):
    """
    Parse standard RSS (and most Atom-as-RSS) into a list of dicts:
    {title, url, publishedAt}. Robust to namespaces.
    """
    items = []
    try:
        root = ET.fromstring(xml_text or "")
    except Exception:
        return items

    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "dc": "http://purl.org/dc/elements/1.1/",
        "content": "http://purl.org/rss/1.0/modules/content/",
        "media": "http://search.yahoo.com/mrss/"
    }

    candidates = root.findall(".//item")
    if not candidates:
        candidates = root.findall(".//atom:entry", ns)

    for el in candidates:
        title = None
        link = None
        pub = None

        t = el.findtext("title") or el.findtext("atom:title", namespaces=ns) or ""
        title = unescape(t).strip()

        l = el.findtext("link")
        if not l:
            link_el = el.find("atom:link", ns)
            if link_el is not None:
                l = link_el.attrib.get("href")
        link = (l or "").strip()

        pub_raw = (
            el.findtext("pubDate") or
            el.findtext("atom:published", namespaces=ns) or
            el.findtext("atom:updated", namespaces=ns) or
            el.findtext("dc:date", namespaces=ns)
        )
        dt = None
        if pub_raw:
            try:
                dt = parsedate_to_datetime(pub_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
            except Exception:
                dt = None

        items.append({
            "title": title,
            "url": link or None,
            "publishedAt": dt.isoformat() if dt else None
        })
    return items

def _google_news_rss_search(q: str, limit: int = 60):
    try:
        url = (
            "https://news.google.com/rss/search?"
            f"q={requests.utils.quote(q)}&hl=en-US&gl=US&ceid=US:en"
        )
        r = requests.get(url, timeout=12)
        if r.status_code != 200:
            return []
        items = _parse_rss_items(r.text)
        return items[:limit]
    except Exception:
        return []

def _bing_news_rss_search(q: str, limit: int = 60):
    try:
        url = f"https://www.bing.com/news/search?q={requests.utils.quote(q)}&format=rss"
        r = requests.get(url, timeout=12)
        if r.status_code != 200:
            return []
        items = _parse_rss_items(r.text)
        return items[:limit]
    except Exception:
        return []

def fetch_news(ticker: str, limit=30, cache_ttl_sec=300, prefer_rss=False):
    """
    RSS-only aggregator (Google News + Bing News).
    We ignore NewsAPI entirely now. 'prefer_rss' kept for signature compatibility.
    """
    key = ("rss-only", ticker, int(limit))
    now_s = int(time.time())

    # Cache
    if key in _news_cache:
        if (now_s - _news_cache[key]["ts"]) < cache_ttl_sec:
            return _news_cache[key]["items"]

    g_items = _google_news_rss_search(ticker, limit=limit)
    b_items = _bing_news_rss_search(ticker, limit=limit)

    # De-duplicate by (title, publishedAt)
    seen = set()
    merged = []
    for src_items in (g_items, b_items):
        for it in src_items:
            t = (it.get("title") or "").strip().lower()
            p = (it.get("publishedAt") or "").strip()
            k = (t, p)
            if k in seen:
                continue
            seen.add(k)
            merged.append(it)

    items = merged[:limit]

    # Sentiment
    headlines = [it.get("title") or "" for it in items]
    sent = finbert_score(headlines)
    out = []
    for it, s in zip(items, sent):
        out.append({
            "title": it.get("title"),
            "source": None,
            "url": it.get("url"),
            "publishedAt": it.get("publishedAt"),
            "sentiment": s
        })

    _news_cache[key] = {"ts": now_s, "items": out}
    return out

# --------------------
# Feature Builder
# --------------------
def build_features(df_prices: pd.DataFrame, horizon: str = "1d") -> pd.DataFrame:
    """
    Return a feature DF indexed by timestamp with columns:
    ['ret_1', 'ret_4', 'rsi14', 'zret20', 'vol20', 'ema10', ...]
    """
    df = df_prices.copy()
    df["ret_1"] = log_return(df["close"], 1)
    df["ret_4"] = log_return(df["close"], 4 if df.index.freq and df.index.freq.delta else 4)
    df["rsi14"] = rsi(df["close"], 14)
    df["zret20"] = zscore(df["ret_1"], 20)
    df["vol20"] = df["ret_1"].rolling(20).std()
    df["ema10"] = ema(df["close"], 10)
    df["ema20"] = ema(df["close"], 20)
    df["ema_ratio"] = df["ema10"] / (df["ema20"] + 1e-12) - 1.0

    # --- Added high-value features ---
    df["ret_2"] = log_return(df["close"], 2)
    df["ret_5"] = log_return(df["close"], 5)
    df["ret_10"] = log_return(df["close"], 10)
    df["atr"] = (df["high"] - df["low"]).rolling(14).mean()
    df["vol_chg"] = df["volume"].pct_change().fillna(0).clip(-5, 5)
    # ----------------------------------

    # Simplify: target as next-step (same interval) up/down
    df["target_up"] = (df["close"].shift(-1) > df["close"]).astype(int)
    df = df.dropna()
    return df

def aggregate_news_to_buckets(news_items, freq="1h"):
    if not news_items:
        return pd.DataFrame(columns=["ts", "n", "bull", "bear", "neut", "bull_mean", "bear_mean"]).set_index("ts")

    rows = []
    for it in news_items:
        ts = to_utc(it.get("publishedAt")) or now_utc()
        s = it.get("sentiment", {}).get("scores", {})
        rows.append({
            "ts": ts,
            "bull": float(s.get("positive", 0.0)),
            "bear": float(s.get("negative", 0.0)),
            "neut": float(s.get("neutral", 0.0)),
            "title": it.get("title", "")
        })
    df = pd.DataFrame(rows)
    df["bucket"] = df["ts"].dt.floor(freq)
    agg = df.groupby("bucket").agg(
        n=("ts", "count"),
        bull=("bull", "mean"),
        bear=("bear", "mean"),
        neut=("neut", "mean")
    ).reset_index().rename(columns={"bucket": "ts"}).set_index("ts")
    agg["bull_mean"] = agg["bull"]
    agg["bear_mean"] = agg["bear"]
    return agg

def join_price_news_features(feat_df: pd.DataFrame, news_agg: pd.DataFrame) -> pd.DataFrame:
    if news_agg is None or news_agg.empty:
        feat_df["news_bull"] = 0.5
        feat_df["news_bear"] = 0.5
        feat_df["news_n"] = 0
        return feat_df
    out = feat_df.copy()
    news = news_agg.reindex(out.index, method="ffill").fillna(0)
    out["news_bull"] = news["bull_mean"]
    out["news_bear"] = news["bear_mean"]
    out["news_n"] = news["n"].fillna(0)
    return out

# --------------------
# Narrative Explanation (with cleaned titles)
# --------------------
import re as _re
SITE_NOISE = _re.compile(
    r"(\s*[-|–|—]\s*.*$)|(\s*\(.*\)\s*$)|(\s*\[.*\]\s*$)|(\s*\|\s*.*$)",
    flags=_re.IGNORECASE,
)

def _clean_title(t: str) -> str:
    if not t:
        return ""
    t = _re.sub(r"https?://\S+|www\.\S+", "", t)        # remove URLs
    t = _re.sub(r"\b(com|ca|uk|us|news|guide)\b", "", t, flags=_re.IGNORECASE)
    t = SITE_NOISE.sub("", t).strip(" -–—|")
    t = _re.sub(r"\s+", " ", t)
    return t

def narrative_from_news(news_items, window_hours=6):
    """
    Build a short, human-readable summary from recent headlines.
    Returns a string, even if there are no/neutral headlines.
    """
    if not news_items:
        return "No fresh news; decision relies mainly on price/momentum features."

    cutoff = now_utc() - timedelta(hours=window_hours)
    recent = []
    for it in news_items:
        ts = to_utc(it.get("publishedAt"))
        if ts is None:
            continue
        if ts >= cutoff:
            recent.append(it)
    if not recent:
        recent = news_items[-10:]  # fallback: last few items

    titles = [_clean_title(it.get("title", "")) for it in recent]
    # Gather labels robustly from our stored structure
    labels = []
    for it in recent:
        s = it.get("sentiment", {})
        if isinstance(s, dict) and "label" in s:
            labels.append(s["label"])
        elif isinstance(s, dict) and "scores" in s:
            sc = s["scores"] or {}
            labels.append(max(sc, key=sc.get) if sc else "neutral")
        else:
            labels.append("neutral")

    def top_keywords(texts, k=5):
        if not texts:
            return []
        vec = TfidfVectorizer(stop_words="english", max_features=2000, ngram_range=(1,2))
        X = vec.fit_transform(texts)
        scores = np.asarray(X.sum(axis=0)).ravel()
        idx = np.argsort(-scores)[:k]
        feats = np.array(vec.get_feature_names_out())[idx]
        return [t for t in feats if len(t) >= 3]

    pos_titles = [t for t, l in zip(titles, labels) if l == "positive"]
    neg_titles = [t for t, l in zip(titles, labels) if l == "negative"]

    pos_kw = top_keywords(pos_titles, 5)
    neg_kw = top_keywords(neg_titles, 5)

    pos_n = len(pos_titles)
    neg_n = len(neg_titles)

    parts = []
    if pos_n > 0:
        parts.append(f"bullish mentions ~{pos_n} (e.g., {', '.join(pos_kw)})")
    if neg_n > 0:
        parts.append(f"bearish mentions ~{neg_n} (e.g., {', '.join(neg_kw)})")

    if not parts:
        return "News flow is mixed/neutral; price technicals weigh more in this call."
    return "News summary: " + " | ".join(parts)

# --------------------
# Modeling (RF + calibrated probs + threshold search)
# --------------------
def train_and_predict(feats: pd.DataFrame):
    cols = [
        "ret_1", "ret_2", "ret_4", "ret_5", "ret_10",
        "rsi14", "zret20", "vol20", "ema_ratio", "atr", "vol_chg",
        "news_bull", "news_bear", "news_n"
    ]
    data = feats.dropna().copy()
    data = data[cols + ["target_up"]].dropna()
    if len(data) < 120:
        raise ValueError("Not enough data to train")

    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(train[cols])
    ytr = train["target_up"].values
    Xte = scaler.transform(test[cols])
    yte = test["target_up"].values

    # Lighter model in FAST_MODE
    n_estimators = 150 if FAST_MODE else 300
    max_depth = 5 if FAST_MODE else 6
    calib_method = "sigmoid" if FAST_MODE else "isotonic"
    calib_cv = 2 if FAST_MODE else 3

    base = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced"
    )
    clf = CalibratedClassifierCV(base, method=calib_method, cv=calib_cv)
    clf.fit(Xtr, ytr)

    proba = clf.predict_proba(Xte)[:, 1]
    acc = accuracy_score(yte, (proba > 0.5).astype(int))
    _ = roc_auc_score(yte, proba) if len(np.unique(yte)) > 1 else float("nan")

    thresholds = np.linspace(0.4, 0.6, 11) if FAST_MODE else np.linspace(0.35, 0.65, 31)
    best_t = 0.5
    best_acc = acc
    for t in thresholds:
        a = accuracy_score(yte, (proba > t).astype(int))
        if a > best_acc:
            best_acc, best_t = a, t

    Xlast = scaler.transform(data[cols].iloc[[-1]])
    plast = float(clf.predict_proba(Xlast)[:, 1][0])
    pred = "UP" if plast >= best_t else "DOWN"

    return {
        "model": clf,
        "scaler": scaler,
        "columns": cols,
        "backtest_acc": float(best_acc),
        "latest_pred": pred,
        "latest_proba_up": plast
    }

# --------------------
# Divergence Radar
# --------------------
def compute_divergence(df_prices: pd.DataFrame, news_agg: pd.DataFrame, freq="1h"):
    df = df_prices.copy()
    df["ret_1"] = log_return(df["close"], 1)
    df["mom"] = zscore(df["ret_1"], 20)

    if news_agg is None or news_agg.empty:
        senti = pd.Series(0.0, index=df.index)
    else:
        ng = news_agg.reindex(df.index, method="ffill").fillna(0)
        senti = (ng["bull_mean"] - ng["bear_mean"]).clip(-1, 1)

    roll_n = 4 if FAST_MODE else 6
    sm_senti = senti.rolling(roll_n, min_periods=1).mean()
    sm_mom = df["mom"].rolling(roll_n, min_periods=1).mean()

    div = - sm_senti * sm_mom  # positive when opposite signs with magnitude
    thresh = np.nanpercentile(div.dropna(), 80) if div.notna().sum() > 10 else 0.5
    flags = (div > thresh).astype(int)

    out = pd.DataFrame({
        "sentiment_index": sm_senti,
        "price_momentum": sm_mom,
        "divergence_score": div,
        "divergence_flag": flags
    }, index=df.index)
    return out

# --------------------
# Scenario/Event-Study (NEW ADDITIONS)
# --------------------
# --- Scenario parsing / mapping ---
SCENARIO_KEYWORDS = {
    "earthquake": ["earthquake", "seismic", "temblor", "quake"],
    "flood": ["flood", "inundation", "deluge"],
    "strike": [
        "strike", "walkout", "industrial action",
        "stir", "protest", "agitation", "tool-down", "tool down",
        "work stoppage", "shutdown", "shut down", "dharnas"
    ],
    "fire": ["fire", "blaze", "explosion"],
    "regulatory": ["regulator", "regulation", "fine", "penalty", "ban", "compliance", "antitrust"],
    "merger": ["merger", "acquisition", "buyout", "takeover", "acquire", "stake", "deal", "amalgamation", "scheme of arrangement", "demerger", "de-merger", "consolidation"],
}

NAME_TO_TICKER = {
    "coal india": "COALINDIA.NS",
    "reliance": "RELIANCE.NS",
    "tcs": "TCS.NS",
    "infosys": "INFY.NS",
    "hdfc bank": "HDFCBANK.NS",
    # extend as needed
}

# New: common aliases to widen news search coverage
COMPANY_ALIASES = {
    "RELIANCE.NS": ["Reliance", "Reliance Industries", "RIL", "Jio", "Reliance Retail"],
    "TCS.NS": ["TCS", "Tata Consultancy Services"],
    "INFY.NS": ["Infosys", "INFY"],
    "HDFCBANK.NS": ["HDFC Bank", "HDFC"],
    "COALINDIA.NS": ["Coal India", "CIL"],
}

def normalize_ticker_from_text(txt: str, fallback=None):
    t = (txt or "").lower()
    for name, tick in NAME_TO_TICKER.items():
        if name in t:
            return tick
    return fallback

def parse_scenario_prompt(prompt: str):
    """Very simple heuristic parser. Return (ticker_like, scenario_key, raw_lower)."""
    p = (prompt or "").lower()
    # crude ticker/company extraction (works for NSE-style 'COALINDIA' or 'COALINDIA.NS')
    import re as _re2
    m = _re2.search(r"\b([A-Z]{2,10}(?:\.NS)?)\b", prompt or "")
    ticker_like = m.group(1) if m else None

    scenario_key = None
    for k, kws in SCENARIO_KEYWORDS.items():
        if any(w in p for w in kws):
            scenario_key = k
            break
    return ticker_like, scenario_key, p

def _benchmark_for(ticker: str, provider: str | None = None):
    if provider == "zerodha":
        return "NIFTY 50"  # Zerodha indices
    return "^NSEI"  # Yahoo fallback

def _daily_close(df: pd.DataFrame):
    # Ensure daily frequency; if intraday is fetched, resample to 1d last-close
    if df is None or df.empty:
        return df
    if df.index.inferred_type not in ("datetime64", "datetime64tz"):
        return df
    if len(df.index) >= 2 and (df.index[1] - df.index[0]).total_seconds() < 3600*10:
        df = df.resample("1D").last()
    return df.dropna()

# ------------------------------
# NEW: Gemini helpers & date pick
# ------------------------------
def _aliases_for_ticker(ticker: str) -> list[str]:
    t = (ticker or "").upper().strip()
    return COMPANY_ALIASES.get(t, [])

def _scenario_keywords_for(key: str) -> list[str]:
    if not key:
        return []
    key = key.strip().lower()
    kws = SCENARIO_KEYWORDS.get(key, [])
    base = [key] if key not in kws else []
    seen = set()
    out = []
    for w in base + list(kws):
        w = (w or "").strip().lower()
        if w and w not in seen:
            seen.add(w)
            out.append(w)
    return out

def _gemini_prompt_for_dates(ticker: str, scenario_key: str, company_hint: str, lookback_days: int, max_events: int) -> str:
    aliases = _aliases_for_ticker(ticker)
    alias_str = ", ".join(sorted(set([company_hint] + aliases))) if company_hint else ", ".join(aliases)
    kw = _scenario_keywords_for(scenario_key)
    kw_str = ", ".join(kw) if kw else scenario_key
    today = now_utc().date().isoformat()
    return (
        "You are a market research assistant. Your task is ONLY to list historical calendar dates "
        f"(YYYY-MM-DD) on which **{company_hint or ticker}** (aliases: {alias_str}) had news related to this scenario: "
        f"'{scenario_key}' (keywords: {kw_str}).\n\n"
        f"Look back approximately the last {lookback_days} days up to {today}. "
        f"Return **STRICT JSON** with this shape:\n"
        "{\n"
        '  "dates": ["YYYY-MM-DD", "..."]\n'
        "}\n\n"
        f"Rules:\n"
        f"- Maximum {max_events} dates.\n"
        f"- Return only actual dates; do not fabricate.\n"
        f"- Do not include any text outside the JSON.\n"
        f"- Prefer trading days if possible; otherwise give the calendar date of the news.\n"
    )

def _extract_json_object(text: str) -> dict | None:
    if not text:
        return None
    # strip code fences if present
    t = text.strip()
    if t.startswith("```"):
        # find first '{' to last '}' within fences
        s = t.find("{")
        e = t.rfind("}")
        if s != -1 and e != -1 and e > s:
            t = t[s:e+1]
    # try direct JSON
    try:
        js = json.loads(t)
        if isinstance(js, dict):
            return js
    except Exception:
        pass
    # try to locate a JSON object substring
    s = text.find("{")
    e = text.rfind("}")
    if s != -1 and e != -1 and e > s:
        try:
            js = json.loads(text[s:e+1])
            if isinstance(js, dict):
                return js
        except Exception:
            return None
    return None

def _call_gemini_for_dates(prompt_text: str) -> list[datetime]:
    """
    Calls Gemini 1.5 Flash via REST. Expects strict JSON with {"dates":[...]}
    Returns list of UTC datetimes (midnight) derived from YYYY-MM-DD strings.
    """
    if not GOOGLE_API_KEY:
        return []

    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GOOGLE_API_KEY}"
        payload = {
            "contents": [{
                "role": "user",
                "parts": [{"text": prompt_text}]
            }]
        }
        r = requests.post(url, json=payload, timeout=30)
        if r.status_code != 200:
            app.logger.warning(f"Gemini call failed status={r.status_code}: {r.text[:200]}")
            return []
        js = r.json()
        # Extract the first text response
        txt = ""
        try:
            candidates = js.get("candidates") or []
            if candidates:
                parts = (candidates[0].get("content", {}) or {}).get("parts") or []
                if parts and "text" in parts[0]:
                    txt = parts[0]["text"]
        except Exception:
            txt = ""

        obj = _extract_json_object(txt)
        if not obj or "dates" not in obj or not isinstance(obj["dates"], list):
            app.logger.warning(f"Gemini returned non-parseable JSON: {txt[:200]}")
            return []

        out = []
        for d in obj["dates"]:
            try:
                dt = pd.to_datetime(str(d)).date()
                out.append(datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc))
            except Exception:
                continue
        # dedupe/sort
        uniq = sorted(set(out))
        return uniq
    except Exception as e:
        app.logger.warning(f"Gemini exception: {e}")
        return []

def find_analog_event_dates(ticker: str, company_hint: str, scenario_key: str, limit_days=3650, max_events=20):
    if not scenario_key:
        return []

    # -------------------
    # 1) Try Gemini first
    # -------------------
    gemini_prompt = None
    gemini_dates = []
    if GOOGLE_API_KEY:
        try:
            gemini_prompt = _gemini_prompt_for_dates(
                ticker=ticker,
                scenario_key=scenario_key,
                company_hint=company_hint or ticker,
                lookback_days=limit_days,
                max_events=max_events
            )
            gemini_dates = _call_gemini_for_dates(gemini_prompt)
        except Exception as e:
            app.logger.warning(f"Gemini path failed: {e}")
            gemini_dates = []

    if gemini_dates:
        # Clip to lookback window
        cutoff = now_utc() - timedelta(days=limit_days)
        dates = [d for d in gemini_dates if d >= cutoff]
        return sorted(dates)

    # -------------------
    # 2) Fallback: RSS path
    # -------------------
    # Build alias list
    tkr_up = (ticker or "").upper()
    base_hint = (company_hint or "").strip() or ticker
    aliases = COMPANY_ALIASES.get(tkr_up, [])
    if base_hint and base_hint not in aliases:
        aliases = [base_hint] + aliases
    if not aliases:
        aliases = [tkr_up or ""]

    # Scenario keywords
    kws = [k.strip().lower() for k in SCENARIO_KEYWORDS.get(scenario_key, []) if k.strip()]
    if not kws:
        return []

    # Primary path: alias × keyword query strings (RSS-only)
    queries = []
    for alias in aliases:
        a = alias.strip()
        if not a:
            continue
        for kw in kws:
            queries.append(f"\"{a}\" \"{kw}\"")
            queries.append(f"{a} {kw}")

    seen_q = set()
    queries = [q for q in queries if not (q in seen_q or seen_q.add(q))]

    all_items = []
    hard_cap = 800
    per_query_limit = 120  # small & fast

    for q in queries:
        try:
            items_g = _google_news_rss_search(q, limit=per_query_limit)
            items_b = _bing_news_rss_search(q, limit=per_query_limit)
            # merge + dedupe
            seen = set()
            merged = []
            for src in (items_g, items_b):
                for it in src:
                    t = (it.get("title") or "").strip().lower()
                    p = (it.get("publishedAt") or "").strip()
                    k = (t, p)
                    if k in seen:
                        continue
                    seen.add(k)
                    merged.append(it)
            if merged:
                all_items.extend(merged)
        except Exception:
            pass
        if len(all_items) > hard_cap:
            break

    dates = []
    seen_dates = set()
    cutoff = now_utc() - timedelta(days=limit_days)

    for it in all_items:
        ts = to_utc(it.get("publishedAt"))
        if ts and ts >= cutoff:
            d = ts.date()
            if d not in seen_dates:
                seen_dates.add(d)
                dates.append(datetime(d.year, d.month, d.day, tzinfo=timezone.utc))
                if len(seen_dates) >= max_events:
                    break

    # Fallback: ticker + each alias feed, keyword-match titles only
    if not dates:
        try:
            fallback_limit = 40 if os.getenv("FAST_MODE", "1") == "1" else 120
            comp_items = []
            try:
                comp_items.extend(fetch_news(ticker, limit=fallback_limit, prefer_rss=True) or [])
            except Exception:
                pass
            for alias in aliases:
                try:
                    comp_items.extend(fetch_news(alias, limit=fallback_limit, prefer_rss=True) or [])
                except Exception:
                    pass
        except Exception:
            comp_items = []

        kw_set = set(kws)
        for it in comp_items:
            title = (it.get("title") or "").lower()
            if not title:
                continue
            if any(kw in title for kw in kw_set):
                ts = to_utc(it.get("publishedAt"))
                if ts and ts >= cutoff:
                    d = ts.date()
                    if d not in seen_dates:
                        seen_dates.add(d)
                        dates.append(datetime(d.year, d.month, d.day, tzinfo=timezone.utc))
                        if len(seen_dates) >= max_events:
                            break

    dates.sort()
    return dates

def event_study_car(ticker: str, event_dates: list[datetime], window=(-5, 10), provider: str | None = None):
    """
    For each event date D:
      (A) Compute CAR over [t0..t1] trading days relative to benchmark (original behavior).
      (B) NEW: Feed Gemini-provided dates to Zerodha prices, train the ML model on pre-event history,
              and output a per-event prediction + an overall ML trend.

    Returns {
      "events": [...],                     # original CAR events
      "summary": {...},                    # original CAR summary
      "per_event_ml": [...],               # NEW per-event ML predictions
      "ml_trend_summary": {...}            # NEW aggregate ML trend
    }
    """
    # ---------- guard ----------
    if not event_dates:
        return {
            "events": [],
            "summary": {"n": 0, "car_mean": 0.0, "car_median": 0.0, "car_pos_frac": 0.0, "car_p5": 0.0, "car_p95": 0.0},
            "per_event_ml": [],
            "ml_trend_summary": {"n": 0, "up": 0, "down": 0, "neutral": 0, "up_frac": 0.0, "final_trend": "NEUTRAL"}
        }

    # ---------- prices lookback ----------
    base_days = (365 * 5) if FAST_MODE else (365 * 12)
    lookback_days = min(1990, base_days) if provider == "zerodha" else base_days

    # ---------- Fetch asset (prefer Zerodha if requested) ----------
    px = fetch_prices(ticker, interval="1d", lookback_days=lookback_days, provider=provider)

    # ---------- Fetch benchmark (for CAR) ----------
    bm = None
    if provider == "zerodha":
        bm_token = INDEX_TOKENS.get("NIFTY 50")
        bm = _fetch_zerodha_candles("NIFTY 50", "1d", lookback_days, exchange="INDICES", instrument_token=bm_token)
        if (bm is None) or bm.empty:
            try:
                bm = fetch_prices("^NSEI", interval="1d", lookback_days=lookback_days, provider=None)
            except Exception:
                bm = None
    else:
        bm = fetch_prices("^NSEI", interval="1d", lookback_days=lookback_days, provider=None)

    px = _daily_close(px)
    bm = _daily_close(bm) if bm is not None else None

    # ---------- Early exit if no asset prices ----------
    if px is None or px.empty:
        return {
            "events": [],
            "summary": {"n": 0, "car_mean": 0.0, "car_median": 0.0, "car_pos_frac": 0.0, "car_p5": 0.0, "car_p95": 0.0},
            "per_event_ml": [],
            "ml_trend_summary": {"n": 0, "up": 0, "down": 0, "neutral": 0, "up_frac": 0.0, "final_trend": "NEUTRAL"}
        }

    # ---------- Excess return series for CAR ----------
    rp = log_return(px["close"], 1).dropna()

    if bm is None or bm.empty:
        rb = pd.Series(0.0, index=rp.index)
    else:
        rb = log_return(bm["close"], 1).dropna()
        idx = rp.index.intersection(rb.index)
        rp = rp.reindex(idx)
        rb = rb.reindex(idx)

    ar = (rp - rb).dropna()

    def nearest_pos(ts_dt):
        try:
            ts = pd.Timestamp(ts_dt)
            ts = ts.tz_convert("UTC") if ts.tz is not None else ts.tz_localize("UTC")
            i = ar.index.get_indexer([ts], method="nearest")[0]

            return i
        except Exception:
            return None

    # ---------- (A) Original CAR computation ----------
    t0, t1 = window
    car_events = []
    for d in event_dates:
        i = nearest_pos(d)
        if i is None:
            continue
        start = max(0, i + t0)
        end = min(len(ar) - 1, i + t1)
        if end <= start:
            continue
        slice_ar = ar.iloc[start:end+1]
        car_val = float(slice_ar.sum())
        car_events.append({
            "event_date": d.date().isoformat(),
            "window": list(window),
            "car": car_val,
            "n_days": int(len(slice_ar)),
            "car_series": [{"ts": str(t.to_pydatetime()), "ar": float(v)} for t, v in slice_ar.items()]
        })

    cars = np.array([e["car"] for e in car_events]) if car_events else np.array([])
    car_summary = {
        "n": int(len(car_events)),
        "car_mean": float(cars.mean()) if len(cars) else 0.0,
        "car_median": float(np.median(cars)) if len(cars) else 0.0,
        "car_pos_frac": float((cars > 0).mean()) if len(cars) else 0.0,
        "car_p5": float(np.percentile(cars, 5)) if len(cars) else 0.0,
        "car_p95": float(np.percentile(cars, 95)) if len(cars) else 0.0,
    }

    # ---------- (B) NEW: ML predictions tied to Gemini (Zerodha) dates ----------
    # Strategy:
    #   • For each event date D, cut px up to the last trading day <= D
    #   • Need at least 120 rows to train the model (consistent with train_and_predict)
    #   • Train on pre-event slice; model's "latest" prediction is for the next day after the last row (i.e., D+1 trading day)
    #   • Save per-event proba/pred and then aggregate across all events.

    per_event_ml = []
    up_ct = down_ct = neut_ct = 0

    # Helper: map event date to index in px (<= event calendar date)
    def index_at_or_before(px_index, dt_any):
        ts = pd.Timestamp(dt_any)
        ts = ts.tz_convert("UTC") if ts.tz is not None else ts.tz_localize("UTC")
        arr = px_index.get_indexer([ts], method="nearest")
        pos = arr[0] if len(arr) else None
        if pos is None:
            return None
        if px_index[pos] > ts and pos > 0:
            pos -= 1
        return pos if 0 <= pos < len(px_index) else None

    for d in sorted(set(event_dates)):
        # resolve index up to/before D
        i_px = index_at_or_before(px.index, d)
        if i_px is None or i_px < 130:
            # not enough history to train or no trading day found
            per_event_ml.append({
                "event_date": d.date().isoformat(),
                "status": "skipped_insufficient_history"
            })
            neut_ct += 1
            continue

        # slice up to i_px (inclusive) so the latest bar is <= D
        hist_px = px.iloc[:i_px+1].copy()

        # build features on this history
        feats = build_features(hist_px, horizon="1d")
        # no news here → join fills with neutral 0.5 scores
        feats = join_price_news_features(feats, news_agg=None)

        # need >=120 rows after feature building
        if len(feats) < 120:
            per_event_ml.append({
                "event_date": d.date().isoformat(),
                "status": "skipped_insufficient_features"
            })
            neut_ct += 1
            continue

        try:
            res = train_and_predict(feats)
            proba_up = float(res["latest_proba_up"])
            pred = "UP" if proba_up >= 0.5 else "DOWN"

            # majority bucket tallies
            if proba_up > 0.53:
                up_ct += 1
            elif proba_up < 0.47:
                down_ct += 1
            else:
                neut_ct += 1

            # which trading day the prediction applies to (next bar after the last feature row)
            last_bar_ts = feats.index[-1]
            next_idx = feats.index.get_indexer([last_bar_ts])[0] + 1
            pred_for_ts = str(px.index[min(len(px.index)-1, next_idx)].to_pydatetime()) if next_idx < len(px.index) else None

            per_event_ml.append({
                "event_date": d.date().isoformat(),
                "pred_for_trading_day": pred_for_ts,
                "proba_up": round(proba_up, 3),
                "prediction": pred,
                "backtest_acc_on_slice": round(float(res["backtest_acc"]), 3)
            })
        except Exception as e:
            per_event_ml.append({
                "event_date": d.date().isoformat(),
                "status": f"train_fail: {e}"
            })
            neut_ct += 1

    n_ev = len(per_event_ml)
    up_frac = (up_ct / n_ev) if n_ev else 0.0
    if up_ct > down_ct:
        final_trend = "UP"
    elif down_ct > up_ct:
        final_trend = "DOWN"
    else:
        final_trend = "NEUTRAL"

    ml_trend_summary = {
        "n": n_ev,
        "up": up_ct,
        "down": down_ct,
        "neutral": neut_ct,
        "up_frac": round(float(up_frac), 3),
        "final_trend": final_trend
    }

    return {
        "events": car_events,
        "summary": car_summary,
        "per_event_ml": per_event_ml,           # NEW
        "ml_trend_summary": ml_trend_summary    # NEW
    }


def blend_with_scenario(proba_up_ml: float, car_summary: dict, w_prior=0.4):
    """
    Convex blend: final_p = (1-w)*ml + w*prior
    prior = shrinked fraction of positive CARs toward 0.5 based on sample size.
    """
    pos_frac = float(car_summary.get("car_pos_frac", 0.5))
    n = int(car_summary.get("n", 0))
    shrink = min(1.0, n / 10.0)  # 0..1 by 10 events
    prior = 0.5 + shrink * (pos_frac - 0.5)
    final = (1 - w_prior) * float(proba_up_ml) + w_prior * prior
    return max(0.0, min(1.0, final))

# --------------------
# Flask Routes
# --------------------
@app.route("/health")
def health():
    return jsonify({"ok": True, "time": now_utc().isoformat()})

@app.route("/news")
def news():
    ticker = request.args.get("ticker", "").strip()
    limit = int(request.args.get("limit", 30))
    if not ticker:
        return jsonify({"error": "ticker is required"}), 400
    items = fetch_news(ticker, limit=limit)
    return jsonify({"ticker": ticker, "count": len(items), "items": items})

# (NEW) Zerodha helper routes (optional)
@app.route("/kite/login_url")
def kite_login_route():
    try:
        url = kite_login_url()
        return jsonify({"login_url": url})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/kite/exchange")
def kite_exchange_route():
    req_token = request.args.get("request_token", "").strip()
    if not req_token:
        return jsonify({"error": "request_token is required"}), 400
    try:
        access_token = kite_exchange_request_token(req_token)
        return jsonify({"access_token": access_token})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Live WS (NEW)
@app.route("/live/subscribe")
def live_subscribe():
    symbol = request.args.get("symbol","").strip().upper()
    if not symbol:
        return jsonify({"error":"symbol required (e.g., RELIANCE)"}), 400
    try:
        _ensure_ws([symbol], exchange="NSE")
    except Exception as e:
        return jsonify({"error": str(e)}), 502
    return jsonify({"ok": True, "subscribed": symbol})

@app.route("/live/ticks")
def live_ticks():
    symbol = request.args.get("symbol","").strip().upper()
    if not symbol:
        return jsonify({"error":"symbol required"}), 400
    arr = list(_live_ticks.get(symbol, []))
    return jsonify({"symbol": symbol, "count": len(arr), "ticks": arr})

@app.route("/divergence")
def divergence():
    ticker = request.args.get("ticker", "").strip()
    lookback_default = 60 if FAST_MODE else 90
    lookback_days = int(request.args.get("lookback_days", lookback_default))
    interval = request.args.get("interval", "1h")
    provider = request.args.get("provider", "").strip().lower() or None
    if not ticker:
        return jsonify({"error": "ticker is required"}), 400

    try:
        prices = fetch_prices(ticker, interval=interval, lookback_days=lookback_days, provider=provider)
    except Exception as e:
        return jsonify({"error": f"price_fetch_failed: {e}"}), 502

    news_items = fetch_news(ticker, limit=(20 if FAST_MODE else 60))
    news_agg = aggregate_news_to_buckets(news_items, freq=interval)

    div = compute_divergence(prices, news_agg, freq=interval).dropna().tail(500)

    if div is None or div.empty:
        div_records = []
        rows = 0
    else:
        div_reset = div.reset_index()
        ts_col = div_reset.columns[0]
        div_reset = div_reset.rename(columns={ts_col: "ts"})
        div_reset["ts"] = pd.to_datetime(div_reset["ts"], errors="coerce").astype(str)
        div_records = div_reset.to_dict(orient="records")
        rows = len(div)

    payload = {
        "ticker": ticker,
        "interval": interval,
        "lookback_days": lookback_days,
        "rows": rows,
        "data": div_records
    }
    return jsonify(payload)

@app.route("/prices", methods=["GET", "OPTIONS"])
@cross_origin(origins=["http://localhost:5500", "http://127.0.0.1:5500"])
def prices_debug():
    # Handle preflight CORS request
    if request.method == "OPTIONS":
        return ("", 204)

    ticker = request.args.get("ticker", "TSLA").strip()
    interval = request.args.get("interval", "1h").strip()
    lookback_default = 60 if FAST_MODE else 90
    days = int(request.args.get("lookback_days", lookback_default))
    provider = request.args.get("provider", "").strip().lower() or None

    try:
        df = fetch_prices(ticker, interval=interval, lookback_days=days, provider=provider)
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    if df is None or df.empty:
        return jsonify({
            "ticker": ticker,
            "interval": interval,
            "rows": 0,
            "tail": []
        })

    tail = df.tail(10).reset_index()
    # Rename the first column (the index column) to "ts" robustly
    ts_col = tail.columns[0]
    tail = tail.rename(columns={ts_col: "ts"})
    tail["ts"] = pd.to_datetime(tail["ts"], errors="coerce").astype(str)

    return jsonify({
        "ticker": ticker,
        "interval": interval,
        "rows": int(df.shape[0]),
        "tail": tail.to_dict(orient="records")
    })
@app.route("/predict", methods=["GET", "OPTIONS"])
@cross_origin(origins=["http://localhost:5500", "http://127.0.0.1:5500"])
def predict():
    # Handle CORS preflight
    if request.method == "OPTIONS":
        return ("", 204)

    ticker = request.args.get("ticker", "").strip()
    horizon = request.args.get("horizon", "1d")  # '1h' or '1d'
    lookback_default = 60 if FAST_MODE else 90
    lookback_days = int(request.args.get("lookback_days", lookback_default))
    news_limit_default = 20 if FAST_MODE else 40
    news_limit = int(request.args.get("news_limit", news_limit_default))
    provider = request.args.get("provider", "").strip().lower() or None

    if not ticker:
        return jsonify({"error": "ticker is required"}), 400
    if horizon not in ("1h", "1d"):
        return jsonify({"error": "horizon must be '1h' or '1d'"}), 400

    # 1) Data
    try:
        prices = fetch_prices(
            ticker,
            interval=horizon,
            lookback_days=lookback_days,
            provider=provider
        )
    except Exception as e:
        return jsonify({"error": f"price_fetch_failed: {e}"}), 502

    news_items = fetch_news(ticker, limit=news_limit)
    news_agg = aggregate_news_to_buckets(news_items, freq=horizon)

    # 2) Features
    feats = build_features(prices, horizon=horizon)
    feats = join_price_news_features(feats, news_agg)

    # 3) Model & prediction
    try:
        res = train_and_predict(feats)
    except Exception as e:
        return jsonify({"error": f"model_training_failed: {e}"}), 500

    # 4) Narrative explanation
    narrative = narrative_from_news(news_items, window_hours=6)

    # 5) Divergence (last 50)
    div = compute_divergence(prices, news_agg, freq=horizon)
    div_records = []
    if div is not None:
        div = div.dropna().tail(50)
        if not div.empty:
            div_reset = div.reset_index()
            ts_col = div_reset.columns[0]
            div_reset = div_reset.rename(columns={ts_col: "ts"})
            div_reset["ts"] = pd.to_datetime(div_reset["ts"], errors="coerce").astype(str)
            div_records = div_reset.to_dict(orient="records")

    out = {
        "ticker": ticker,
        "horizon": horizon,
        "backtest_accuracy": round(res["backtest_acc"], 3),
        "prediction": res["latest_pred"],
        "proba_up": round(res["latest_proba_up"], 3),
        "explanation": {
            "narrative": narrative,
            "signals": {
                "news_bull_mean": round(float(feats["news_bull"].iloc[-1]), 3),
                "news_bear_mean": round(float(feats["news_bear"].iloc[-1]), 3),
                "news_count": int(feats["news_n"].iloc[-1]),
                "rsi14": round(float(feats["rsi14"].iloc[-1]), 2),
                "zret20": round(float(feats["zret20"].iloc[-1]), 3),
                "ema_ratio": round(float(feats["ema_ratio"].iloc[-1]), 4),
            },
        },
        "divergence": {
            "recent": div_records
        },
    }
    return jsonify(out)

# (NEW) Scenario-aware prediction route
@app.route("/scenario_predict", methods=["POST"])
def scenario_predict():
    """
    JSON body:
    {
      "prompt": "what will happen to the coal india share price if there is an earthquake",
      "ticker": "COALINDIA.NS",           # optional if prompt includes company
      "scenario": "earthquake",           # optional if prompt includes it
      "horizon": "1d",                    # '1d' or '1h' (ML part)
      "event_window": [-5, 10]            # days around event for CAR
    }
    """
    data = request.get_json(force=True, silent=True) or {}
    prompt = (data.get("prompt") or "").strip()

    p_ticker_like, p_scenario, _ = parse_scenario_prompt(prompt)
    scenario = data.get("scenario") or p_scenario
    ticker = data.get("ticker") or p_ticker_like or normalize_ticker_from_text(prompt, fallback=None)

    if not ticker:
        return jsonify({"error": "Could not infer ticker; pass 'ticker' explicitly (e.g., COALINDIA.NS)."}), 400
    if not scenario:
        return jsonify({"error": "Could not infer scenario; pass 'scenario' (e.g., 'earthquake')."}), 400

    horizon = data.get("horizon", "1d")
    if horizon not in ("1h", "1d"):
        return jsonify({"error": "horizon must be '1h' or '1d'"}), 400
    window = data.get("event_window", [-5, 10])
    if not (isinstance(window, (list, tuple)) and len(window) == 2):
        window = [-5, 10]

    # Force Zerodha provider for the entire scenario flow
    provider = "zerodha"

    # -------------------------
    # 1) Baseline ML prediction
    # -------------------------
    lookback_trials = [120, 240, 365] if FAST_MODE else [180, 365, 720, 1825]  # faster in FAST_MODE
    ml_proba = None
    ml_pred = None
    ml_acc = None
    last_err = None
    last_prices = None
    last_feats = None
    news_items = fetch_news(ticker, limit=(20 if FAST_MODE else 40))

    for lb in lookback_trials:
        try:
            prices = fetch_prices(ticker, interval=horizon, lookback_days=lb, provider=provider)
            last_prices = prices.copy()
            news_agg = aggregate_news_to_buckets(news_items, freq=horizon)
            feats = join_price_news_features(build_features(prices, horizon=horizon), news_agg)
            last_feats = feats.copy()
            if len(feats) < 120:
                last_err = f"after features only {len(feats)} rows (need >=120)"
                continue
            res = train_and_predict(feats)
            ml_proba = float(res["latest_proba_up"])
            ml_pred = res["latest_pred"]
            ml_acc = float(res["backtest_acc"])
            break
        except Exception as e:
            last_err = str(e)
            continue

    # Fallback: if we still don't have enough rows for ML, use a simple rule-based heuristic
    heuristic_used = False
    if ml_proba is None:
        # Ensure we have some price data to compute the heuristic on
        if last_prices is None or last_prices.empty:
            return jsonify({"error": f"price_fetch_failed: {last_err or 'no data'}"}), 502

        # Build minimal features from whatever we have
        feats = build_features(last_prices, horizon=horizon).copy()
        if feats is None or feats.empty:
            return jsonify({"error": f"baseline_model_failed: {last_err or 'no features'}"}), 500

        latest = feats.iloc[-1]
        # Simple scoring: EMA crossover + RSI extremes
        score = 0.5
        try:
            if latest.get("ema_ratio", 0.0) > 0:  # ema10 > ema20
                score += 0.15
            else:
                score -= 0.05
            rsi14 = float(latest.get("rsi14", 50))
            if rsi14 < 30:
                score += 0.10
            elif rsi14 > 70:
                score -= 0.10
        except Exception:
            pass

        ml_proba = float(max(0.0, min(1.0, score)))
        ml_pred = "UP" if ml_proba >= 0.5 else "DOWN"
        ml_acc = 0.5  # neutral placeholder
        heuristic_used = True

    # -----------------------------------
    # 2) Scenario analogs → CAR prior
    # -----------------------------------
    company_hint = "Coal India" if "COALINDIA" in ticker.upper() else ticker
    analog_dates = find_analog_event_dates(ticker, company_hint, scenario_key=scenario, limit_days=(1825 if FAST_MODE else 3650), max_events=(10 if FAST_MODE else 20))
    car = event_study_car(ticker, analog_dates, window=tuple(window), provider=provider)

    # -----------------------------------
    # 3) Blend prior + ML/Heuristic
    # -----------------------------------
    final_p = blend_with_scenario(ml_proba, car.get("summary", {}), w_prior=0.4)
    final_pred = "UP" if final_p >= 0.5 else "DOWN"

    # -----------------------------------
    # 4) Narrative
    # -----------------------------------
    scenario_expl = {
        "scenario": scenario,
        "analog_event_count": car["summary"].get("n", 0),
        "car_mean": round(car["summary"].get("car_mean", 0.0), 4),
        "car_pos_frac": round(car["summary"].get("car_pos_frac", 0.0), 3),
        "event_window": list(window),
        "example_event_dates": [e["event_date"] for e in car.get("events", [])[:5]]
    }

    return jsonify({
        "ticker": ticker,
        "horizon": horizon,
        "baseline": {
            "backtest_accuracy": round(ml_acc, 3),
            "prediction": ml_pred,
            "proba_up": round(ml_proba, 3),
            "note": ("heuristic_fallback_used" if heuristic_used else "ml_trained")
        },
        "scenario_blend": {
            "final_prediction": final_pred,
            "final_proba_up": round(final_p, 3),
            "weight_prior": 0.4
        },
        "scenario_explanation": scenario_expl,
        "car_events": car.get("events", [])[:10]
    })

# =================================================================
# News-only, Scenario-aware signal (added without changing anything)
# =================================================================
def _scenario_keywords_for(key: str) -> list[str]:
    if not key:
        return []
    key = key.strip().lower()
    kws = SCENARIO_KEYWORDS.get(key, [])
    base = [key] if key not in kws else []
    seen = set()
    out = []
    for w in base + list(kws):
        w = (w or "").strip().lower()
        if w and w not in seen:
            seen.add(w)
            out.append(w)
    return out

def filter_news_by_scenario(news_items, scenario_key: str):
    kws = _scenario_keywords_for(scenario_key)
    if not kws:
        return []
    out = []
    for it in news_items or []:
        title = (it.get("title") or "").lower()
        if not title:
            continue
        if any(kw in title for kw in kws):
            out.append(it)
    return out

def aggregate_scenario_signal(matched_items):
    n = len(matched_items or [])
    if n == 0:
        return {
            "count": 0,
            "bull_mean": 0.5,
            "bear_mean": 0.5,
            "neutral_mean": 1.0,
            "decision": "NEUTRAL",
            "confidence": 0.0,
            "threshold_used": 0.08
        }

    bulls, bears, neuts = [], [], []
    for it in matched_items:
        s = (it.get("sentiment") or {}).get("scores") or {}
        bulls.append(float(s.get("positive", 0.0)))
        bears.append(float(s.get("negative", 0.0)))
        neuts.append(float(s.get("neutral", 0.0)))

    bull_m = float(np.mean(bulls)) if bulls else 0.0
    bear_m = float(np.mean(bears)) if bears else 0.0
    neut_m = float(np.mean(neuts)) if neuts else 0.0

    margin = bull_m - bear_m
    tau = 0.08

    if margin > tau:
        decision = "UP"
    elif margin < -tau:
        decision = "DOWN"
    else:
        decision = "NEUTRAL"

    mag = abs(margin)
    base_conf = 1.0 / (1.0 + math.exp(-12 * (mag - tau)))
    size_boost = min(1.0, n / 10.0)
    confidence = float(max(0.0, min(0.95, base_conf * (0.6 + 0.4 * size_boost))))

    return {
        "count": n,
        "bull_mean": round(bull_m, 4),
        "bear_mean": round(bear_m, 4),
        "neutral_mean": round(neut_m, 4),
        "decision": decision,
        "confidence": round(confidence, 3),
        "threshold_used": tau
    }

@app.route("/scenario_news_predict", methods=["POST"])
def scenario_news_predict():
    """
    Lightweight scenario prediction that relies ONLY on news + sentiment.

    JSON body:
    {
      "ticker": "COALINDIA.NS",          # required
      "scenario": "earthquake",          # required (keys in SCENARIO_KEYWORDS)
      "limit": 60,                       # optional, default 40 in FAST_MODE else 80
      "lookback_hours": 72               # optional: only consider headlines newer than this window
    }
    """
    payload = request.get_json(force=True, silent=True) or {}
    ticker = (payload.get("ticker") or "").strip()
    scenario = (payload.get("scenario") or "").strip().lower()
    if not ticker:
        return jsonify({"error": "ticker is required"}), 400
    if not scenario:
        return jsonify({"error": "scenario is required"}), 400

    default_limit = 40 if FAST_MODE else 80
    limit = int(payload.get("limit", default_limit))
    lookback_hours = int(payload.get("lookback_hours", 72))

    all_items = fetch_news(ticker, limit=limit)
    tot = len(all_items or [])

    cutoff = now_utc() - timedelta(hours=lookback_hours)
    fresh = []
    for it in all_items:
        ts = to_utc(it.get("publishedAt"))
        if ts is None or ts >= cutoff:
            fresh.append(it)

    matched = filter_news_by_scenario(fresh, scenario_key=scenario)

    for it in matched:
        s = it.get("sentiment") or {}
        lbl = s.get("label")
        if not lbl and "scores" in s:
            sc = s["scores"] or {}
            lbl = max(sc, key=sc.get) if sc else "neutral"
        it["sentiment"]["label"] = lbl or "neutral"

    signal = aggregate_scenario_signal(matched)

    examples = []
    for it in matched[:6]:
        examples.append({
            "title": _clean_title(it.get("title", "")),
            "publishedAt": (to_utc(it.get("publishedAt")) or now_utc()).isoformat(),
            "url": it.get("url"),
            "label": (it.get("sentiment") or {}).get("label", "neutral")
        })

    return jsonify({
        "ticker": ticker,
        "scenario": scenario,
        "window": {"lookback_hours": lookback_hours},
        "tot_headlines": tot,
        "matched": len(matched),
        "signal": signal,
        "examples": examples
    })

# =====================================================================
# NEW: Extended timeframe — news-derived event-study based prediction
# =====================================================================
def _company_hint_from_ticker(ticker: str) -> str:
    t = (ticker or "").upper().strip()
    if not t:
        return ""
    # Basic pretty hint: strip suffix and title-case
    base = t.split(".")[0]
    return base.title()

def _car_to_decision(car_summary: dict) -> dict:
    """
    Turn CAR aggregate into a clear call.
    Uses positive-CAR fraction and mean CAR to determine direction and confidence.
    """
    n = int(car_summary.get("n", 0))
    pos_frac = float(car_summary.get("car_pos_frac", 0.5))
    car_mean = float(car_summary.get("car_mean", 0.0))

    # Probability prior from pos_frac, shrunk toward 0.5 for small n
    shrink = min(1.0, n / 15.0)  # saturate around 15 events
    prob_up = 0.5 + shrink * (pos_frac - 0.5)

    # Direction vote: combine pos_frac and sign of mean
    if prob_up > 0.52 and car_mean >= 0:
        direction = "UP"
    elif prob_up < 0.48 and car_mean <= 0:
        direction = "DOWN"
    else:
        # tie-breaker on mean
        direction = "UP" if car_mean > 0 else ("DOWN" if car_mean < 0 else "NEUTRAL")

    # Confidence: calibrated by distance from 0.5 and sample size
    margin = abs(prob_up - 0.5)
    size_boost = min(1.0, n / 20.0)
    confidence = float(max(0.05, min(0.97, (0.6 * margin * 4.0 + 0.4 * size_boost))))  # 0.05..0.97

    return {
        "final_prediction": direction,
        "final_proba_up": round(prob_up, 3),
        "confidence": round(confidence, 3)
    }

@app.route("/scenario_news_eventstudy", methods=["POST", "OPTIONS"])
@cross_origin(origins=["http://localhost:5500","http://127.0.0.1:5500"])
def scenario_news_eventstudy():
    if request.method == "OPTIONS":
        return ("", 204)
    """
    Historical news → scenario date detection → CAR → prediction.
    Predicts what *typically* happens if the scenario occurs, based on past
    news for the same ticker (and its aliases).

    Body:
    {
      "prompt": "What happens to Reliance share price if there is a merger?",
      "ticker": "RELIANCE.NS",
      "scenario": "merger",
      "horizon": "1d",
      "event_window": [-5, 10],
      "lookback_days": 3650,         # optional (default: 5y in FAST_MODE, 10y else)
      "max_events": 30               # optional hard cap on scenario dates
    }
    """
    data = request.get_json(force=True, silent=True) or {}
    prompt = (data.get("prompt") or "").strip()

    # infer from prompt when possible
    p_ticker_like, p_scenario, _ = parse_scenario_prompt(prompt)
    scenario = (data.get("scenario") or p_scenario or "").strip().lower()
    ticker = (data.get("ticker") or p_ticker_like or "").strip() or normalize_ticker_from_text(prompt)

    if not ticker:
        return jsonify({"error": "ticker is required (e.g., RELIANCE.NS)"}), 400
    if not scenario:
        return jsonify({"error": "scenario is required (e.g., 'merger')"}), 400

    horizon = (data.get("horizon") or "1d").strip().lower()
    if horizon not in ("1d",):  # event study is daily
        horizon = "1d"
    window = data.get("event_window", [-5, 10])
    if not (isinstance(window, (list, tuple)) and len(window) == 2):
        window = [-5, 10]

    # Extended timeframe defaults
    default_lookback = 365*5 if FAST_MODE else 365*10
    lookback_days = int(data.get("lookback_days", default_lookback))
    max_events = int(data.get("max_events", (30 if FAST_MODE else 60)))

    # Resolve a friendly company hint (improves alias search)
    hint = _company_hint_from_ticker(ticker)
    # Find scenario dates from *this ticker's* historical news/aliases
    dates = find_analog_event_dates(
        ticker=ticker,
        company_hint=hint,
        scenario_key=scenario,
        limit_days=lookback_days,
        max_events=max_events
    )

    # Run CAR against benchmark with Zerodha provider (falls back to Yahoo for ^NSEI benchmark if needed)
    car = event_study_car(ticker, dates, window=tuple(window), provider="zerodha")

    # Turn CAR aggregate into a prediction
    decision = _car_to_decision(car.get("summary", {}))

    response = {
        "prompt": prompt,
        "ticker": ticker,
        "scenario": scenario,
        "horizon": horizon,
        "event_window": list(window),
        "lookback_days": lookback_days,
        "detected_event_count": int(car.get("summary", {}).get("n", 0)),
        "car_summary": {
            "car_mean": round(float(car.get("summary", {}).get("car_mean", 0.0)), 5),
            "car_median": round(float(car.get("summary", {}).get("car_median", 0.0)), 5),
            "car_pos_frac": round(float(car.get("summary", {}).get("car_pos_frac", 0.0)), 3),
            "car_p5": round(float(car.get("summary", {}).get("car_p5", 0.0)), 5),
            "car_p95": round(float(car.get("summary", {}).get("car_p95", 0.0)), 5)
        },
        "prediction": decision,
        "example_event_dates": [e["event_date"] for e in car.get("events", [])[:10]]
    }
    return jsonify(response)

# =====================================================
# NEW: direct Gemini → dates → Zerodha flow (your ask)
# =====================================================
@app.route("/scenario_eventstudy_gemini", methods=["POST"])
def scenario_eventstudy_gemini():
    """
    End-to-end (as requested):
      1) Build a precise prompt including the scenario and aliases → send to Gemini
      2) Gemini returns a JSON list of dates for the scenario
      3) Use Zerodha prices to evaluate up/down/neutral around those dates
      4) Predict likely outcome if it happens again

    Body:
    {
      "ticker": "COALINDIA.NS",
      "scenario": "earthquake",
      "lookback_days": 1825,
      "max_events": 20,
      "event_window": [-5, 10]
    }
    """
    data = request.get_json(force=True, silent=True) or {}
    ticker = (data.get("ticker") or "").strip()
    scenario = (data.get("scenario") or "").strip().lower()
    if not ticker:
        return jsonify({"error": "ticker is required (e.g., COALINDIA.NS)"}), 400
    if not scenario:
        return jsonify({"error": "scenario is required (e.g., 'earthquake')"}), 400
    if not GOOGLE_API_KEY:
        return jsonify({"error": "GOOGLE_API_KEY missing in environment"}), 500

    lookback_days = int(data.get("lookback_days", (365*5 if FAST_MODE else 365*10)))
    max_events = int(data.get("max_events", (10 if FAST_MODE else 20)))
    window = data.get("event_window", [-5, 10])
    if not (isinstance(window, (list, tuple)) and len(window) == 2):
        window = [-5, 10]

    hint = _company_hint_from_ticker(ticker)
    prompt_text = _gemini_prompt_for_dates(
        ticker=ticker,
        scenario_key=scenario,
        company_hint=hint or ticker,
        lookback_days=lookback_days,
        max_events=max_events
    )
    dates = _call_gemini_for_dates(prompt_text)

    if not dates:
        return jsonify({
            "ticker": ticker,
            "scenario": scenario,
            "lookback_days": lookback_days,
            "max_events": max_events,
            "gemini_prompt": prompt_text,
            "gemini_dates": [],
            "error": "Gemini did not return usable dates"
        }), 502

    # Event study via Zerodha
    car = event_study_car(ticker, dates, window=tuple(window), provider="zerodha")
    decision = _car_to_decision(car.get("summary", {}))

    # Optional: simple per-event D→D+1 classification (up/down/neutral)
    per_event = []
    try:
        px = fetch_prices(ticker, interval="1d", lookback_days=min(1990, lookback_days), provider="zerodha")
        px = _daily_close(px)
        cls_horizon = 1  # next-day
        for d in dates:
            idx = px.index.get_indexer([pd.Timestamp(d.date(), tz="UTC")], method="nearest")
            i = idx[0] if len(idx) else None
            label = "NA"
            if i is not None and i + cls_horizon < len(px):
                p0 = float(px["close"].iloc[i])
                p1 = float(px["close"].iloc[i + cls_horizon])
                chg = (p1 - p0) / p0 if p0 else 0.0
                if chg > 0.003:
                    label = "UP"
                elif chg < -0.003:
                    label = "DOWN"
                else:
                    label = "NEUTRAL"
                per_event.append({"event_date": d.date().isoformat(), "d0_close": p0, "d1_close": p1, "label": label})
    except Exception as e:
        app.logger.warning(f"Per-event classification skipped: {e}")

    # ===== Slim JSON response: remove unnecessary fields =====
    return jsonify({
        "ticker": ticker,
        "scenario": scenario,
        "lookback_days": lookback_days,
        "gemini_dates": [d.date().isoformat() for d in dates],
        "car_summary": car.get("summary", {}),
        "prediction": decision
    })


# ==========================
# Zerodha-only live Nifty/Sensex (1s polling) — no instruments() call
# ==========================
INDEX_LIVE = {"NIFTY50": None, "SENSEX": None}

def _index_poll_loop_zerodha():
    """
    Poll Zerodha quote() once per second for Nifty 50 and Sensex using exchange:tradingsymbol,
    avoiding instruments('INDICES') entirely.
    """
    try:
        kc = _kite_client()
    except Exception as e:
        app.logger.warning(f"Cannot start index poller (no Zerodha client): {e}")
        return

    # Use direct identifiers; works for indices without needing instrument tokens.
    instruments = ["NSE:NIFTY 50", "BSE:SENSEX"]

    while True:
        try:
            q = kc.quote(instruments)  # keys will be the same strings we passed
            # Nifty 50
            nd = q.get("NSE:NIFTY 50") or {}
            lp = nd.get("last_price")
            if lp is not None:
                INDEX_LIVE["NIFTY50"] = float(lp)

            # Sensex
            sd = q.get("BSE:SENSEX") or {}
            lp2 = sd.get("last_price")
            if lp2 is not None:
                INDEX_LIVE["SENSEX"] = float(lp2)
        except Exception as e:
            app.logger.warning(f"Index poll error: {e}")
        time.sleep(1)

# Start the 1s poller thread (daemon)
try:
    threading.Thread(target=_index_poll_loop_zerodha, daemon=True).start()
except Exception as e:
    app.logger.warning(f"Failed to start index poller thread: {e}")

@app.route("/live_indices")
def live_indices():
    return jsonify({
        "NIFTY50": INDEX_LIVE["NIFTY50"],
        "SENSEX": INDEX_LIVE["SENSEX"],
        "ts": now_utc().isoformat()
    })



# --------------------
# Main
# --------------------
if __name__ == "__main__":
    # Warm up light sentiment to avoid first-hit latency
    ensure_vader()
    if USE_FINBERT:
        ensure_finbert()
    app.run(host="0.0.0.0", port=5000, debug=True)
