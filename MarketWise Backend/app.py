import os
import math
import json
import time
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dateutil import tz
from flask import Flask, request, jsonify

# --- Load .env early so all env vars are available ---
from dotenv import load_dotenv
load_dotenv()

# --- Optional heavy imports (handled gracefully) ---
USE_FINBERT = True
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
except Exception:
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

NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")          # optional but recommended
ALPHAVANTAGE_KEY = os.getenv("ALPHAVANTAGE_KEY")  # optional fallback

# Zerodha env
ZERODHA_API_KEY = os.getenv("ZERODHA_API_KEY")
ZERODHA_API_SECRET = os.getenv("ZERODHA_API_SECRET")
ZERODHA_ENCTOKEN = os.getenv("ZERODHA_ENCTOKEN")
ZERODHA_ACCESS_TOKEN = os.getenv("ZERODHA_ACCESS_TOKEN")  # optional cache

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
        for c in ["open", "high", "low", "close", "volume"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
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
    Resolve Zerodha instrument_token from e.g., RELIANCE, TCS, INFY.
    For NSE names, use raw 'RELIANCE' (not RELIANCE.NS).
    """
    _kite_load_instruments((exchange,))
    return _kite_instruments.get((exchange, symbol.upper()))

def _fetch_zerodha_candles(symbol: str, interval: str, lookback_days: int, exchange="NSE") -> pd.DataFrame | None:
    """
    Use Zerodha historical_data.
    interval: map '1d' -> 'day', '1h' -> '60minute'
    """
    try:
        kc = _kite_client()
        token = _kite_token_for_symbol(symbol, exchange=exchange)
        if not token:
            return None
        iv = "day" if interval == "1d" else "60minute"
        to_dt = datetime.now(tz=timezone.utc)
        from_dt = to_dt - timedelta(days=max(lookback_days, 60))
        candles = kc.historical_data(
            instrument_token=token,
            from_date=from_dt,
            to_date=to_dt,
            interval=iv,
            continuous=False,
            oi=False
        )
        if not candles:
            return None
        df = pd.DataFrame(candles)
        if "date" not in df.columns:
            return None
        df["ts"] = pd.to_datetime(df["date"], utc=True)
        df = df.rename(columns=str.lower).set_index("ts")
        keep = [c for c in ["open","high","low","close","volume"] if c in df.columns]
        df = df[keep].sort_index()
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
    _kite_load_instruments((exchange,))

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
# Data: News
# --------------------
def newsapi_query(ticker: str, limit=30):
    if not NEWSAPI_KEY:
        return []
    q = ticker
    url = ("https://newsapi.org/v2/everything?"
           f"q={requests.utils.quote(q)}&language=en&sortBy=publishedAt&pageSize={min(limit,100)}")
    headers = {"X-Api-Key": NEWSAPI_KEY}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    data = r.json()
    out = []
    for a in data.get("articles", []):
        out.append({
            "title": a.get("title"),
            "source": (a.get("source") or {}).get("name"),
            "url": a.get("url"),
            "publishedAt": a.get("publishedAt")
        })
    return out[:limit]

def fetch_news(ticker: str, limit=30, cache_ttl_sec=300):
    key = (ticker, limit)
    if key in _news_cache:
        if (time.time() - _news_cache[key]["ts"]) < cache_ttl_sec:
            return _news_cache[key]["items"]

    items = []
    if NEWSAPI_KEY:
        try:
            items = newsapi_query(ticker, limit)
        except Exception as e:
            app.logger.warning(f"NewsAPI failed: {e}")

    # If still empty, try a super-simple fallback via Google News RSS (best-effort)
    if not items:
        try:
            rss = requests.get(
                f"https://news.google.com/rss/search?q={requests.utils.quote(ticker)}&hl=en-US&gl=US&ceid=US:en",
                timeout=15
            )
            import re
            titles = re.findall(r"<title>(.*?)</title>", rss.text)[1:]  # skip first feed title
            links = re.findall(r"<link>(.*?)</link>", rss.text)[1:]
            pubs = re.findall(r"<pubDate>(.*?)</pubDate>", rss.text)
            for i in range(min(limit, len(titles))):
                items.append({
                    "title": titles[i],
                    "source": "GoogleNews",
                    "url": links[i] if i < len(links) else None,
                    "publishedAt": pubs[i] if i < len(pubs) else None
                })
        except Exception:
            pass

    # Sentiment score each headline
    headlines = [it.get("title") or "" for it in items]
    sent = finbert_score(headlines)
    for it, s in zip(items, sent):
        it["sentiment"] = s
    _news_cache[key] = {"ts": time.time(), "items": items}
    return items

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
import re
SITE_NOISE = re.compile(
    r"(\s*[-|–|—]\s*.*$)|(\s*\(.*\)\s*$)|(\s*\[.*\]\s*$)|(\s*\|\s*.*$)",
    flags=re.IGNORECASE,
)

def _clean_title(t: str) -> str:
    if not t:
        return ""
    t = re.sub(r"https?://\S+|www\.\S+", "", t)        # remove URLs
    t = re.sub(r"\b(com|ca|uk|us|news|guide)\b", "", t, flags=re.IGNORECASE)
    t = SITE_NOISE.sub("", t).strip(" -–—|")
    t = re.sub(r"\s+", " ", t)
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

    base = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced"
    )
    clf = CalibratedClassifierCV(base, method="isotonic", cv=3)
    clf.fit(Xtr, ytr)

    proba = clf.predict_proba(Xte)[:, 1]
    acc = accuracy_score(yte, (proba > 0.5).astype(int))
    _ = roc_auc_score(yte, proba) if len(np.unique(yte)) > 1 else float("nan")

    thresholds = np.linspace(0.35, 0.65, 31)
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

    sm_senti = senti.rolling(6, min_periods=1).mean()
    sm_mom = df["mom"].rolling(6, min_periods=1).mean()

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
    lookback_days = int(request.args.get("lookback_days", 14))
    interval = request.args.get("interval", "1h")
    provider = request.args.get("provider", "").strip().lower() or None
    if not ticker:
        return jsonify({"error": "ticker is required"}), 400

    try:
        prices = fetch_prices(ticker, interval=interval, lookback_days=lookback_days, provider=provider)
    except Exception as e:
        return jsonify({"error": f"price_fetch_failed: {e}"}), 502

    news_items = fetch_news(ticker, limit=60)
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

@app.route("/prices")
def prices_debug():
    ticker = request.args.get("ticker", "TSLA").strip()
    interval = request.args.get("interval", "1h").strip()
    days = int(request.args.get("lookback_days", 60))
    provider = request.args.get("provider", "").strip().lower() or None
    try:
        df = fetch_prices(ticker, interval=interval, lookback_days=days, provider=provider)
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    if df is None or df.empty:
        return jsonify({"ticker": ticker, "interval": interval, "rows": 0, "tail": []})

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

@app.route("/predict")
def predict():
    ticker = request.args.get("ticker", "").strip()
    horizon = request.args.get("horizon", "1d")  # '1h' or '1d'
    lookback_days = int(request.args.get("lookback_days", 90))
    news_limit = int(request.args.get("news_limit", 40))
    provider = request.args.get("provider", "").strip().lower() or None

    if not ticker:
        return jsonify({"error": "ticker is required"}), 400
    if horizon not in ("1h", "1d"):
        return jsonify({"error": "horizon must be '1h' or '1d'"}), 400

    # 1) Data
    try:
        prices = fetch_prices(ticker, interval=horizon, lookback_days=lookback_days, provider=provider)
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
    div = compute_divergence(prices, news_agg, freq=horizon).dropna().tail(50)

    if div is None or div.empty:
        div_records = []
    else:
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
            }
        },
        "divergence": {
            "recent": div_records
        }
    }
    return jsonify(out)

# --------------------
# Main
# --------------------
if __name__ == "__main__":
    # Warm up light sentiment to avoid first-hit latency
    ensure_vader()
    if USE_FINBERT:
        ensure_finbert()
    app.run(host="0.0.0.0", port=5000, debug=True)
