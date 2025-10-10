# 📈 Market Wise — AI-Powered Indian Stock Prediction Platform

Market Wise is a full-stack application that predicts and visualizes Indian stock market movements using real-time prices, historical data, news sentiment, and scenario event studies.  
It features a **Flask + Zerodha API backend** and a **static HTML/Tailwind CSS + JS frontend**.

---

## 🚀 Features

### 🧠 **Backend** (Flask + Zerodha)
- `/predict` — Predict stock movement for selected tickers using price features + news sentiment.
- `/prices` — Fetch real-time or historical stock prices from Zerodha (fallback to Yahoo).
- `/scenario_news_eventstudy` — Run event studies to simulate how certain scenarios (e.g. mergers, strikes) impacted stock prices historically.
- `/news` (internal) — Aggregates Google + Bing News RSS for sentiment analysis.
- Supports:
  - Zerodha historical data (using KiteConnect)
  - Yahoo Finance, Stooq, AlphaVantage, Binance (as fallbacks)
  - FinBERT or VADER sentiment analysis
- CORS-enabled for local development with the frontend.

### 🌐 **Frontend**
- Built using **HTML + Tailwind CSS + vanilla JS**.
- **Landing Page** (`landing.html`) — Clean entry point with CTA.
- **Home Page** (`home.html`) — Stock selector + real-time price display + prediction.
- **Prediction Page** (`predict.html`) — Detailed model explanation, KPIs, signals, divergence flags, and chart.
- **What If? Page** (`whatif.html`) — Scenario simulations using `/scenario_news_eventstudy`.
- **About Us Page** (`aboutus.html`) — Mission, methodology, and contact.

---

## 🧭 Project Structure


---

⚙️ Backend Setup

1️⃣ Install dependencies
```bash cd "MarketWise Backend" python -m venv venv source venv/bin/activate # On Windows: venv\Scripts\activate pip install -r requirements.txt ```

2️⃣ Add your Zerodha & API keys to .env
ZERODHA_API_KEY=xxxx
ZERODHA_API_SECRET=xxxx
ZERODHA_ACCESS_TOKEN=xxxx
FAST_MODE=1

3️⃣ Run the Flask backend
python app_3.py


🌐 Frontend Setup
1️⃣ Start a simple local server
cd "MarketWise Frontend"
python -m http.server 5500

2️⃣ CORS Setup

The backend is configured to allow:

http://localhost:5500
http://127.0.0.1:5500


---

Authors

Atharva Arjunwadkar
Laveen Chordia
Shankar Ramavat
Devashish Dhope

Team Techtonic — Fusion Hackathon 2025

