# 📈 Market Wise — AI-Powered Indian Stock Prediction Platform

**Market Wise** is a full-stack platform that predicts and visualizes Indian stock market movements using **real-time prices**, **historical data**, **news sentiment**, and **scenario event studies**.  

It features a **Flask + Zerodha API backend** and a **static HTML/Tailwind CSS + JavaScript frontend**, built for speed, resilience, and insight.

---

## 🚀 Features

### 🧠 Backend (Flask + Zerodha + ML/NLP)
The backend powers predictions, sentiment analysis, price fetching, and scenario simulations. It’s built around Zerodha’s Kite API with intelligent fallbacks to Yahoo Finance and others.

#### 🔑 Key Endpoints

- **`/predict`**
  - Takes a ticker and predicts short-term price movement (1-day horizon).
  - Combines technical indicators (e.g., RSI, EMA ratio, z-scores) with news sentiment (FinBERT/VADER).
  - Trains lightweight models on the fly using a 360-day lookback.
  - **Returns:**  
    - Predicted direction (Up/Down)  
    - Probability of upward move  
    - Backtest accuracy  
    - Latest signal values  
    - Narrative summary from recent news headlines

- **`/prices`**
  - Returns recent or historical price data for a given ticker.  
  - Uses Zerodha as the primary source, with automatic fallback to Yahoo Finance.  
  - Powers the live price charts in the frontend.

- **`/scenario_news_eventstudy`**
  - Runs an **event study** using historical news data to simulate what typically happens when specific scenarios occur (e.g., mergers, strikes, regulatory actions).
  - Scans historical headlines for scenario keywords.
  - Computes **Cumulative Abnormal Returns (CAR)** relative to NSE indices over an event window (default: [-5, 10] days).
  - **Returns:**  
    - CAR statistics  
    - Predicted direction  
    - Positive/negative fractions  
    - Example past event dates

- **`/news`** *(Internal)*  
  - Aggregates recent news from Google News and Bing RSS.  
  - Feeds sentiment and scenario detection pipelines.

#### 🧰 Additional Capabilities
- Zerodha KiteConnect API integration  
- Fallbacks: Yahoo Finance, Stooq, AlphaVantage, Binance  
- FinBERT / VADER sentiment analysis  
- Event detection for scenario tagging  
- CORS enabled for `http://localhost:5500` during development

---

## 🌐 Frontend (HTML + Tailwind CSS + Vanilla JS)
The frontend is a **lightweight static web interface** that connects to the backend to display live data, predictions, explanations, and scenario simulations.

### 📄 Pages

- 🏠 **Landing Page** (`landing.html`)  
  Clean, responsive entry point with branding and navigation.

- 📊 **Home Page** (`home.html`)  
  - Select a stock from a dropdown.  
  - View real-time stock prices via `/prices`.  
  - Generate short-term predictions via `/predict`.  
  - “View Detailed Description” navigates to the detailed prediction page.

- 🔍 **Prediction Page** (`predict.html`)  
  - Shows model output for the selected ticker:  
    - Latest prediction & probability  
    - Backtest accuracy  
    - Technical indicators & sentiment metrics  
    - Divergence flags and narrative summaries  
  - Displays current stock value at the top.

- 🧠 **What If? Page** (`whatif.html`)  
  Simulate hypothetical scenarios such as:  
  - Merger  
  - Regulatory Action  
  - Strikes / Labor Unrest  
  - Fires, Floods, Earthquakes  

  The backend identifies historical scenario occurrences, runs event studies, and returns CAR statistics. The frontend displays:
  - Predicted direction (e.g., “DOWN (63.0%)”)  
  - CAR Mean & Median  
  - Positive Fraction (%)  
  - P5 / P95 CAR bands  
  - Example historical events

  ✨ **This answers:** *“What typically happens to this stock if this kind of scenario occurs?”*

- ℹ️ **About Us Page** (`aboutus.html`)  
  Explains the project goals, data sources, methodology, and team information.

---

## 🧭 Project Structure

```
MarketWise/
├── MarketWise Backend/
│   ├── app.py            # Flask API (predict, prices, scenario event study)
│   ├── requirements.txt
│   └── ...
└── MarketWise Frontend/
    ├── landing.html
    ├── home.html
    ├── predict.html
    ├── whatif.html
    ├── aboutus.html
    └── ...
```

---

## ⚙️ Backend Setup

1️⃣ **Install dependencies**
```bash
cd "MarketWise Backend"
python -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2️⃣ **Configure `.env`** (never commit this file)
```
ZERODHA_API_KEY=xxxx
ZERODHA_API_SECRET=xxxx
ZERODHA_ACCESS_TOKEN=xxxx
FAST_MODE=1
```
To get an access token, open `/kite/login_url`, log in, and pass the returned request token to `/kite/exchange`.

3️⃣ **Run the Flask server**
```bash
python app.py
```

## 🌐 Frontend Setup

1️⃣ **Start a local server**
```bash
cd "MarketWise Frontend"
python -m http.server 5500
```

2️⃣ **CORS:** the backend accepts requests from `http://localhost:5500` and `http://127.0.0.1:5500`.

---

## 👥 Team

Built by **Team Techtonic** at **Fusion Hackathon 2025**.

- **Atharva Arjunwadkar** ([@atharva7577](https://github.com/atharva7577))
- **Laveen Chordia** ([@LaveenChordia](https://github.com/LaveenChordia))
- **Shankar Ramavat** ([@shankarramavat](https://github.com/shankarramavat))
- **Devashish Dhope**
