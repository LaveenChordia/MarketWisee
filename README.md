# 📈 Market Wise — AI-Powered Indian Stock Prediction Platform

Market Wise is a full-stack application that predicts and visualizes Indian stock market movements using real-time prices, historical data, news sentiment, and scenario event studies.  
It features a **Flask + Zerodha API backend** and a **static HTML/Tailwind CSS + JS frontend**.

---

🚀 Features
🧠 Backend (Flask + Zerodha + ML/NLP)

The backend is a Flask server that powers all predictions, price fetching, sentiment analysis, and scenario simulations. It’s designed to work primarily with Zerodha’s Kite API, with intelligent fallbacks to Yahoo Finance and others.

🧭 Key Endpoints

/predict

Takes a ticker and predicts short-term price movement (e.g., 1-day horizon).

Combines price-based technical indicators (e.g., RSI, EMA ratio, z-scores) with news sentiment features built using FinBERT or VADER.

Trains lightweight models on the fly using recent historical data (default 360-day lookback).

Returns:

Model prediction (Up/Down)

Probability of upward move

Backtest accuracy on historical data

Latest signal values

Narrative summary generated from recent news headlines

/prices

Returns recent or historical price data for a given ticker.

Supports Zerodha as the primary data provider, and automatically falls back to Yahoo Finance if Zerodha fails.

Used by the frontend to display real-time stock price and populate charts.

/scenario_news_eventstudy

Runs an event study using historical news data to simulate what typically happens to a stock when a certain scenario occurs (e.g., “merger”, “strike”, “regulatory action”).

Detects scenario-related event dates by scanning historical headlines for keywords and patterns.

Computes Cumulative Abnormal Returns (CAR) relative to a benchmark (NSE index), over a configurable event window (default: [-5, 10] days).

Returns CAR statistics, prediction direction, and example past event dates.

/news (internal)

Collects and aggregates recent news for tickers using Google News + Bing RSS feeds.

Feeds into sentiment analysis and scenario detection pipelines.

🧰 Additional Backend Capabilities

Uses KiteConnect API for Zerodha data.

Falls back to Yahoo Finance, Stooq, AlphaVantage, and Binance for resilience.

FinBERT / VADER sentiment models extract bullish vs bearish sentiment from headlines.

Event detection identifies relevant scenario occurrences over historical time windows.

CORS is enabled for local development (http://localhost:5500), making it easy to work with a separate frontend.

🌐 Frontend (HTML + Tailwind CSS + Vanilla JS)

The frontend is a lightweight static web interface built with HTML, Tailwind CSS, and vanilla JavaScript. It connects to the backend to display live data, predictions, explanations, and scenario analysis.

📄 Pages

🏠 Landing Page (landing.html)

Simple, responsive entry point with branding and navigation.

📊 Home Page (home.html)

Lets the user select a stock from a dropdown.

Displays the real-time stock price fetched via /prices.

Allows users to generate short-term predictions using /predict.

Includes a “View Detailed Description” button to navigate to the detailed prediction page with the selected stock.

🔍 Prediction Page (predict.html)

Displays detailed model output for the selected ticker:

Latest prediction & probability

Backtest accuracy

Technical signals (RSI, EMA ratio, z-ret, news sentiment metrics)

Divergence flags over recent periods

Narrative summary of recent news

Also fetches live price data to display current stock value at the top.

🧠 What If? Page (whatif.html)

A unique feature that lets users simulate hypothetical scenarios for a chosen stock.

Scenarios supported:

Merger

Regulatory action

Strikes or labor unrest

Fires, floods, earthquakes (physical disruptions)

When you select a stock and scenario and click “Simulate Impact”:

It sends a request to /scenario_news_eventstudy.

The backend scans historical news for similar scenarios for that stock.

It identifies past event dates, runs an event study around those dates, and calculates CAR statistics.

The frontend then displays:

Prediction (e.g., “DOWN (63.0%)”) — based on CAR direction and distribution

CAR Mean & Median — typical average returns after the scenario

Positive Fraction — % of events with positive CAR

P5 / P95 bands — showing pessimistic and optimistic bounds

Example historical event dates detected

Essentially, this feature answers:

“What typically happens to this stock if this kind of scenario occurs?”

ℹ️ About Us Page (aboutus.html)

Explains the project goals, data sources, methodology, and team information.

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


--- 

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

##Atharva Arjunwadkar
##Laveen Chordia
##Shankar Ramavat
##Devashish Dhope

Team Techtonic — Fusion Hackathon 2025

