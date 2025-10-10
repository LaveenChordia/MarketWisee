# 📈 Zerodha + ML Stock Analysis Backend

A Flask-based backend that integrates **Zerodha Kite**, **Yahoo Finance**, and **News Sentiment Analysis** with a **Machine Learning model** to analyze and predict stock trends.  
It includes live market data (via Zerodha), sentiment extraction (via NewsAPI / Google News), feature engineering, divergence detection, and price direction predictions.

---

## 🚀 Features

- ✅ **Historical Data** from Zerodha or Yahoo Finance  
- 🧠 **ML Model** — RandomForest + CalibratedClassifierCV for price direction prediction  
- 📰 **News Sentiment** — FinBERT (or VADER fallback) for financial sentiment analysis  
- 🛰️ **Divergence Radar** — Detects price vs sentiment divergences  
- 🔴 **Live WS Subscription** — Subscribe to Zerodha live tick data  
- 🌐 **REST API** endpoints for Postman / frontend dashboards

---

## 🧰 Tech Stack

- **Python 3.10+**
- **Flask**
- **scikit-learn**, **pandas**, **numpy**
- **transformers** (FinBERT sentiment model)
- **yfinance**, **Zerodha KiteConnect**
- **NewsAPI** or Google News RSS

---

## 🧪 Quick Setup

### 1️⃣ Clone the repo

```bash
git clone https://github.com/atharva7577/MarketWise.git
