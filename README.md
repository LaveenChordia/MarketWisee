<div align="center">
  <h1>📈 MarketWise 🧠</h1>
  <p><strong>Intelligent Stock Analysis & Prediction Engine</strong></p>
</div>

<br />

**MarketWise** is an advanced, full-stack application that integrates **Zerodha Kite**, **Yahoo Finance**, and **News Sentiment Analysis** with a **Machine Learning model** to analyze, visualize, and predict stock trends. 

Designed for traders and quantitative analysts, MarketWise provides a seamless fusion of live market data, AI-driven sentiment extraction, and robust feature engineering to help you make informed trading decisions.

---

## 🚀 Key Features

- ✅ **Historical & Live Data:** Fetches reliable market data via Zerodha KiteConnect and Yahoo Finance.
- 🧠 **Machine Learning Predictions:** Employs a sophisticated `RandomForestClassifier` combined with `CalibratedClassifierCV` to forecast price directions.
- 📰 **News Sentiment Analysis:** Utilizes state-of-the-art NLP (`FinBERT` with `VADER` fallback) to analyze real-time financial news sentiment and its impact on the market.
- 🛰️ **Divergence Radar:** Automatically detects critical divergences between price actions and market sentiment.
- 🔴 **Live WS Subscription:** Subscribe to live tick data from Zerodha for real-time tracking.
- 🌐 **Interactive Dashboard:** Beautiful, responsive frontend providing visual insights, "What-If" scenarios, and prediction interfaces.
- 🔌 **RESTful API Backend:** Powerful Flask-based API for custom frontend dashboards or Postman testing.

---

## 🧰 Tech Stack

### Frontend
- **HTML5, CSS3, Vanilla JavaScript**
- Modern UI with dynamic visualizations and "What-If" scenario simulations.

### Backend
- **Core:** Python 3.10+, Flask
- **Data & ML:** `scikit-learn`, `pandas`, `numpy`, `scipy`
- **NLP:** `transformers` (FinBERT sentiment model), `nltk`
- **Integrations:** `yfinance`, `Zerodha KiteConnect`, `NewsAPI` / Google News RSS

---

## 📂 Project Structure

```text
MarketWise/
├── MarketWise Backend/        # Python Flask Application
│   ├── app.py                 # Main Flask Server
│   ├── requirements.txt       # Backend Dependencies
│   └── ...                    # ML Models & Utilities
└── MarketWise Frontend/       # User Interface
    ├── index.html             # Landing Page
    ├── home.html              # Main Dashboard
    ├── predict.html           # ML Prediction Interface
    └── whatif.html            # What-If Analysis Tool
```

---

## 🧪 Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/LaveenChordia/MarketWisee.git
cd MarketWisee
```

### 2️⃣ Setup the Backend (Flask + ML)
Open a terminal and navigate to the backend directory:
```bash
cd "MarketWise Backend"

# Create a virtual environment (Recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the Flask server (runs on port 5000 by default)
python app.py
```
> **Note:** The first time you start the backend, it will download the FinBERT model (~400MB) which might take a few minutes depending on your internet connection.

### 3️⃣ Setup the Frontend
Open a new terminal window/tab and navigate to the frontend directory:
```bash
cd "MarketWise Frontend"

# Start a simple HTTP server (runs on port 8000 by default)
python -m http.server 8000
```

### 4️⃣ Access the Application
Open your web browser and visit:
👉 **[http://localhost:8000/landing.html](http://localhost:8000/landing.html)**

---

## 📈 Usage Guide

1. **Dashboard:** Start at the Home Dashboard to get an overview of the current market scenario, active stocks, and overall sentiment.
2. **Predictive Analysis:** Navigate to the Predictions page. Input a stock ticker (e.g., `RELIANCE.NS`) to run the machine learning model and view the forecasted price direction.
3. **What-If Simulations:** Use the "What-If" tool to simulate how certain external factors (like an interest rate hike or a sudden market crash) might affect your selected stock's sentiment and price.

---

<div align="center">
  <i>Developed with ❤️ for intelligent trading and analysis.</i>
</div>
