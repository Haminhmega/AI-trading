import streamlit as st
import yfinance as yf
import pandas as pd
import time
from datetime import datetime
import pytz
from sklearn.ensemble import GradientBoostingClassifier
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import finnhub

# --- SETUP ---
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

# --- CONFIGURATION ---
# PASTE YOUR KEY HERE
finnhub_client = finnhub.Client(api_key="FINNHUB_KEY")

# --- SESSION STATE (The Bot's Memory) ---
# We use this to remember Money/Shares even when the page refreshes
if 'balance' not in st.session_state:
    st.session_state.balance = 10000.0  # Start with $10k
if 'shares_held' not in st.session_state:
    st.session_state.shares_held = 0
if 'trade_log' not in st.session_state:
    st.session_state.trade_log = pd.DataFrame(columns=['Timestamp', 'Ticker', 'Action', 'Price', 'Shares', 'Value', 'Balance'])
if 'last_run' not in st.session_state:
    st.session_state.last_run = None

# --- FUNCTIONS ---

def get_live_price(ticker):
    """Get the absolute latest price"""
    data = yf.download(ticker, period="1d", interval="1m", progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    if len(data) > 0:
        return data['Close'].iloc[-1]
    return None

def get_news_sentiment(ticker_symbol):
    try:
        today = pd.Timestamp.now().strftime('%Y-%m-%d')
        three_days_ago = (pd.Timestamp.now() - pd.Timedelta(days=3)).strftime('%Y-%m-%d')
        news_list = finnhub_client.company_news(ticker_symbol, _from=three_days_ago, to=today)
        
        if not news_list: return 0
            
        analyzer = SentimentIntensityAnalyzer()
        scores = []
        for article in news_list[:5]:
            headline = article.get('headline', '')
            summary = article.get('summary', '')
            full_text = f"{headline}. {summary}"
            if len(full_text) < 5: continue
            score = analyzer.polarity_scores(full_text)['compound']
            scores.append(score)
            
        if scores:
            return sum(scores) / len(scores)
        return 0
    except:
        return 0

def train_brain(ticker):
    """
    Retrains the AI model on the latest available history.
    """
    # Download 2 years of history for training
    df = yf.download(ticker, period="2y", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    # Feature Engineering
    df['SMA200'] = df['Close'].rolling(window=200).mean()
    df['SMA50'] = df['Close'].rolling(window=50).mean()
    df['Returns'] = df['Close'].pct_change()
    df['Vol_Change'] = df['Volume'].pct_change()
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    df.dropna(inplace=True)
    
    # Target: Did price go up next day?
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    features = ['Returns', 'Vol_Change', 'RSI']
    
    # Train Model
    model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
    model.fit(df[features], df['Target'])
    
    # Get current trend status for Safety Guards
    current_price = df['Close'].iloc[-1]
    sma_50 = df['SMA50'].iloc[-1]
    is_safe = current_price > sma_50
    
    return model, is_safe, df.iloc[[-1]][features]

def execute_trade(action, ticker, price):
    """
    Updates the wallet (Session State) and logs the trade.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    if action == "BUY":
        # Buy max shares
        shares_to_buy = int(st.session_state.balance // price)
        if shares_to_buy > 0:
            cost = shares_to_buy * price
            st.session_state.balance -= cost
            st.session_state.shares_held += shares_to_buy
            
            # Log it
            new_trade = pd.DataFrame([{
                'Timestamp': timestamp, 'Ticker': ticker, 'Action': 'BUY', 
                'Price': f"${price:.2f}", 'Shares': shares_to_buy, 
                'Value': f"${cost:.2f}", 'Balance': f"${st.session_state.balance:.2f}"
            }])
            st.session_state.trade_log = pd.concat([new_trade, st.session_state.trade_log], ignore_index=True)
            return f"✅ BOUGHT {shares_to_buy} shares at ${price:.2f}"
    
    elif action == "SELL":
        # Sell all shares
        if st.session_state.shares_held > 0:
            revenue = st.session_state.shares_held * price
            st.session_state.balance += revenue
            shares_sold = st.session_state.shares_held
            st.session_state.shares_held = 0
            
            # Log it
            new_trade = pd.DataFrame([{
                'Timestamp': timestamp, 'Ticker': ticker, 'Action': 'SELL', 
                'Price': f"${price:.2f}", 'Shares': shares_sold, 
                'Value': f"${revenue:.2f}", 'Balance': f"${st.session_state.balance:.2f}"
            }])
            st.session_state.trade_log = pd.concat([new_trade, st.session_state.trade_log], ignore_index=True)
            return f"🔻 SOLD {shares_sold} shares at ${price:.2f}"
            
    return "No Trade Executed"

# --- UI LAYOUT ---
st.set_page_config(page_title="Live Trading Bot", layout="wide")
st.title("🔴 Live AI Trading Terminal")

# Sidebar Controls
with st.sidebar:
    st.header("Control Panel")
    ticker = st.text_input("Ticker", "NVDA").upper()
    auto_refresh = st.checkbox("Enable Auto-Trading (60s Loop)", value=False)
    
    if st.button("Reset Wallet"):
        st.session_state.balance = 10000.0
        st.session_state.shares_held = 0
        st.session_state.trade_log = pd.DataFrame(columns=['Timestamp', 'Ticker', 'Action', 'Price', 'Shares', 'Value', 'Balance'])
        st.rerun()

# Main Dashboard
col1, col2, col3 = st.columns(3)

# 1. Fetch Data
with st.spinner("Connecting to Market Feed..."):
    current_price = get_live_price(ticker)
    
if current_price:
    # Calculate Portfolio Value
    equity_value = st.session_state.shares_held * current_price
    total_portfolio = st.session_state.balance + equity_value
    
    # 2. Display Big Metrics
    col1.metric("Current Price", f"${current_price:.2f}")
    col2.metric("Cash Balance", f"${st.session_state.balance:,.2f}")
    col3.metric("Total Portfolio Value", f"${total_portfolio:,.2f}", 
                delta=f"{total_portfolio - 10000:.2f}")

    st.divider()

    # 3. AI Brain Logic
    model, is_trend_safe, features = train_brain(ticker)
    sentiment = get_news_sentiment(ticker)
    
    prediction = model.predict(features)[0]
    confidence = model.predict_proba(features)[0][1]
    
    # Decision Logic
    decision = "HOLD"
    reason = "Waiting..."
    
    # Rule 1: Crash Protection
    if not is_trend_safe:
        decision = "SELL"
        reason = "⚠️ Unsafe Trend (Price < 50 SMA)"
    # Rule 2: AI Buy Signal
    elif prediction == 1 and sentiment > -0.05:
        decision = "BUY" if st.session_state.shares_held == 0 else "HOLD"
        reason = f"AI Bullish ({confidence*100:.0f}%) + News OK"
    # Rule 3: AI Sell Signal
    elif prediction == 0:
        decision = "SELL" if st.session_state.shares_held > 0 else "HOLD"
        reason = f"AI Bearish ({confidence*100:.0f}%)"

    # Display Brain Status
    b1, b2, b3 = st.columns(3)
    b1.info(f"**AI Decision:** {decision}")
    b2.info(f"**Reason:** {reason}")
    b3.info(f"**News Score:** {sentiment:.2f}")
    
    # 4. Execute Trade (Only if Auto-Trading is ON)
    if auto_refresh:
        # Simple timer to avoid trading every single second
        # In a real app, you'd check time.time()
        msg = execute_trade(decision, ticker, current_price)
        if "BOUGHT" in msg or "SOLD" in msg:
            st.toast(msg)
            
        # Countdown bar
        st.write("Next market check in 60 seconds...")
        time.sleep(60) # Wait 1 minute
        st.rerun() # Refresh the page

    # 5. Trade Log
    st.subheader("📜 Live Trade Ledger")
    st.dataframe(st.session_state.trade_log, use_container_width=True)

else:
    st.error("Market data unavailable. Is the market open?")