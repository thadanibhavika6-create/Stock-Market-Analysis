import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

# Page configuration
st.set_page_config(
    page_title="Stock Market Analysis",
    page_icon="📈",
    layout="wide"
)

# Title
st.title("📈 Stock Market Analysis Dashboard")
st.caption("RELIANCE.NS | Simulated Historical Stock Data")
st.warning(
    "Note: This project uses simulated stock market data, "
    "not actual historical Reliance prices."
)

# Sidebar
st.sidebar.header("Project Settings")

TICKER = st.sidebar.selectbox(
    "Select Stock",
    ["RELIANCE.NS"]
)

START_DATE = st.sidebar.date_input(
    "Start Date",
    value=pd.to_datetime("2020-01-01")
)

END_DATE = st.sidebar.date_input(
    "End Date",
    value=pd.to_datetime("2024-12-31")
)

if START_DATE >= END_DATE:
    st.error("End date must be after start date.")
    st.stop()

# Generate simulated data
np.random.seed(42)

dates = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="B"
)

n = len(dates)

if n < 2:
    st.error("Please select a longer date range.")
    st.stop()

returns_sim = np.random.normal(
    loc=0.0005,
    scale=0.018,
    size=n
)

close = 2200 * np.exp(np.cumsum(returns_sim))

open_price = close * (
    1 + np.random.normal(0, 0.004, n)
)

high = np.maximum(open_price, close) * (
    1 + np.abs(np.random.normal(0, 0.006, n))
)

low = np.minimum(open_price, close) * (
    1 - np.abs(np.random.normal(0, 0.006, n))
)

volume = np.random.randint(3000000, 15000000, n)

df = pd.DataFrame({
    "Open": open_price.round(2),
    "High": high.round(2),
    "Low": low.round(2),
    "Close": close.round(2),
    "Volume": volume
}, index=dates)

df.dropna(inplace=True)

# Technical indicators
df["SMA_20"] = df["Close"].rolling(window=20).mean()
df["SMA_50"] = df["Close"].rolling(window=50).mean()
df["EMA_20"] = df["Close"].ewm(
    span=20, adjust=False
).mean()

df["Daily_Return"] = df["Close"].pct_change() * 100

df["Volatility_20"] = (
    df["Daily_Return"].rolling(window=20).std()
)

annualized_vol = (
    np.std(df["Daily_Return"].dropna()) * np.sqrt(252)
)

# KPI metrics
st.subheader("Stock Market Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Latest Closing Price",
    f"₹{df['Close'].iloc[-1]:,.2f}"
)

col2.metric(
    "Highest Price",
    f"₹{df['High'].max():,.2f}"
)

col3.metric(
    "Lowest Price",
    f"₹{df['Low'].min():,.2f}"
)

col4.metric(
    "Annualized Volatility",
    f"{annualized_vol:.2f}%"
)

st.divider()

# Stock price chart
st.subheader("1. Closing Price with Moving Averages")

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(df.index, df["Close"], label="Close Price")
ax.plot(df.index, df["SMA_20"], label="SMA 20")
ax.plot(df.index, df["SMA_50"], label="SMA 50")
ax.plot(df.index, df["EMA_20"], label="EMA 20")

ax.set_xlabel("Date")
ax.set_ylabel("Price (INR)")
ax.legend()

st.pyplot(fig)
plt.close(fig)

# Volume chart
st.subheader("2. Trading Volume")

fig, ax = plt.subplots(figsize=(14, 4))

ax.bar(df.index, df["Volume"], color="slategray")
ax.set_xlabel("Date")
ax.set_ylabel("Volume")

st.pyplot(fig)
plt.close(fig)

# Daily returns distribution
st.subheader("3. Daily Returns Distribution")

fig, ax = plt.subplots(figsize=(10, 4))

sns.histplot(
    df["Daily_Return"].dropna(),
    bins=60,
    kde=True,
    ax=ax
)

ax.set_xlabel("Daily Return (%)")

st.pyplot(fig)
plt.close(fig)

# Correlation heatmap
st.subheader("4. Correlation Analysis")

corr_cols = [
    "Close",
    "Volume",
    "Daily_Return",
    "SMA_20",
    "SMA_50",
    "Volatility_20"
]

fig, ax = plt.subplots(figsize=(9, 6))

sns.heatmap(
    df[corr_cols].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)

st.pyplot(fig)
plt.close(fig)

# Statistical summary
st.subheader("5. Statistical Summary")

st.dataframe(
    df[["Close", "Daily_Return"]].describe(),
    use_container_width=True
)

# Historical data
st.subheader("6. Historical Stock Data")

st.dataframe(
    df,
    use_container_width=True
)

# Download CSV
csv = df.to_csv().encode("utf-8")

st.download_button(
    label="Download Stock Data CSV",
    data=csv,
    file_name="stock_market_analysis.csv",
    mime="text/csv"
)

st.success("Stock Market Analysis Dashboard Loaded Successfully!")