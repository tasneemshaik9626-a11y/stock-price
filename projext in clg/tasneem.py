import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Stock Price Analysis & ML App",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Stock Price Detection & Machine Learning App")
st.write("An end-to-end stock prediction application powered by Streamlit and Machine Learning.")

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("⚙️ App Controls")
uploaded_file = st.sidebar.file_uploader("1. Upload Stock CSV Dataset", type=["csv"])

st.sidebar.subheader("2. Model Settings")
test_percent = st.sidebar.slider("Test Dataset Size (%)", min_value=10, max_value=40, value=20, step=5)
n_trees = st.sidebar.slider("Random Forest Estimators", min_value=10, max_value=200, value=100, step=10)

# ---------------------------------------------------------
# Data Cleaning & Ingestion Helper Function
# ---------------------------------------------------------
def process_data(file):
    df_raw = pd.read_csv(file)
    
    # Remove rows where date is missing or contains header duplicates
    df_clean = df_raw.dropna(subset=['date']).copy()
    
    # Force numeric conversion for price and volume features
    numeric_cols = ['open', 'high', 'low', 'close', 'adj_close', 'volume']
    for col in numeric_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            
    df_clean = df_clean.dropna().reset_index(drop=True)
    
    # Robust date parsing: Handles mixed timezones safely across various datasets
    df_clean['date'] = pd.to_datetime(df_clean['date'], utc=True, errors='coerce').dt.tz_localize(None)
    
    df_clean = df_clean.dropna(subset=['date']).sort_values(by='date').reset_index(drop=True)
    
    return df_clean

# Guard clause: Stop execution until a CSV file is uploaded
if uploaded_file is None:
    st.info("👈 Please upload your stock CSV dataset from the sidebar to launch the application.")
    st.stop()

# Load cleaned dataset safely
df = process_data(uploaded_file)

# ---------------------------------------------------------
# Application Workflow Tabs
# ---------------------------------------------------------
tab_data, tab_eda, tab_train, tab_predict = st.tabs([
    "📥 1. Data Updates & Cleaning",
    "📊 2. Exploratory Data Analysis (EDA)",
    "🤖 3. Model Training",
    "🔮 4. Prediction & Forecasting"
])

# =========================================================
# STEP 1: DATA UPDATES & CLEANING
# =========================================================
with tab_data:
    st.header("Step 1: Data Ingestion & Updates")
    st.markdown("Raw data cleaned, numeric data types formatted, and chronologically ordered.")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Start Date", df['date'].min().strftime('%Y-%m-%d'))
    col3.metric("End Date", df['date'].max().strftime('%Y-%m-%d'))
    
    st.subheader("Cleaned Dataset Preview")
    st.dataframe(df.head(15), use_container_width=True)
    
    st.subheader("Data Info & Types")
    st.dataframe(pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": [str(dtype) for dtype in df.dtypes],
        "Non-Null Count": df.notnull().sum().values
    }), use_container_width=True)

# =========================================================
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# =========================================================
with tab_eda:
    st.header("Step 2: Exploratory Data Analysis (EDA)")
    
    st.subheader("Statistical Summary")
    st.dataframe(df.describe().T, use_container_width=True)
    
    st.subheader("Stock Price Trends")
    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=df['date'], y=df['close'], mode='lines', name='Close Price', line=dict(color='#1f77b4')))
    # FIX: opacity moved outside line=dict(...)
    fig_line.add_trace(go.Scatter(x=df['date'], y=df['open'], mode='lines', name='Open Price', line=dict(color='#2ca02c'), opacity=0.5))
    fig_line.update_layout(title="Historical Open vs Close Prices", xaxis_title="Date", yaxis_title="Price ($)", hovermode="x unified")
    st.plotly_chart(fig_line, use_container_width=True)
    
    st.subheader("Volume & Volatility Analysis")
    col_e1, col_e2 = st.columns(2)
    
    with col_e1:
        fig_vol = px.bar(df, x='date', y='volume', title="Trading Volume Over Time")
        st.plotly_chart(fig_vol, use_container_width=True)
        
    with col_e2:
        df_corr = df[['open', 'high', 'low', 'close', 'adj_close', 'volume']].corr()
        fig_heatmap = px.imshow(df_corr, text_auto=True, title="Feature Correlation Heatmap", color_continuous_scale="Viridis")
        st.plotly_chart(fig_heatmap, use_container_width=True)

# =========================================================
# STEP 3: MODEL TRAINING
# =========================================================
with tab_train:
    st.header("Step 3: Feature Engineering & Model Training")
    
    # Feature Engineering
    df['SMA_5'] = df['close'].rolling(window=5).mean()
    df['SMA_20'] = df['close'].rolling(window=20).mean()
    df['Lag_1'] = df['close'].shift(1)
    df['Lag_2'] = df['close'].shift(2)
    df['Target'] = df['close'].shift(-1)  # Target: Next day's close price
    
    df_ml = df.dropna().copy()
    
    feature_cols = ['open', 'high', 'low', 'close', 'volume', 'SMA_5', 'SMA_20', 'Lag_1', 'Lag_2']
    X = df_ml[feature_cols]
    y = df_ml['Target']
    
    # Time-series aware chronological split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=(test_percent / 100.0), shuffle=False)
    
    st.write(f"**Training Set Size:** `{len(X_train)}` samples | **Test Set Size:** `{len(X_test)}` samples")
    
    # Train Model
    rf_model = RandomForestRegressor(n_estimators=n_trees, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)
        
    # Performance Evaluation
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    st.subheader("Model Performance Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Root Mean Squared Error (RMSE)", f"${rmse:.4f}")
    m2.metric("Mean Absolute Error (MAE)", f"${mae:.4f}")
    m3.metric("R² Score Accuracy", f"{r2 * 100:.2f}%")
    
    st.subheader("Actual vs Predicted Prices (Test Set)")
    test_dates = df_ml.loc[X_test.index, 'date']
    fig_eval = go.Figure()
    fig_eval.add_trace(go.Scatter(x=test_dates, y=y_test, mode='lines', name='Actual Price', line=dict(color='green')))
    fig_eval.add_trace(go.Scatter(x=test_dates, y=y_pred, mode='lines', name='Predicted Price', line=dict(color='red', dash='dash')))
    fig_eval.update_layout(title="Actual vs Predicted Closing Prices", xaxis_title="Date", yaxis_title="Price ($)", hovermode="x unified")
    st.plotly_chart(fig_eval, use_container_width=True)

# =========================================================
# STEP 4: PREDICTION & FORECASTING
# =========================================================
with tab_predict:
    st.header("Step 4: Stock Price Prediction")
    
    # Next Day Automated Prediction
    latest_row = X.iloc[[-1]]
    next_day_price = rf_model.predict(latest_row)[0]
    current_price = df_ml['close'].iloc[-1]
    delta_price = next_day_price - current_price
    
    st.subheader("🔮 Next Trading Day Automated Forecast")
    c1, c2 = st.columns(2)
    c1.metric("Latest Recorded Close Price", f"${current_price:.2f}")
    c2.metric("Predicted Next Day Close Price", f"${next_day_price:.2f}", delta=f"${delta_price:+.2f}")
    
    st.markdown("---")
    
    # Interactive Custom Scenario Predictor
    st.subheader("🎛️ Custom Scenario Predictor")
    st.write("Modify stock metrics below to generate custom price predictions:")
    
    col_i1, col_i2, col_i3 = st.columns(3)
    custom_open = col_i1.number_input("Open Price ($)", value=float(df_ml['open'].iloc[-1]))
    custom_high = col_i2.number_input("High Price ($)", value=float(df_ml['high'].iloc[-1]))
    custom_low = col_i3.number_input("Low Price ($)", value=float(df_ml['low'].iloc[-1]))
    
    col_i4, col_i5 = st.columns(2)
    custom_close = col_i4.number_input("Current Close Price ($)", value=float(df_ml['close'].iloc[-1]))
    custom_volume = col_i5.number_input("Volume", value=float(df_ml['volume'].iloc[-1]))
    
    # Extract recent calculated values for indicators
    custom_sma5 = float(df_ml['SMA_5'].iloc[-1])
    custom_sma20 = float(df_ml['SMA_20'].iloc[-1])
    custom_lag1 = float(df_ml['Lag_1'].iloc[-1])
    custom_lag2 = float(df_ml['Lag_2'].iloc[-1])
    
    custom_input = pd.DataFrame([[
        custom_open, custom_high, custom_low, custom_close, custom_volume,
        custom_sma5, custom_sma20, custom_lag1, custom_lag2
    ]], columns=feature_cols)
    
    if st.button("Predict Stock Price"):
        custom_pred = rf_model.predict(custom_input)[0]
        st.success(f"**Predicted Closing Price:** `${custom_pred:.2f}`")