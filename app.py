import streamlit as st
import pandas as pd
import yfinance as yf
from ta.volatility import BollingerBands
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator
import datetime
from datetime import date
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- Page Configuration ---
st.set_page_config(
    page_title="Financial Forecast Hub",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Load CSS ---
def local_css(file_name: str) -> None:
    """Load local CSS file into the Streamlit app."""
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.error(
            f"Error: Could not find the CSS file at '{file_name}'. "
            "Please ensure the file exists and the path is correct."
        )
    except Exception as e:
        st.error(f"An error occurred while reading the CSS file: {e}")


local_css("styles.css")  # external CSS for professional styling


# --- Data Fetching Function ---
@st.cache_data
def get_stock_data(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance."""
    try:
        df = yf.download(symbol, start=start, end=end, progress=False)
        if df.empty:
            st.error(f"No data available for {symbol}.")
            return pd.DataFrame()
        return df
    except Exception as e:
        st.error(f"Data retrieval error: {e}")
        return pd.DataFrame()


# --- Initialize Session State ---
if "stock_data" not in st.session_state:
    st.session_state["stock_data"] = pd.DataFrame()


# --- Sidebar Configuration ---
with st.sidebar:
    st.title("Data & Settings")

    stock_symbol = st.text_input("Enter Stock Symbol", value="AAPL").upper()

    data_history = st.number_input(
        "Data Duration (Days)", value=3000, min_value=100, step=50
    )
    today = datetime.date.today()
    default_start = today - datetime.timedelta(days=data_history)

    start_date = st.date_input("Start Date", value=default_start, max_value=today)
    end_date = st.date_input("End Date", value=today, max_value=today)

    if st.button("Retrieve Data"):
        if start_date < end_date:
            with st.spinner(f"Fetching {stock_symbol} data..."):
                stock_data = get_stock_data(
                    symbol=stock_symbol, start=start_date, end=end_date
                )
                if not stock_data.empty:
                    st.session_state["stock_data"] = stock_data
                    st.session_state["stock_symbol"] = stock_symbol
                    st.success(f"Data loaded for {stock_symbol}!")
                else:
                    st.error("Could not retrieve data. Check the symbol and date range.")
        else:
            st.error("Start date must precede end date.")


# --- Helper: Get Current Data ---
stock_data: pd.DataFrame = st.session_state.get("stock_data", pd.DataFrame())
current_symbol: str = st.session_state.get("stock_symbol", "N/A")


# --- Main App Layout ---
def main():
    st.title("Stock Price Analysis & Forecasting Hub")
    st.caption("Explore historical stock data, technical indicators and machine learning forecasts.")

    if not stock_data.empty:
        # Small context line
        st.markdown(
            f"**Symbol:** `{current_symbol}`  |  "
            f"**Period:** {stock_data.index.min().date()} → {stock_data.index.max().date()}"
        )

        # Tabs for sections
        overview_tab, tech_tab, forecast_tab = st.tabs(
            ["Overview", "Technicals", "Forecasting"]
        )

        with overview_tab:
            display_overview(stock_data, current_symbol)

        with tech_tab:
            analyze_technicals(stock_data)

        with forecast_tab:
            make_predictions(stock_data)
    else:
        st.info("Use the sidebar to load stock data to begin.")


# --- Overview Section ---
def display_overview(data, symbol):
    st.header("Stock Data Insights")

    # --- KPI Metrics ---
    if "Close" in data.columns and "Volume" in data.columns and len(data) >= 2:
        latest_close = data["Close"].iloc[-1]
        if isinstance(latest_close, pd.Series):
            latest_close = latest_close.iloc[0]
        latest_close = float(latest_close)

        prev_close = data["Close"].iloc[-2]
        if isinstance(prev_close, pd.Series):
            prev_close = prev_close.iloc[0]
        prev_close = float(prev_close)

        pct_change = ((latest_close - prev_close) / prev_close) * 100
        avg_volume = int(data["Volume"].mean())

        col1, col2, col3 = st.columns(3)
        col1.metric("Last Close", f"{latest_close:,.2f}")
        col2.metric("Daily Change (%)", f"{pct_change:,.2f}%")
        col3.metric("Avg Volume", f"{avg_volume:,}")
    else:
        st.warning("Not enough data for metrics.")



    # --- Descriptive Stats ---
    st.subheader("Statistical Summary")
    try:
        styled_desc = data.describe().T.style.background_gradient(cmap="viridis")
        st.dataframe(styled_desc, use_container_width=True)
    except Exception as e:
        st.error(f"Error applying styles: {e}. Showing basic summary instead.")
        st.dataframe(data.describe().T, use_container_width=True)

     # --- Candlestick Chart (handles MultiIndex columns) ---
    st.subheader(f"Candlestick Chart for {symbol}")

    ohlc_names = ["Open", "High", "Low", "Close"]

    if isinstance(data.columns, pd.MultiIndex):
        # first level has price names (Open/High/Low/Close)
        level0 = data.columns.get_level_values(0)
        has_ohlc = all(name in level0 for name in ohlc_names)

        if has_ohlc:
            open_ser  = data["Open"].iloc[:, 0]
            high_ser  = data["High"].iloc[:, 0]
            low_ser   = data["Low"].iloc[:, 0]
            close_ser = data["Close"].iloc[:, 0]
        else:
            has_ohlc = False
    else:
        has_ohlc = all(name in data.columns for name in ohlc_names)
        if has_ohlc:
            open_ser  = data["Open"]
            high_ser  = data["High"]
            low_ser   = data["Low"]
            close_ser = data["Close"]

    if has_ohlc:
        fig_candle = go.Figure(
            data=[
                go.Candlestick(
                    x=data.index,
                    open=open_ser,
                    high=high_ser,
                    low=low_ser,
                    close=close_ser,
                    name="Price",
                )
            ]
        )
        fig_candle.update_layout(
            xaxis_title="Date",
            yaxis_title="Price",
            template="plotly_white",
        )
        st.plotly_chart(fig_candle, use_container_width=True)
    else:
        st.warning("OHLC columns missing; candlestick chart cannot be rendered.")


    # --- Download Button ---
    st.subheader("Download Data")
    csv_data = data.to_csv().encode("utf-8")
    st.download_button(
        label="⬇️ Download CSV",
        data=csv_data,
        file_name=f"{symbol}_data.csv",
        mime="text/csv",
    )


# --- Technical Analysis Section ---
def analyze_technicals(data: pd.DataFrame) -> None:
    st.header("Analysis Tools")

    if "Close" not in data.columns:
        st.error("Close price column missing. Unable to compute indicators.")
        return

    tech_indicator = st.selectbox(
        "Select Indicator", ["SMA", "EMA", "RSI", "MACD", "Bollinger Bands"]
    )

    try:
        close_prices = data["Close"].squeeze()

        if tech_indicator == "SMA":
            sma = SMAIndicator(close_prices, window=20).sma_indicator()
            display_technical_chart(data.index, sma, "Simple Moving Average (SMA)")

        elif tech_indicator == "EMA":
            ema = EMAIndicator(close_prices, window=20).ema_indicator()
            display_technical_chart(data.index, ema, "Exponential Moving Average (EMA)")

        elif tech_indicator == "RSI":
            rsi = RSIIndicator(close_prices).rsi()
            display_technical_chart(
                data.index, rsi, "Relative Strength Index (RSI)", y_range=[0, 100]
            )

        elif tech_indicator == "MACD":
            macd = MACD(close_prices)
            macd_line = macd.macd()
            signal_line = macd.macd_signal()

            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.1,
                subplot_titles=["MACD", "Histogram"],
            )

            fig.add_trace(
                go.Scatter(
                    x=data.index,
                    y=macd_line,
                    mode="lines",
                    name="MACD Line",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=data.index,
                    y=signal_line,
                    mode="lines",
                    name="Signal Line",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Bar(
                    x=data.index,
                    y=macd.macd_diff(),
                    name="MACD Histogram",
                ),
                row=2,
                col=1,
            )

            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Value",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

        elif tech_indicator == "Bollinger Bands":
            bb = BollingerBands(close_prices)
            bb_upper = bb.bollinger_hband()
            bb_lower = bb.bollinger_lband()
            bb_mid = bb.bollinger_mavg()

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(x=data.index, y=bb_upper, mode="lines", name="Upper Band")
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=bb_lower, mode="lines", name="Lower Band")
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=bb_mid, mode="lines", name="Middle Band")
            )
            fig.add_trace(
                go.Scatter(
                    x=data.index, y=close_prices, mode="lines", name="Close Price"
                )
            )

            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Price",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error generating {tech_indicator} chart: {e}")


def display_technical_chart(dates, indicator_values, title: str, y_range=None) -> None:
    fig = go.Figure(
        data=[go.Scatter(x=dates, y=indicator_values, mode="lines", name=title)]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Value",
        template="plotly_white",
    )
    if y_range:
        fig.update_layout(yaxis_range=y_range)
    st.plotly_chart(fig, use_container_width=True)


# --- Prediction Section ---
def make_predictions(data: pd.DataFrame) -> None:
    st.header("Forecast Future Prices")

    if "Close" not in data.columns:
        st.error("Close column missing. Cannot run forecasts.")
        return

    prediction_days = st.number_input(
        "Prediction Horizon (Days)", value=10, min_value=5, max_value=60, step=1
    )
    model_type = st.selectbox(
        "Select Model", ["Linear Regression", "Random Forest", "XGBoost"]
    )

    if st.button("Generate Forecast"):
        with st.spinner("Running model..."):
            try:
                model, future_predictions, metrics, future_dates = train_and_forecast(
                    data, model_type, prediction_days
                )

                st.subheader("Model Evaluation")
                st.write(f"R² Score: {metrics['r2']:.4f}")
                st.write(f"Mean Absolute Error: {metrics['mae']:.4f}")

                st.subheader("Price Forecast")
                forecast_df = pd.DataFrame(
                    {"Date": future_dates, "Predicted Close": future_predictions}
                ).set_index("Date")

                st.dataframe(forecast_df, use_container_width=True)

                # ⚠️ Forecast Plot Removed
                # (no chart will be displayed now)

            except Exception as e:
                st.error(f"Forecasting error: {e}")


def train_and_forecast(data: pd.DataFrame, model_name: str, forecast_days: int):
    """
    Train a next-day regression model on Close price
    then generate multi-day forecasts recursively.
    """

    # prepare dataset
    df = data[["Close"]].copy()
    df["Target"] = df["Close"].shift(-1)  # next-day closing price
    df = df.dropna()

    X = df[["Close"]].values  # 2D array
    y = df["Target"].values   # 1D array

    # split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # choose model
    if model_name == "Linear Regression":
        model = LinearRegression()
    elif model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=200, random_state=42)
    else:
        model = XGBRegressor(
            n_estimators=200,
            objective="reg:squarederror",
            random_state=42,
            verbosity=0
        )

    # train
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # metrics
    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    metrics = {"r2": r2, "mae": mae}

    # ------------------------------------------------------
    #          Recursive Forecast Generation (FIXED)
    # ------------------------------------------------------

    # get last close value safely
    last_close = data["Close"].iloc[-1]

    # if Series (multi-index), extract first value
    if hasattr(last_close, "__iter__") and not isinstance(last_close, (float, int)):
        last_close = last_close.iloc[0]

    last_close = float(last_close)

    future_predictions = []
    current_value = last_close

    for _ in range(forecast_days):
        # model expects 2D shape → [[value]]
        next_pred = model.predict([[current_value]])[0]
        next_pred = float(next_pred)
        future_predictions.append(next_pred)
        current_value = next_pred  # recursive

    # future dates
    last_date = data.index[-1]
    future_dates = [
        last_date + datetime.timedelta(days=i) for i in range(1, forecast_days + 1)
    ]

    # return results
    return model, future_predictions, metrics, future_dates


# --- Run the App ---
if __name__ == "__main__":
    main()
