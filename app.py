from pathlib import Path
import logging
import warnings

import pandas as pd
import numpy as np
from flask import Flask, jsonify, request, send_file
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - optional runtime dependency
    yf = None

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LOCAL_CSV = BASE_DIR / "HFLI RE.csv"
LOCAL_SYMBOL_DATASETS = {
    "NABIL": BASE_DIR / "nepsealpha_export_price_NABIL_2024-02-13_2026-08-02_unadjusted.csv",
}


def normalize_symbol(symbol):
    return (symbol or "HFIN").strip().upper()


def get_local_csv_path(symbol):
    requested_symbol = normalize_symbol(symbol)
    return LOCAL_SYMBOL_DATASETS.get(requested_symbol, DEFAULT_LOCAL_CSV)


def load_csv_history(symbol):
    requested_symbol = normalize_symbol(symbol)
    file_path = get_local_csv_path(requested_symbol)
    df = pd.read_csv(file_path)

    df["Symbol"] = df["Symbol"].astype(str).str.upper()

    if requested_symbol in df["Symbol"].values:
        df = df[df["Symbol"] == requested_symbol].copy()
    elif "HFIN" in df["Symbol"].values:
        df = df[df["Symbol"] == "HFIN"].copy()
    else:
        df = df.head(0).copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    df["Percent Change"] = (
        df["Percent Change"].astype(str).str.replace("%", "").astype(float)
    )
    df["Volume"] = df["Volume"].astype(str).str.replace(",", "").astype(float)
    df["Turn Over"] = df["Turn Over"].astype(str).str.replace(",", "").astype(float)

    return df.dropna().reset_index(drop=True), requested_symbol


def load_yfinance_history(symbol):
    if yf is None:
        return None

    requested_symbol = normalize_symbol(symbol)
    ticker = requested_symbol if requested_symbol.endswith(".NS") or requested_symbol.endswith(".NSE") else requested_symbol

    yfinance_logger = logging.getLogger("yfinance")
    yfinance_logger.setLevel(logging.ERROR)
    yfinance_logger.propagate = False

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            history = yf.download(
                ticker,
                period="2y",
                interval="1d",
                progress=False,
                auto_adjust=False,
                threads=False,
            )
    except Exception:
        return None

    if history is None or history.empty:
        return None

    df = history.reset_index().copy()
    if isinstance(df.columns, pd.MultiIndex):
        normalized_columns = []
        for col in df.columns:
            if isinstance(col, tuple):
                first_value = str(col[0]).strip() if len(col) > 0 else ""
                second_value = str(col[1]).strip() if len(col) > 1 else ""
                if first_value and first_value != "":
                    normalized_columns.append(first_value)
                elif second_value:
                    normalized_columns.append(second_value)
                else:
                    normalized_columns.append("Date")
            else:
                normalized_columns.append(str(col))
        df.columns = normalized_columns

    if "Date" not in df.columns and df.index.name:
        df = df.rename(columns={df.index.name: "Date"})

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])

    required_columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        return None

    df = df[required_columns].dropna().sort_values("Date").reset_index(drop=True)
    if len(df) < 30:
        return None

    return df, requested_symbol


def build_prediction_payload(df, requested_symbol):
    close = df[["Close"]].copy()
    train_size = int(len(close) * 0.80)
    train = close[:train_size]
    test = close[train_size:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)

    look_back = 10

    def create_dataset(dataset, look_back):
        X, Y = [], []
        for i in range(look_back, len(dataset)):
            X.append(dataset[i - look_back:i])
            Y.append(dataset[i])
        return np.array(X), np.array(Y)

    x_train, y_train = create_dataset(train_scaled, look_back)
    combined = np.concatenate((train_scaled[-look_back:], test_scaled))
    x_test, y_test = create_dataset(combined, look_back)

    model = LinearRegression()
    model.fit(x_train.reshape(x_train.shape[0], -1), y_train.reshape(-1))

    predicted_scaled = model.predict(x_test.reshape(x_test.shape[0], -1)).reshape(-1, 1)
    predicted = scaler.inverse_transform(predicted_scaled).reshape(-1)
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(-1)

    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    r2 = float(r2_score(actual, predicted))

    last_sequence = close.tail(look_back)
    last_sequence = scaler.transform(last_sequence)

    future_predictions = []
    current_sequence = last_sequence.reshape(1, -1)
    for _ in range(5):
        prediction = model.predict(current_sequence)
        future_predictions.append(float(prediction[0]))
        current_sequence = np.array([np.append(current_sequence[0][1:], prediction[0])])

    future_predictions = np.array(future_predictions).reshape(-1, 1)
    future_predictions = scaler.inverse_transform(future_predictions).reshape(-1)

    future_dates = pd.date_range(
        start=df["Date"].iloc[-1] + pd.Timedelta(days=1),
        periods=5,
        freq="D",
    )

    forecast = pd.DataFrame(
        {
            "Date": future_dates,
            "Predicted Close": future_predictions,
        }
    )

    today_close = float(df["Close"].iloc[-1])
    recommendations = []
    for _, row in forecast.iterrows():
        predicted_price = float(row["Predicted Close"])
        change_percent = ((predicted_price - today_close) / today_close) * 100
        if change_percent >= 2:
            signal = "BUY"
        elif change_percent <= -2:
            signal = "SELL"
        else:
            signal = "HOLD"
        confidence = min(99, max(60, 100 - abs(change_percent) * 5))
        recommendations.append(
            {
                "Date": row["Date"].strftime("%Y-%m-%d"),
                "Current Close": round(today_close, 2),
                "Predicted Close": round(predicted_price, 2),
                "Change": round(change_percent, 2),
                "Recommendation": signal,
                "Confidence": str(round(confidence)) + "%",
            }
        )

    future_avg = forecast["Predicted Close"].mean()
    difference = ((future_avg - today_close) / today_close) * 100
    if difference > 2:
        trend = "Bullish 📈"
    elif difference < -2:
        trend = "Bearish 📉"
    else:
        trend = "Sideways ➖"

    return {
        "symbol": requested_symbol,
        "candlestick": [
            {
                "Date": row["Date"].strftime("%Y-%m-%d"),
                "Open": float(row["Open"]),
                "High": float(row["High"]),
                "Low": float(row["Low"]),
                "Close": float(row["Close"]),
            }
            for _, row in df.iterrows()
        ],
        "closing": [
            {
                "Date": row["Date"].strftime("%Y-%m-%d"),
                "Close": float(row["Close"]),
            }
            for _, row in df.iterrows()
        ],
        "actual_predicted": {
            "actual": [round(float(v), 2) for v in actual],
            "predicted": [round(float(v), 2) for v in predicted],
        },
        "forecast": [
            {
                "Date": row["Date"].strftime("%Y-%m-%d"),
                "Predicted Close": round(float(row["Predicted Close"]), 2),
            }
            for _, row in forecast.iterrows()
        ],
        "recommendations": recommendations,
        "metrics": {
            "rmse": round(rmse, 2),
            "mae": round(mae, 2),
            "r2": round(r2, 4),
            "trend": trend,
            "today_close": round(today_close, 2),
        },
    }


def get_local_csv_symbols():
    symbols = set()

    datasets = [DEFAULT_LOCAL_CSV]
    datasets.extend(LOCAL_SYMBOL_DATASETS.values())

    for file_path in datasets:
        if not file_path.exists():
            continue
        df = pd.read_csv(file_path)
        if "Symbol" not in df.columns:
            continue
        symbols.update(df["Symbol"].astype(str).str.upper().dropna().unique())

    return symbols


def load_prediction_data(stock_symbol="HFIN"):
    requested_symbol = normalize_symbol(stock_symbol)
    local_symbols = get_local_csv_symbols()

    if requested_symbol in local_symbols:
        csv_history, _ = load_csv_history(requested_symbol)
        payload = build_prediction_payload(csv_history, requested_symbol)
        payload["source"] = "csv_fallback"
        payload["source_label"] = f"CSV fallback data ({get_local_csv_path(requested_symbol).name})"
        return payload

    live_history = load_yfinance_history(requested_symbol)
    if live_history is not None:
        df, live_symbol = live_history
        payload = build_prediction_payload(df, live_symbol)
        payload["source"] = "yfinance"
        payload["source_label"] = "Live yfinance data"
        return payload

    csv_history, _ = load_csv_history(requested_symbol)
    payload = build_prediction_payload(csv_history, requested_symbol)
    payload["source"] = "csv_fallback"
    payload["source_label"] = f"CSV fallback data ({get_local_csv_path(requested_symbol).name})"
    return payload


@app.route("/")
def index():
    return send_file(BASE_DIR / "search.html")


@app.route("/dashboard")
def dashboard():
    return send_file(BASE_DIR / "dashboard.html")


@app.route("/api/predict")
def predict():
    symbol = request.args.get("stock", "HFIN")
    return jsonify(load_prediction_data(symbol))


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
