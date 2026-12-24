import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Website Traffic Forecasting",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AI-Based Website Traffic Forecasting")
st.caption("ARIMA • SARIMA • LSTM • Hybrid ARIMA + LSTM")

BASE_DIR = Path(__file__).parent

@st.cache_data
def load_data():
    traffic_path = BASE_DIR / "dashboard_traffic.csv"
    forecast_path = BASE_DIR / "hybrid_forecast.csv"
    comparison_path = BASE_DIR / "model_comparison.csv"

    missing = [
        p.name for p in [traffic_path, forecast_path, comparison_path]
        if not p.exists()
    ]
    if missing:
        return None, None, None, missing

    traffic = pd.read_csv(traffic_path, parse_dates=["Date"])
    forecast = pd.read_csv(forecast_path, parse_dates=["Date"])
    comparison = pd.read_csv(comparison_path)
    return traffic, forecast, comparison, []

traffic, forecast, comparison, missing_files = load_data()

if missing_files:
    st.warning("Dashboard data files are missing: " + ", ".join(missing_files))
    st.markdown(
        """
        **Notebook में पहले export cell चलाएँ**, ताकि ये तीन CSV files इसी
        folder में बन जाएँ:
        - `dashboard_traffic.csv`
        - `hybrid_forecast.csv`
        - `model_comparison.csv`
        """
    )
    st.stop()

traffic["Sessions"] = pd.to_numeric(traffic["Sessions"], errors="coerce")
forecast["Predicted Sessions"] = pd.to_numeric(
    forecast["Predicted Sessions"], errors="coerce"
)
comparison["MAE"] = pd.to_numeric(comparison["MAE"], errors="coerce")

traffic = traffic.dropna(subset=["Date", "Sessions"])
forecast = forecast.dropna(subset=["Date", "Predicted Sessions"])
comparison = comparison.dropna(subset=["Model", "MAE"])

st.sidebar.header("Dashboard Filters")
days_to_show = st.sidebar.slider(
    "Historical days to display",
    min_value=30,
    max_value=min(365, len(traffic)),
    value=min(90, len(traffic))
)

latest_sessions = float(traffic["Sessions"].iloc[-1])
average_sessions = float(traffic["Sessions"].mean())
peak_sessions = float(traffic["Sessions"].max())

c1, c2, c3 = st.columns(3)
c1.metric("Latest Recorded Sessions", f"{latest_sessions:,.0f}")
c2.metric("Average Daily Sessions", f"{average_sessions:,.0f}")
c3.metric("Highest Recorded Sessions", f"{peak_sessions:,.0f}")

st.subheader("Historical Website Traffic")
history_view = traffic.tail(days_to_show)
fig_history = px.line(
    history_view,
    x="Date",
    y="Sessions",
    title=f"Website Sessions — Last {days_to_show} Days"
)
fig_history.update_layout(xaxis_title="Date", yaxis_title="Sessions")
st.plotly_chart(fig_history, use_container_width=True)

st.subheader("Model Accuracy Comparison")
st.caption("Lower MAE indicates lower average absolute prediction error on the evaluated test set.")
fig_mae = px.bar(
    comparison.sort_values("MAE"),
    x="Model",
    y="MAE",
    title="MAE Comparison of Forecasting Models",
    text_auto=".2f"
)
fig_mae.update_layout(xaxis_title="Model", yaxis_title="MAE")
st.plotly_chart(fig_mae, use_container_width=True)

st.subheader("Next 30 Days — Hybrid Forecast")
fig_forecast = px.line(
    forecast,
    x="Date",
    y="Predicted Sessions",
    markers=True,
    title="Hybrid ARIMA + LSTM Forecast"
)
fig_forecast.update_layout(xaxis_title="Date", yaxis_title="Predicted Sessions")
st.plotly_chart(fig_forecast, use_container_width=True)

st.dataframe(forecast, use_container_width=True, hide_index=True)

csv_bytes = forecast.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download 30-Day Forecast CSV",
    data=csv_bytes,
    file_name="hybrid_30_day_forecast.csv",
    mime="text/csv"
)

st.info(
    "Project note: If the dataset used for this project is synthetic/practice data, "
    "describe it as a synthetic educational dataset in the report. "
    "A Sessions-only forecast does not directly measure server overload; "
    "CPU, RAM, response time, and requests-per-second data are needed for that."
)

with st.expander("About the models"):
    st.write(
        "ARIMA models time-series trends; SARIMA additionally models seasonality; "
        "LSTM learns patterns from sequences; the experimental hybrid combines "
        "an ARIMA forecast with an LSTM-based residual forecast."
    )
