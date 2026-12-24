# AI-Based Website Traffic Forecasting

## Project Overview
This project forecasts website traffic using ARIMA, SARIMA,
LSTM and a Hybrid ARIMA + LSTM approach.

The interactive Streamlit dashboard displays historical
traffic, 30-day predicted sessions and model comparison.

## Objectives
- Analyse historical website traffic.
- Forecast website sessions for the next 30 days.
- Compare forecasting models using MAE.
- Visualize traffic patterns through an interactive dashboard.
- Download forecast results in CSV format.

## Technologies Used
- Python
- Pandas
- NumPy
- Streamlit
- Plotly
- ARIMA
- SARIMA
- LSTM

## Dataset
The project uses a synthetic educational dataset containing
daily website sessions from 2016 to 2025.

## Project Files
- app.py: Streamlit dashboard
- dashboard_traffic.csv: Historical traffic data
- hybrid_forecast.csv: 30-day forecast
- model_comparison.csv: Model evaluation results
- requirements.txt: Dashboard dependencies

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
Session forecasts do not directly measure server overload.
Actual overload detection requires additional server metrics
such as CPU usage, RAM usage and response time.
