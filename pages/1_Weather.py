import pandas as pd
import requests
import streamlit as st

from auth import check_password

if not check_password():
    st.stop()

st.title("Прогноз погоды")


# Координаты городов
CITIES = {
    "Бишкек": (42.87, 74.59),
    "Ош": (40.53, 72.80),
    "Каракол": (42.49, 78.39),
    "Нарын": (41.43, 75.99),
    "Алматы": (43.24, 76.95)
}


# Получение прогноза погоды
@st.cache_data(ttl=1800, show_spinner="Запрашиваю прогноз...")
def get_forecast(lat, lon, days):

    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": "temperature_2m,precipitation",
            "forecast_days": days,
            "timezone": "auto"
        },
        timeout=10
    )

    response.raise_for_status()

    df = pd.DataFrame(response.json()["hourly"])

    df["time"] = pd.to_datetime(df["time"])

    return df


# Выбор города и количества дней
city = st.selectbox("Город", list(CITIES))

days = st.slider("Дней прогноза", 1, 7, 3)


# Обработка ошибок
try:
    df = get_forecast(*CITIES[city], days)

except requests.RequestException as exc:
    st.error(f"Не удалось получить данные от сервиса: {exc}")
    st.stop()


# Основные показатели
c1, c2, c3 = st.columns(3)

c1.metric(
    "Максимум, °C",
    f"{df['temperature_2m'].max():.1f}"
)

c2.metric(
    "Минимум, °C",
    f"{df['temperature_2m'].min():.1f}"
)

c3.metric(
    "Осадки, мм",
    f"{df['precipitation'].sum():.1f}"
)


# График температуры
st.subheader("Прогноз температуры")

st.line_chart(
    df,
    x="time",
    y="temperature_2m"
)


# График осадков
st.subheader("Прогноз осадков")

st.bar_chart(
    df,
    x="time",
    y="precipitation"
)


# Таблица прогноза
st.subheader("Таблица погодных данных")

st.dataframe(df, hide_index=True)