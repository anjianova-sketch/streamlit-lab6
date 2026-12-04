import streamlit as st

st.set_page_config(
    page_title="Персональный дашборд",
    layout="wide"
)

st.title("Персональный дашборд")

st.write(
    "Добро пожаловать! Выберите страницу "
    "в боковом меню слева."
)

st.markdown("""
### Возможности приложения

- **Weather** — прогноз погоды через API Open-Meteo.
- **Notes** — создание и хранение заметок в SQLite.
- **Model** — обучение моделей машинного обучения
  и предсказание классов.

### Используемые технологии

- Python
- Streamlit
- REST API
- SQLite
- Scikit-learn
- Plotly
""")