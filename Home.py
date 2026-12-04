import streamlit as st
from auth import check_password
st.set_page_config(
    page_title="Персональный дашборд",
    layout="wide"
)
if not check_password():
    st.stop()
    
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