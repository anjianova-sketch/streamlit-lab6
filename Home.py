import streamlit as st
from auth import check_password

st.set_page_config(
    page_title="Персональный дашборд",
    layout="wide"
)

# Проверка авторизации
if not check_password():
    st.stop()


# Главная страница
def home():
    st.title("Персональный дашборд")

    st.write("Добро пожаловать! Выберите страницу в боковом меню.")

    st.markdown("""
    ### Возможности приложения

    - Weather — прогноз погоды.
    - Notes — создание и хранение заметок.
    - Model — машинное обучение.

    ### Используемые технологии

    - Python
    - Streamlit
    - REST API
    - SQLite
    - Scikit-learn
    - Plotly
    """)


# Создание страниц
home_page = st.Page(
    home,
    title="Главная",
    default=True
)

weather_page = st.Page(
    "pages/1_Weather.py",
    title="Прогноз погоды"
)

notes_page = st.Page(
    "pages/2_Notes.py",
    title="Мои заметки"
)

model_page = st.Page(
    "pages/3_Model.py",
    title="Модели"
)

# Группировка страниц
navigation = st.navigation({
    "Главное": [home_page],
    "Сервисы": [weather_page, notes_page],
    "Машинное обучение": [model_page]
})

# Запуск выбранной страницы
navigation.run()