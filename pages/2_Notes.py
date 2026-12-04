import psycopg2
import streamlit as st
from contextlib import closing
from auth import check_password

# Проверка авторизации
if not check_password():
    st.stop()


# Подключение к PostgreSQL
def get_conn():
    return psycopg2.connect(
        st.secrets["DATABASE_URL"],
        connect_timeout=10
    )


# Создание таблицы
def init_db():
    with closing(get_conn()) as conn:
        with conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS notes (
                        id SERIAL PRIMARY KEY,
                        title TEXT NOT NULL,
                        body TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)


# Добавление заметки
def add_note(title, body):
    with closing(get_conn()) as conn:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO notes (title, body) VALUES (%s, %s)",
                    (title, body)
                )


# Получение заметок
def load_notes():
    with closing(get_conn()) as conn:
        with conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, title, body, created_at
                    FROM notes
                    ORDER BY id DESC
                """)
                return cur.fetchall()


# Удаление заметки
def delete_note(note_id):
    with closing(get_conn()) as conn:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM notes WHERE id = %s",
                    (note_id,)
                )


# Интерфейс страницы
st.title("Мои заметки")
st.caption("Хранение данных в PostgreSQL — Neon")

try:
    init_db()
    st.success("Подключение к PostgreSQL успешно!")

    # Форма добавления
    with st.form("note_form", clear_on_submit=True):
        title = st.text_input("Заголовок")
        body = st.text_area("Текст заметки")
        submitted = st.form_submit_button("Сохранить")

    if submitted:
        if title.strip():
            add_note(title.strip(), body)
            st.success("Заметка сохранена!")
        else:
            st.error("Введите заголовок!")

    # Просмотр заметок
    notes = load_notes()

    st.metric("Количество заметок", len(notes))

    if not notes:
        st.info("Заметок пока нет.")

    for note_id, title, body, created_at in notes:
        with st.expander(f"{title} — {created_at:%d.%m.%Y %H:%M}"):
            st.write(body)

            if st.button("Удалить", key=f"delete_{note_id}"):
                delete_note(note_id)
                st.rerun()

except KeyError:
    st.error("Строка подключения DATABASE_URL не настроена.")

except psycopg2.Error:
    st.error("Ошибка подключения или работы с PostgreSQL.")