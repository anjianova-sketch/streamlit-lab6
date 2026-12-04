import hmac
import streamlit as st


def check_password():

    if st.session_state.get("authenticated", False):
        return True

    st.title("Авторизация")

    if "APP_PASSWORD" not in st.secrets:
        st.error("Пароль приложения не настроен.")
        return False

    with st.form("login_form"):

        password = st.text_input(
            "Введите пароль",
            type="password"
        )

        submitted = st.form_submit_button("Войти")

    if submitted:

        if hmac.compare_digest(
            password.encode("utf-8"),
            st.secrets["APP_PASSWORD"].encode("utf-8")
        ):

            st.session_state.authenticated = True
            st.rerun()

        else:
            st.error("Неверный пароль!")

    return False