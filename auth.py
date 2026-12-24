"""Email/password authentication for CIPS-BUCHOSA, using Supabase Auth."""
import streamlit as st
from supabase import create_client

MIN_PASSWORD = 8


def get_client():
    # One client per browser session. Never cache this with st.cache_resource:
    # that would share one user's login with every visitor.
    if "sb" not in st.session_state:
        st.session_state.sb = create_client(
            st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"]
        )
    return st.session_state.sb


def password_problem(password, confirm):
    if len(password) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters."
    if password != confirm:
        return "The passwords do not match."
    return None


def login_tab(sb):
    with st.form("login"):
        email = st.text_input("Email").strip().lower()
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in"):
            try:
                res = sb.auth.sign_in_with_password({"email": email, "password": password})
                st.session_state.user = res.user.email
                st.rerun()
            except Exception:
                st.error("Login failed. Check your email and password, and confirm your email first.")


def register_tab(sb):
    with st.form("register"):
        email = st.text_input("Email").strip().lower()
        password = st.text_input("Password", type="password")
        confirm = st.text_input("Confirm password", type="password")
        if st.form_submit_button("Create account"):
            problem = password_problem(password, confirm)
            if problem:
                st.error(problem)
            else:
                try:
                    sb.auth.sign_up({"email": email, "password": password})
                    st.session_state.pending = email
                except Exception:
                    st.error("Registration failed. Check the email address or try again later.")

    if "pending" in st.session_state:
        st.info("If this email is new, a confirmation code has been sent to it.")
        with st.form("confirm"):
            code = st.text_input("Confirmation code").strip()
            if st.form_submit_button("Confirm email"):
                try:
                    res = sb.auth.verify_otp(
                        {"email": st.session_state.pending, "token": code, "type": "signup"}
                    )
                    st.session_state.user = res.user.email
                    del st.session_state.pending
                    st.rerun()
                except Exception:
                    st.error("That code is wrong or has expired.")


def reset_tab(sb):
    with st.form("request_reset"):
        email = st.text_input("Email").strip().lower()
        if st.form_submit_button("Send reset code"):
            try:
                sb.auth.reset_password_for_email(email)
                st.session_state.reset_email = email
            except Exception:
                st.error("Could not send the code. Wait a minute and try again.")

    if "reset_email" in st.session_state:
        st.info("If an account exists for this email, a reset code has been sent.")
        with st.form("new_password"):
            code = st.text_input("Reset code").strip()
            password = st.text_input("New password", type="password")
            confirm = st.text_input("Confirm new password", type="password")
            if st.form_submit_button("Change password"):
                problem = password_problem(password, confirm)
                if problem:
                    st.error(problem)
                    return
                try:
                    # The code works only once, so remember that it was accepted.
                    if st.session_state.get("verified") != st.session_state.reset_email:
                        sb.auth.verify_otp(
                            {"email": st.session_state.reset_email, "token": code, "type": "recovery"}
                        )
                        st.session_state.verified = st.session_state.reset_email
                    sb.auth.update_user({"password": password})
                    sb.auth.sign_out()
                    del st.session_state.reset_email
                    del st.session_state.verified
                    st.success("Password changed. Open the Log in tab.")
                except Exception:
                    st.error("Password not changed. Check the code and choose a different password.")


def require_login():
    """Stop the app here unless the visitor is logged in."""
    sb = get_client()

    if "user" in st.session_state:
        left, right = st.columns([5, 1])
        left.caption(f"Logged in as {st.session_state.user}")
        if right.button("Log out"):
            try:
                sb.auth.sign_out()
            finally:
                st.session_state.clear()
                st.rerun()
        return

    st.title("CIPS-BUCHOSA")
    login, register, reset = st.tabs(["Log in", "Register", "Forgot password"])
    with login:
        login_tab(sb)
    with register:
        register_tab(sb)
    with reset:
        reset_tab(sb)
    st.stop()
