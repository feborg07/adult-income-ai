"""Streamlit conversational entry point for Adult Income AI."""
import streamlit as st

from src.app.components import (
    initial_messages, render_chat_message, render_profile, submit_message,
)
from src.app.controller import build_controller
from src.app.prediction import render_prediction
from src.app.session import SessionBusyError

SESSION_KEY = 'adult_income_session'
TRANSCRIPT_KEY = 'adult_income_transcript'
CLOSED_KEY = 'adult_income_session_closed'


@st.cache_resource(show_spinner=False)
def get_controller():
    """Initialize the approved reference once per server process."""
    return build_controller()


def main() -> None:
    """Render one isolated conversation and delegate each submitted turn."""
    st.set_page_config(page_title='Adult Income AI', layout='wide')
    st.title('Adult Income AI')
    st.caption('Educational demonstration using historical census data; '
               'not for employment, lending or other consequential decisions.')
    st.caption('Development LLM — live quality has not yet been accepted.')
    if st.session_state.get(CLOSED_KEY, False):
        st.info('Session closed. Start a new conversation to continue.')
        if not st.button('Start new conversation', key='reopen_conversation'):
            return
        st.session_state[CLOSED_KEY] = False
    try:
        with st.spinner('Initializing application...'):
            if SESSION_KEY not in st.session_state:
                st.session_state[SESSION_KEY] = get_controller().new_session()
                st.session_state[TRANSCRIPT_KEY] = initial_messages()
    except Exception:
        st.error('Application initialization failed. Check local configuration and model setup.')
        return
    session = st.session_state[SESSION_KEY]
    with st.sidebar:
        st.header('Conversation')
        if st.button('New conversation', key='reset_conversation'):
            try:
                session.reset()
            except Exception:
                st.error('Reset failed. Reload the page to start a new session.')
                return
            st.session_state[TRANSCRIPT_KEY] = initial_messages()
        if st.button('Close session', key='close_conversation'):
            try:
                session.close()
            except SessionBusyError:
                st.warning('A request is in progress. Try closing again after it finishes.')
                return
            except Exception:
                st.warning('Session closed, but provider cleanup failed.')
            # Closed sessions must not be recreated by an unrelated rerun.
            st.session_state.pop(SESSION_KEY, None)
            st.session_state.pop(TRANSCRIPT_KEY, None)
            st.session_state[CLOSED_KEY] = True
            st.info('Session closed.')
            return
        profile_slot = st.container()
        st.caption('Use fictional profiles whenever possible. Conversation history '
                   'is held in session memory, not saved by this interface. Avoid names and other identifying details.')

    messages = st.session_state[TRANSCRIPT_KEY]
    for entry in messages:
        render_chat_message(st, entry)
    message = st.chat_input('Describe a profile or answer a clarification')
    if message and message.strip():
        with st.spinner('Processing your message...', show_time=True):
            st.session_state[TRANSCRIPT_KEY] = submit_message(session, messages, message)
        # Rerun renders the new transcript exactly once, without resubmitting.
        st.rerun()
    # Render after submission handling so an earlier prediction is not
    # displayed as current while a new turn is being processed.
    try:
        render_prediction(st, session.latest_result, messages[-1] if messages else None)
    except Exception:
        st.error('Prediction display unavailable.')
    with profile_slot:
        try:
            render_profile(st, session.profile_state)
        except Exception:
            st.info('Profile progress unavailable.')


if __name__ == '__main__':
    main()
