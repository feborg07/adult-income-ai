"""Streamlit conversational entry point for Adult Income AI."""
import streamlit as st

from src.app.components import (
    initial_messages, render_chat_message, render_profile, submit_message,
    submit_confirmation, submit_reopen, submit_guided_form,
)
from src.app.controller import build_controller
from src.app.feature_glossary import render_glossary
from src.app.conversation_log import ConversationLog
from src.app.prediction import render_prediction
from src.app.session import SessionBusyError
from src.app.review import render_review, render_guided_form

SESSION_KEY = 'adult_income_session'
TRANSCRIPT_KEY = 'adult_income_transcript'
CLOSED_KEY = 'adult_income_session_closed'
LOG_KEY = 'adult_income_diagnostic_log'
LOG_TOGGLE = 'adult_income_diagnostic_enabled'
FORM_REVISION = 'adult_income_form_revision'
MODE_KEY = 'adult_income_input_mode'
CHAT_MODE = 'AI conversation'
FORM_MODE = 'Guided form'


def switch_to_guided() -> None:
    """Change the input mode before the next widget-rendering pass."""
    st.session_state[MODE_KEY] = FORM_MODE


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
    st.caption('AI-assisted profile collection — review and confirm your inputs before prediction.')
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
    if FORM_REVISION not in st.session_state:
        st.session_state[FORM_REVISION] = 0
    if LOG_KEY not in st.session_state:
        st.session_state[LOG_KEY] = ConversationLog()
    recorder = st.session_state[LOG_KEY]
    with st.sidebar:
        st.header('Conversation')
        if st.button('New conversation', key='reset_conversation'):
            try:
                with recorder.turn(session, 'reset', 'New conversation') as record:
                    session.reset()
                    if record is not None:
                        record.update(status='reset', response=initial_messages()[0].text)
            except Exception:
                st.error('Reset failed. Reload the page to start a new session.')
                return
            st.session_state[TRANSCRIPT_KEY] = initial_messages()
            st.session_state[MODE_KEY] = CHAT_MODE
            st.session_state[FORM_REVISION] += 1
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
            recorder.clear()
            st.session_state.pop(LOG_KEY, None)
            st.session_state.pop(LOG_TOGGLE, None)
            st.session_state.pop(FORM_REVISION, None)
            st.session_state.pop(MODE_KEY, None)
            st.session_state[CLOSED_KEY] = True
            st.info('Session closed.')
            return
        # Normalize a previous release's saved mode and default fresh sessions to chat.
        if st.session_state.get(MODE_KEY) not in (CHAT_MODE, FORM_MODE):
            st.session_state[MODE_KEY] = CHAT_MODE
        mode = st.radio('Input mode', [CHAT_MODE, FORM_MODE], key=MODE_KEY)
        with st.expander('Development conversation log'):
            st.caption('Testing only. Use fictional profiles. Logs may contain raw model output '
                       'and profile data. Nothing is saved automatically; disabling recording clears the log.')
            enabled = st.checkbox('Record test conversations', key=LOG_TOGGLE, value=recorder.enabled)
            recorder.configure(enabled)
            if enabled:
                st.caption(f'{len(recorder.records)} captured turns; {recorder.dropped} older turns dropped.')
                if st.button('Clear diagnostic log', key='clear_diagnostic_log'):
                    recorder.clear()
                if recorder.records:
                    st.download_button('Export JSON log', recorder.json_export(),
                                       file_name='adult_income_conversation.json', mime='application/json')
                    st.download_button('Export Markdown transcript', recorder.markdown_export(),
                                       file_name='adult_income_conversation.md', mime='text/markdown')
        render_glossary(st, session.profile_state)
        profile_slot = st.container()
        st.caption('Use fictional profiles whenever possible. Conversation history '
                   'is held in session memory, not saved by this interface. Avoid names and other identifying details.')

    messages = st.session_state[TRANSCRIPT_KEY]
    for entry in messages:
        render_chat_message(st, entry)
    if mode == CHAT_MODE and session.guided_form_suggested:
        st.button('Continue with guided form', key='accept_guided_fallback',
                  on_click=switch_to_guided)
    message = (st.chat_input('Describe a profile or answer a clarification')
               if mode == CHAT_MODE else None)
    if message and message.strip():
        with st.spinner('Processing your message...', show_time=True):
            st.session_state[TRANSCRIPT_KEY] = submit_message(session, messages, message, recorder)
            st.session_state[FORM_REVISION] += 1
        # Rerun renders the new transcript exactly once, without resubmitting.
        st.rerun()
    try:
        review = session.review
        if review is not None:
            submitted = render_review(st, review)
            if submitted is not None:
                token, values = submitted
                with st.spinner('Running the confirmed profile...', show_time=True):
                    st.session_state[TRANSCRIPT_KEY] = submit_confirmation(session, messages, token, values, recorder)
                    st.session_state[FORM_REVISION] += 1
                st.rerun()
        elif (session.latest_result is not None and session.latest_result.status == 'prediction'
              and st.button('Review or edit profile', key='reopen_profile_review')):
            st.session_state[TRANSCRIPT_KEY] = submit_reopen(session, messages, recorder)
            st.rerun()
        elif (mode == FORM_MODE and
              (session.latest_result is None or session.latest_result.status != 'prediction')):
            values = render_guided_form(st, session.profile_state, st.session_state[FORM_REVISION])
            if values is not None:
                st.session_state[TRANSCRIPT_KEY] = submit_guided_form(session, messages, values, recorder)
                st.session_state[FORM_REVISION] += 1
                st.rerun()
    except Exception:
        st.warning('Profile review unavailable. Please try again or start a new conversation.')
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
