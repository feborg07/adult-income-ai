"""Task 7.2 startup screen; conversational widgets follow in Task 7.3."""
import streamlit as st

from src.app.controller import build_controller

SESSION_KEY = 'adult_income_session'


@st.cache_resource(show_spinner=False)
def get_controller():
    """Initialize the approved reference once per server process."""
    return build_controller()


def main() -> None:
    """Render the foundation screen and manage explicit session initialization."""
    st.set_page_config(page_title='Adult Income AI', layout='wide')
    st.title('Adult Income AI')
    st.caption('Educational demonstration using historical census data.')
    st.info('Application foundation — conversational interface follows in Task 7.3.')
    try:
        with st.spinner('Initializing application...'):
            controller = get_controller()
            if SESSION_KEY not in st.session_state:
                st.session_state[SESSION_KEY] = controller.new_session()
    except Exception:
        # Do not display internal paths, provider responses or credentials.
        st.error('Application initialization failed. Check local configuration and model setup.')
        return

    st.success('Application session initialized.')
    st.caption('LLM quality and runtime availability are not verified by initialization.')
    if st.button('Close session'):
        session = st.session_state.pop(SESSION_KEY)
        try:
            session.close()
        except Exception:
            st.error('Session cleanup failed.')
        else:
            st.info('Session closed. Reload or rerun to open another session.')


if __name__ == '__main__':
    main()
