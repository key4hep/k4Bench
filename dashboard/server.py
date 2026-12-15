"""The dashboard's server: the Streamlit app (``app.py``) together with the
chat's own routes (:func:`chat.access.routes`). ``streamlit run server.py``
finds :data:`app` and serves it."""

import logging
from pathlib import Path

import streamlit as st

from chat.access import routes
from config import SsoConfig

for problem in SsoConfig.problems():
    logging.getLogger("chat").error(
        "chat: CERN sign-in is off, so the chat is for viewers inside CERN only: %s", problem,
    )

app = st.App(Path(__file__).with_name("app.py"), routes=routes(SsoConfig.from_env()))
