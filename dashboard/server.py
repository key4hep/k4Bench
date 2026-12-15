"""The dashboard's server: the Streamlit app (``app.py``) together with the
chat's own routes (:func:`chat.access.routes`). ``streamlit run server.py``
finds :data:`app` and serves it."""

from pathlib import Path

import streamlit as st

from chat.access import routes

app = st.App(Path(__file__).with_name("app.py"), routes=routes())
