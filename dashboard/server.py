"""The dashboard's server: the Streamlit app (``app.py``) together with the
chat's own routes (:func:`chat.access.routes`). ``streamlit run server.py``
finds :data:`app` and serves it."""

import streamlit as st

from chat.access import routes

app = st.App("app.py", routes=routes())
