"""The dashboard's chat: a drawer that answers questions about k4Bench's data.

:mod:`chat.llm` talks to the models, :mod:`chat.tools` reads the store,
:mod:`chat.agent` runs one question through both, :mod:`chat.view` records
what the viewer is looking at, :mod:`chat.access` tells whether a viewer is
inside CERN, and :mod:`chat.ui` draws the drawer.

The chat's log lines go to standard error from INFO up, beside Streamlit's own
in the pod's log: a logger outside Streamlit's has no handler of its own, and
Python's fallback prints warnings only. This runs once, on first import.
"""

import logging

_log = logging.getLogger(__name__)
if not _log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter(
        "%(asctime)s.%(msecs)03d %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S",
    ))
    _log.addHandler(_handler)
    _log.setLevel(logging.INFO)
