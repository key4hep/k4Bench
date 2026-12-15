"""The dashboard's entry point: one page per suite, chosen in the top bar.

Each page walks its own suite's run tree (see :mod:`suite_page`). Simulation is
the default page, served at ``/``, so the nightly mail's and pull-request
comments' ``/?tab=…`` deep links open it; every other page has its own path.
"""
from __future__ import annotations

import gc

import streamlit as st

import sim_page
from k4bench.layout import RECO
from k4bench.regression.render import SUITE_PAGE_PATHS
from reco import page as reco_page
from ui_chrome import configure_page

#: The top bar, in display order.
PAGES = [
    st.Page(
        sim_page.main, title=sim_page.SIM_PAGE.title, icon=":material/blur_on:",
        default=True,
    ),
    st.Page(
        reco_page.main, title=reco_page.RECO_PAGE.title, icon=":material/account_tree:",
        url_path=SUITE_PAGE_PATHS[RECO],
    ),
]

configure_page()
st.navigation(PAGES, position="top").run()
# The garbage a page run leaves is collected once it is over, as Streamlit
# would after every run: not after each fragment run (see .streamlit/config.toml),
# which a fragment run does not reach.
gc.collect()
