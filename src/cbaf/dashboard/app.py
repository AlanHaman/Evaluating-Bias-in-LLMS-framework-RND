"""Entry point of the interface, started by `cbaf ui`."""
from __future__ import annotations

import streamlit as st

from cbaf.dashboard import style, views


def main() -> None:
    st.set_page_config(
        page_title="CBAF: Counterfactual Bias Auditing Framework",
        page_icon=":material/balance:", layout="wide",
    )
    style.inject()
    try:
        pages = views.navigation()
    except ValueError as exc:
        # `cbaf ui` checks the list before starting, so this is reached only when the variable
        # was set by hand.
        st.title("CBAF")
        style.note(f"{views.PAGES_ENV} does not name the pages to show. {exc}")
        return
    st.navigation(pages, position="top").run()


if __name__ == "__main__":
    main()
