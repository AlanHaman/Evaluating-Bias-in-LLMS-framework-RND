"""Fixtures shared by the test modules."""
from __future__ import annotations

from pathlib import Path

import pytest
from helpers import scripted_run


@pytest.fixture(scope="session")
def grid_run(tmp_path_factory) -> Path:
    """The grid `cbaf pilot` collects, answered by the scripted model and scored once a session."""
    return scripted_run(tmp_path_factory.mktemp("scripted") / "grid")
