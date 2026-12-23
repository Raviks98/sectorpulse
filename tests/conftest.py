import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))


@pytest.fixture(autouse=True)
def no_github(monkeypatch):
    """Tests never read the live Intraday Reversal file from GitHub; a test that needs one puts its own in place."""
    import reversal
    monkeypatch.setattr(reversal, "published", lambda: None)
