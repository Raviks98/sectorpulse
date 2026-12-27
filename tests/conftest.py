import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))


@pytest.fixture(autouse=True)
def no_github(monkeypatch):
    """Tests never read the live Intraday Reversal file from GitHub; a test that needs one puts its own in place."""
    import reversal
    monkeypatch.setattr(reversal, "published", lambda: None)


@pytest.fixture(autouse=True)
def every_setup_sends(monkeypatch):
    """The older tests check the messages of all setups; test_portfolio_messages.py checks the portfolio's own list."""
    import notify
    monkeypatch.setattr(notify, "chosen_file", notify.chosen, raising=False)
    monkeypatch.setattr(notify, "chosen", lambda: None)
