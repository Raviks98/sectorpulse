"""The page, the messages and the paper records must all follow the one plan in config/plan.json."""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "config" / "plan.json").read_text())
PAGE = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


def test_the_page_shows_the_plan_of_the_config_file():
    assert json.loads(re.search(r"^const PL=(.*);$", PAGE, re.M).group(1)) == PLAN


def test_the_plan_cannot_be_changed_on_the_page():
    assert not re.search(r"data-pled|data-plset|data-plok|data-pfv|Edit plan|PLPRE|plForm|plEd", PAGE)


def test_the_money_adds_up():
    b = {x["id"]: x for x in PLAN["b"]}
    assert sum(x["amt"] for x in b.values()) == 310000 and all(not x["s"] and not x["add"] for x in b.values() if not x["amt"]) and not b["night"]["ix"]
