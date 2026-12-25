"""Is the market open on a day? The one holiday list for every job.
2027 dates: NSE circular NSE/CMTR/78111 of 22 Dec 2026. Add the new list here every December.
Command line: exit code 3 when the market is closed today, 0 otherwise, so that a broken script can never keep the scanner silent."""
import datetime as dt
import sys
from zoneinfo import ZoneInfo

HOLIDAYS = {"2026-12-25", "2027-01-26", "2027-03-10", "2027-03-22", "2027-03-26", "2027-04-14", "2027-04-15", "2027-04-19", "2027-05-17", "2027-06-16", "2027-10-29"}


def is_open(day):
    """day: a date, a datetime or 'YYYY-MM-DD'."""
    if isinstance(day, str):
        day = dt.date.fromisoformat(day[:10])
    return day.weekday() < 5 and day.strftime("%Y-%m-%d") not in HOLIDAYS


if __name__ == "__main__":
    today = dt.datetime.now(ZoneInfo("Asia/Kolkata"))
    if not is_open(today):
        print("The market is closed today, nothing to do.")
        sys.exit(3)
