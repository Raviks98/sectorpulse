# Saved strategies (research only, not connected to the dashboard)

## 1. Weekly Leaders (swing), saved 22 Dec 2026
Code: `rotate.py` (engine and scores), `swing_frozen.py` (the frozen rule and its stress tests), `swing_report.py` (trade list). Results: `result_13_swing_check.json`, `result_14_swing_final.json`.
- Buy only while the average liquid stock is above its own 100-day average. When it drops below, sell everything at the next open and hold cash.
- After the last close of each week, score every liquid stock (10 crore or more a day, price 50 or more) by the average of three ranks: 6-month return over volatility, 12-month return over volatility, closeness to the 250-day high.
- Keep stocks above their 50-day and 200-day averages that did not close locked at the upper circuit. Hold the 20 strongest, 1/20 of the account each, bought at the next open.
- Sell at the next open when a stock leaves the top fifth of scores. No tight stop, no profit target.
- Unseen years (2023 to Dec 2026, 0.4% costs): 456 trades, 41.2% wins, profit factor 2.16, 20.9% a year, worst fall 19.1%.

## 2. Dawn Auction (intraday), in the bucket list, saved 22 Dec 2026
Code: `frozen.py`, `report.py`. Results: `result_05_check.json`, `result_06_final.json`, `result_07_report.json`.
- Only when the average stock is down 1.62% or more over 5 days. RS 80 or more, above the 200-day average, 20 crore or more a day.
- Buy limit in the opening auction at last close x (1 - 0.75 x 20-day average range). At most 5, deepest gap first. Sell when the last close is reached, else at the end of the day.
- Unseen years: 180 trades, 57.2% wins, profit factor 2.05. The final year alone missed its pass mark (50% wins).

Past results on stocks listed today, so they flatter. Not investment advice.
