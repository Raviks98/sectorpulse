# Index minute data

One-minute open, high, low and close, one file per year. Times are IST and mark the start of each minute.

| Files | Index | From | To | Rows |
|---|---|---|---|---|
| `NIFTY50_1min_<year>.parquet` | NIFTY 50 | 2017-04-03 | 2026-12-31 | 901,978 |
| `BANKNIFTY_1min_<year>.parquet` | NIFTY BANK | 2021-08-04 | 2026-12-31 | 497,631 |

```python
import glob
import pandas as pd
nifty = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob("minute-data/NIFTY50_1min_*.parquet")))
```

Source: github.com/technovusin/nifty50-historical-data and github.com/technovusin/banknifty-historical-data (MIT licence, see `LICENSE-technovusin.txt`).
Merged and converted to Parquet; prices are stored as 32-bit numbers. Volume is not included.
