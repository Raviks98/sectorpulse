"""Which free data sources can be reached from here, how far back, and what do they look like."""
import io, json, time, zipfile
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"}
A = "https://nsearchives.nseindia.com/"


def run(D):
    S = requests.Session(); S.headers.update(UA); R = {}

    def get(name, url, n=500, **k):
        t = time.time()
        try:
            r = S.get(url, timeout=25, **k)
            b = r.content
            if b[:2] == b"PK":
                z = zipfile.ZipFile(io.BytesIO(b)); b = z.read(z.namelist()[0])
            R[name] = dict(code=r.status_code, size=len(b), sec=round(time.time() - t, 1), head=b[:n].decode("utf8", "replace"))
            return r
        except Exception as e:
            R[name] = dict(err=repr(e)[:200])
    for d in ("02012018", "02012019", "02012020", "01062021", "03012022", "01062023", "21122026"):
        get("deliv_" + d, A + f"products/content/sec_bhavdata_full_{d}.csv", 350)
        get("poi_" + d, A + f"content/nsccl/fao_participant_oi_{d}.csv", 700)
        get("pvol_" + d, A + f"content/nsccl/fao_participant_vol_{d}.csv", 200)
        get("idx_" + d, A + f"content/indices/ind_close_all_{d}.csv", 400)
        get("mto_" + d, A + f"archives/equities/mto/MTO_{d}.DAT", 300)
    get("bhav_2018", A + "content/historical/EQUITIES/2018/JAN/cm02JAN2018bhav.csv.zip", 300)
    get("bhav_2026", A + "content/cm/BhavCopy_NSE_CM_0_0_0_20261221_F_0000.csv.zip", 500)
    get("fo_2018", A + "content/historical/DERIVATIVES/2018/JAN/fo02JAN2018bhav.csv.zip", 300)
    get("fo_2026", A + "content/fo/BhavCopy_NSE_FO_0_0_0_20261221_F_0000.csv.zip", 500)
    get("ca_file", A + "content/equities/EQUITY_L.csv", 200)
    get("home", "https://www.nseindia.com/companies-listing/corporate-filings-financial-results", 100)
    N = dict(headers={"Referer": "https://www.nseindia.com/companies-listing/corporate-filings-financial-results", "Accept": "application/json"})
    get("nse_results", "https://www.nseindia.com/api/corporates-financial-results?index=equities&period=Quarterly&from_date=20-10-2024&to_date=25-10-2024", 900, **N)
    get("nse_ann", "https://www.nseindia.com/api/corporate-announcements?index=equities&from_date=20-10-2024&to_date=21-10-2024", 900, **N)
    get("nse_board", "https://www.nseindia.com/api/corporate-board-meetings?index=equities&from_date=20-10-2024&to_date=25-10-2024", 600, **N)
    get("nse_insider", "https://www.nseindia.com/api/corporates-pit?index=equities&from_date=01-10-2024&to_date=10-10-2024", 900, **N)
    get("nse_bulk", "https://www.nseindia.com/api/historicalOR/bulk-block-short-deals?optionType=bulk_deals&from=01-10-2024&to=05-10-2024", 600, **N)
    get("nse_ca", "https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date=01-10-2024&to_date=10-10-2024", 500, **N)
    B = dict(headers={"Referer": "https://www.bseindia.com/", "Origin": "https://www.bseindia.com", "Accept": "application/json"})
    for y in ("2018", "2021", "2024", "2026"):
        get("bse_ann_" + y, f"https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w?pageno=1&strCat=Result&strPrevDate={y}0801&strScrip=&strSearch=P&strToDate={y}0802&strType=C&subcategory=Financial+Results", 900, **B)
    get("bse_list", "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?Group=&Scripcode=&industry=&segment=Equity&status=Active", 500, **B)
    get("screener", "https://www.screener.in/company/CUPID/", 200)
    try:
        import yfinance as yf
        e = yf.Ticker("CUPID.NS").get_earnings_dates(limit=40)
        R["yf_earn"] = dict(n=len(e), first=str(e.index[-1]), last=str(e.index[0]), head=e.head(8).to_csv()[:700])
    except Exception as ex:
        R["yf_earn"] = dict(err=repr(ex)[:200])
    print(json.dumps({k: (v.get("code"), v.get("size"), v.get("err")) for k, v in R.items()}, indent=0))
    return R
