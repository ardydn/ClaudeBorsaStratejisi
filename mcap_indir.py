"""Güncel piyasa değerleri (TradingView tarayıcı)."""
import pandas as pd
import requests

r = requests.post("https://scanner.tradingview.com/turkey/scan", timeout=60, json={
    "columns": ["name", "close", "market_cap_basic"], "range": [0, 2000],
    "markets": ["turkey"], "symbols": {"query": {"types": []}},
    "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"}})
r.raise_for_status()
df = pd.DataFrame([x["d"] for x in r.json()["data"]], columns=["sembol", "kapanis", "piyasa_degeri"]).dropna()
assert len(df) > 300, len(df)
df.to_csv("data/piyasa_degeri.csv", index=False)
print(len(df), df.head(10).to_string())

# Fiilî dolaşım verisi (garip grafikleri elemek için)
tablo = df[["sembol"]].set_index("sembol")
for alan in ["float_shares_outstanding", "total_shares_outstanding", "float_shares_outstanding_current",
             "total_shares_outstanding_current", "float_shares_percent_current"]:
    r = requests.post("https://scanner.tradingview.com/turkey/scan", timeout=60, json={
        "columns": ["name", alan], "range": [0, 2000], "markets": ["turkey"], "symbols": {"query": {"types": []}}})
    print(alan, r.status_code, r.text[:200])
    if r.ok:
        s = pd.DataFrame([x["d"] for x in r.json()["data"]], columns=["sembol", alan]).drop_duplicates("sembol")
        tablo = tablo.join(s.set_index("sembol"))
tablo.to_csv("data/dolasim.csv")
