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
