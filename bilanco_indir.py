"""Yıllık net kâr ve özkaynak (İş Yatırım, 2011-2025) ve güncel sektör (TradingView tarayıcı)."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests
from borsapy._providers.isyatirim import IsYatirimProvider

r = requests.post("https://scanner.tradingview.com/turkey/scan", timeout=60, json={
    "columns": ["name", "sector"], "range": [0, 2000], "markets": ["turkey"], "symbols": {"query": {"types": []}}})
r.raise_for_status()
pd.DataFrame([x["d"] for x in r.json()["data"]], columns=["sembol", "sektor"]).drop_duplicates("sembol").to_csv("data/sektor.csv", index=False)

p = IsYatirimProvider()
semboller = sorted(set(pd.read_parquet("data/gunluk.parquet", columns=["sembol"]).sembol) - {"XU100"})


def cek(s):
    out = []
    for son in (2025, 2020, 2015):
        donem = [(son - i, 12) for i in range(5)]
        for grup in ("XI_29", "UFRS"):
            satir = []
            for tablo in ("GELIR_TABLOSU", "BILANCO_PASIF", "BILANCO_AKTIF"):
                try:
                    df = p._fetch_financial_table(symbol=s, table_name=tablo, financial_group=grup, periods=donem)
                except Exception:
                    continue
                for ad, row in df.iterrows():
                    k = str(ad).upper().replace("İ", "I")
                    if any(a in k for a in ("KARI", "KÂRI", "KAR/ZARAR", "ÖZKAYNAK", "ÖZ KAYNAK", "Kârı".upper())):
                        for yil, v in row.items():
                            satir.append((s, grup, tablo, str(ad).strip(), int(str(yil)[:4]), v))
            if satir:
                out += satir
                break
    return out


with ThreadPoolExecutor(6) as ex:
    rows = [x for y in ex.map(cek, semboller) for x in y]
df = pd.DataFrame(rows, columns=["sembol", "grup", "tablo", "kalem", "yil", "deger"]).drop_duplicates()
print(len(df), df.sembol.nunique(), df.kalem.value_counts().head(25).to_string())
assert df.sembol.nunique() > 200
df.to_csv("data/bilanco.csv.gz", index=False)
