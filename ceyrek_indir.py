"""Üç aylık (yıl içi kümülatif) gelir tablosu kalemleri, 2018-2026 (İş Yatırım)."""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from borsapy._providers.isyatirim import IsYatirimProvider

p = IsYatirimProvider()
semboller = sorted(set(pd.read_parquet("data/gunluk.parquet", columns=["sembol"]).sembol) - {"XU100"})
DONEM = [(y, m) for y in range(2026, 2017, -1) for m in (12, 9, 6, 3) if (y, m) <= (2026, 9)]
ANAHTAR = ("DÖNEM KARI", "DÖNEM KÂRI", "DÖNEM NET", "NET DÖNEM", "ANA ORTAKLIK", "SATIŞ GELIR", "FAALIYET KAR", "HASILAT")


def cek(s):
    for grup in ("XI_29", "UFRS"):
        out = []
        for i in range(0, len(DONEM), 4):
            for deneme in range(2):
                try:
                    df = p._fetch_financial_table(symbol=s, table_name="GELIR_TABLOSU", financial_group=grup, periods=DONEM[i:i + 4])
                    break
                except Exception:
                    df = None
            if df is None:
                continue
            for ad, row in df.iterrows():
                if any(a in str(ad).upper().replace("İ", "I") for a in ANAHTAR):
                    out += [(s, grup, str(ad).strip(), str(donem), v) for donem, v in row.items()]
        if out:
            return out
    return []


with ThreadPoolExecutor(6) as ex:
    rows = [x for y in ex.map(cek, semboller) for x in y]
df = pd.DataFrame(rows, columns=["sembol", "grup", "kalem", "donem", "deger"]).drop_duplicates()
print(len(df), df.sembol.nunique(), df.kalem.value_counts().head(25).to_string(), df.donem.unique()[:8])
assert df.sembol.nunique() > 200
df.to_csv("data/ceyrek.csv.gz", index=False)
