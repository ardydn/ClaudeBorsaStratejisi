"""Tüm BIST hisselerinin ve XU100'ün günlük verisini TradingView'dan (borsapy) indirir."""
import datetime as dt
import re
import time

import borsapy as bp
import pandas as pd

BASLANGIC = "2008-01-01"


def cek(sembol, endeks=False, deneme=3):
    hata = None
    for i in range(deneme):
        try:
            nesne = bp.Index(sembol) if endeks else bp.Ticker(sembol)
            df = nesne.history(start=BASLANGIC, interval="1d")
            if df is not None and not df.empty:
                return df, None
            hata = "bos veri"
        except Exception as e:
            hata = f"{type(e).__name__}: {e}"
        time.sleep(2 * (i + 1))
    return None, hata


def semboller():
    liste = set()
    for satir in bp.companies()["ticker"].dropna():
        for kod in re.split(r"[,\s]+", str(satir).upper()):
            if re.fullmatch(r"[A-Z0-9]{4,6}", kod):
                liste.add(kod)
    return sorted(liste)


def main():
    parcalar, hatalar = [], []
    liste = semboller()
    print(f"{len(liste)} sembol", flush=True)
    for n, s in enumerate(["XU100"] + liste):
        df, hata = cek(s, endeks=(s == "XU100"))
        if df is None:
            hatalar.append({"sembol": s, "hata": hata})
        else:
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df.index.name = "tarih"
            df["sembol"] = s
            parcalar.append(df.reset_index())
        if n % 50 == 0:
            print(f"{n}/{len(liste)} hata={len(hatalar)}", flush=True)

    veri = pd.concat(parcalar, ignore_index=True)
    veri.columns = [c.lower() for c in veri.columns]
    if "XU100" not in set(veri.sembol) or veri.sembol.nunique() < 0.8 * len(liste):
        raise SystemExit(f"Eksik veri: {veri.sembol.nunique()}/{len(liste)}; {hatalar[:5]}")
    veri.to_parquet("data/gunluk.parquet", index=False, compression="zstd")
    pd.DataFrame(hatalar, columns=["sembol", "hata"]).to_csv("data/hatalar.csv", index=False)
    print(f"Bitti {dt.date.today()}: {veri.sembol.nunique()} sembol, {len(veri)} satir, {len(hatalar)} hata")


if __name__ == "__main__":
    main()
