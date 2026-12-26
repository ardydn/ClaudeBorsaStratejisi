"""BIST hisseleri ve XU100'ün 1 saatlik verisi (TradingView, borsapy). 2025 sonu ısınma payı, test 2026."""
import time

import borsapy as bp
import pandas as pd

BASLANGIC = "2025-10-01"


def main():
    semboller = ["XU100"] + sorted(set(pd.read_parquet("data/gunluk.parquet", columns=["sembol"]).sembol) - {"XU100"})
    parcalar, bos = [], []
    for n, s in enumerate(semboller):
        df = None
        for i in range(3):
            try:
                nesne = bp.Index(s) if s == "XU100" else bp.Ticker(s)
                df = nesne.history(start=BASLANGIC, interval="1h")
                if df is not None and not df.empty:
                    break
            except Exception as e:
                print(s, type(e).__name__, e, flush=True)
            time.sleep(2 * (i + 1))
        if df is None or df.empty:
            bos.append(s)
        else:
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "zaman"
            df["sembol"] = s
            parcalar.append(df.reset_index())
        if n % 50 == 0:
            print(f"{n}/{len(semboller)} bos={len(bos)}", flush=True)
    veri = pd.concat(parcalar, ignore_index=True)
    veri.columns = [c.lower() for c in veri.columns]
    if veri.sembol.nunique() < 0.8 * len(semboller):
        raise SystemExit(f"Eksik veri: {veri.sembol.nunique()}/{len(semboller)}")
    veri.to_parquet("data/saatlik.parquet", index=False, compression="zstd")
    print(f"Bitti: {veri.sembol.nunique()} sembol, {len(veri)} satir, ilk {veri.zaman.min()}, son {veri.zaman.max()}, bos {len(bos)}")


if __name__ == "__main__":
    main()
