"""T2 ve RSI30 sinyallerinde, alımdan önce yayımlanan KAP bildirimleri getiriyi ayırıyor mu?"""
import re

import numpy as np
import pandas as pd

import basabas as b
from motor import TARIH, EVREN

# "O günün BIST100ü" yerine: önceki 60 günün TL hacmine göre ilk 100
ILK100 = EVREN.to_numpy()

# Başlık + özet üzerinde anahtar kelime (kaba sınıflama)
KAT = {
    "bedelli/sermaye artırımı": r"bedelli|rüçhan|sermaye artır|tahsisli",
    "tedbir/brüt takas": r"brüt takas|tedbir|devre kesici|tek fiyat|yakın izleme|açığa satış",
    "SPK/soruşturma/dava": r"soruşturma|işlem yasağı|idari para|dava|manipülasyon",
    "mali sıkıntı": r"konkordato|iflas|temerrüt|yapılandır|ödeme güçlüğü",
    "faaliyet aksaması": r"yangın|durdurul|durdurma|fesih|feshi|iptal edil|kaza",
    "ortak satışı": r"pay satış|ortak satış|satış bilgi",
    "geri alım": r"geri al",
    "yeni iş/ihale": r"yeni iş|ihale|sipariş|sözleşme imza",
    "yatırım/kapasite": r"yatırım|kapasite|teşvik",
    "temettü/bedelsiz": r"kar payı|kâr payı|temettü|bedelsiz",
    "finansal rapor": r"finansal rapor",
    "olağandışı fiyat açıklaması": r"olağan ?dışı",
}


def kucuk(s):
    return s.fillna("").str.replace("İ", "i").str.replace("I", "ı").str.lower()


def yukle(yol="data/kap.csv.gz"):
    k = pd.read_csv(yol, usecols=["publishDate", "stockCode", "relatedStocks", "title", "summary"])
    k["zaman"] = pd.to_datetime(k.publishDate, format="%d.%m.%Y %H:%M:%S", errors="coerce")
    # Borsa/SPK duyurularında ilgili hisse relatedStocks alanında
    k["hisse"] = (k.stockCode.fillna("") + "," + k.relatedStocks.fillna("")).str.findall(r"[A-Z0-9]{4,6}")
    metin = kucuk(k.title) + " " + kucuk(k.summary)
    for ad, desen in KAT.items():
        k[ad] = metin.str.contains(desen, regex=True)
    k = k.explode("hisse").dropna(subset=["hisse", "zaman"])
    return {h: g.sort_values("zaman") for h, g in k.groupby("hisse")}


def islemler(kap, ad, geri, ilk100=True):
    S = b.SIG[ad] & b.evren & ~b.tv & ~np.isnan(b.a)
    if ilk100:
        S = S & ILK100
    xu = b.XU.to_numpy()
    rows = []
    for j in np.flatnonzero(S.any(0)):
        g = kap.get(b.SEMBOL[j])
        son = -1
        for t in np.flatnonzero(S[:, j]):
            if t <= son or TARIH[t] < pd.Timestamp("2020-01-01") or g is None:
                continue
            son, px = b.cikis(t, j, b.AYAR[ad], 0, "-")
            ret = px / b.c[t, j] - 1
            # yalnız kapanıştan önce (17:50) bilinen bildirimler
            kes = TARIH[t] + pd.Timedelta(hours=17, minutes=50)
            z = g.zaman.to_numpy()
            p = g.iloc[z.searchsorted((kes - pd.Timedelta(days=geri)).to_datetime64()):z.searchsorted(kes.to_datetime64(), "right")]
            rows.append({"yil": TARIH[t].year, "ret": ret,
                         "fazla": ret - (xu[min(son, b.T - 1)] / xu[t] - 1),
                         "bildirim yok": len(p) == 0, **{k: bool(p[k].any()) for k in KAT}})
    return pd.DataFrame(rows)


def main():
    kap = yukle()
    for ad in ("T2", "RSI30"):
        for ilk100, geri in [(e, g) for e in (True, False) for g in (3, 10, 30)]:
            d = islemler(kap, ad, geri, ilk100)
            print(f"\n{ad}, {'ilk 100' if ilk100 else 'tüm hisseler'}, {len(d)} işlem, son {geri} gün. Hücre: işlem sayısı / ort getiri% / endekse göre fazla% (varsa | yoksa)")
            for k in [*KAT, "bildirim yok"]:
                sat = f"{k:28s}"
                for n, x, y in (("2020-23", 2020, 2023), ("2024-26", 2024, 2026)):
                    e = d[d.yil.between(x, y)]
                    v, yok = e[e[k]], e[~e[k]]
                    sat += f"| {n} {len(v)}/{v.ret.mean() * 100:.1f}/{v.fazla.mean() * 100:.1f} vs {yok.fazla.mean() * 100:.1f} "
                print(sat)


if __name__ == "__main__":
    main()
