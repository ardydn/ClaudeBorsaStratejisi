"""Her T2/RSI30 işlemi için KAP + fiyat (+ varsa çeyreklik kâr) özellikleri."""
import os, re
import numpy as np, pandas as pd
import basabas as b, kap_test as k
from motor import TARIH, C, V, H

ham = pd.read_csv("data/kap.csv.gz", usecols=["publishDate", "stockCode", "relatedStocks", "title", "summary"])
ham["zaman"] = pd.to_datetime(ham.publishDate, format="%d.%m.%Y %H:%M:%S", errors="coerce")
ham["hisse"] = (ham.stockCode.fillna("") + "," + ham.relatedStocks.fillna("")).str.findall(r"[A-Z0-9]{4,6}")
ham = ham.explode("hisse").dropna(subset=["hisse", "zaman", "title"])
ham = ham[ham.hisse.isin(set(b.SEMBOL))].sort_values("zaman").reset_index(drop=True)
metin = k.kucuk(ham.title) + " " + k.kucuk(ham.summary)
BASLIK = list(ham.title.value_counts().head(60).index)
kod = {t: i for i, t in enumerate(BASLIK)}
ham["bk"] = ham.title.map(kod).fillna(-1).astype(int)
# özet metinlerinden en sık 250 kelime
kelimeler = metin.str.findall(r"[a-zçğıöşü]{4,}")
sayim = pd.Series([w for ws in kelimeler for w in set(ws)]).value_counts()
KEL = [w for w in sayim.index if w not in ("hakkında", "ilişkin", "bildirimi", "tarihli", "şirketimiz")][:250]
kk = {w: i for i, w in enumerate(KEL)}
ham["kel"] = [[kk[w] for w in set(ws) if w in kk] for ws in kelimeler]
pas = ham.title.eq("Pay Alım Satım Bildirimi")
ham["ic_al"] = pas & metin.str.contains(r"\balım|\balış") & ~metin.str.contains("satış|satım bildirimi alış")
ham["ic_sat"] = pas & metin.str.contains("satış")
rutin = ham.title.str.contains("Devre Kesici|BISTECH|Endeks|Varant|Kira Sertifika|Borçlanma")
G = {h: g for h, g in ham.assign(rutin=rutin).groupby("hisse")}

xu = b.XU.to_numpy()
cf = b.cf
ret = pd.DataFrame(cf).pct_change().to_numpy()
xret = pd.Series(xu).pct_change().to_numpy()
asiri = ret - xret[:, None]
tarih64 = TARIH.to_numpy()
r20 = (C / C.shift(20) - 1).to_numpy()
r120 = (C / C.shift(120) - 1).to_numpy()
tepe = (C / H.rolling(250, min_periods=60).max()).to_numpy()
hk = (V / V.rolling(20).mean()).to_numpy()
atrp = b.a / b.c
tl = (C * V).rolling(60, min_periods=20).median().rank(axis=1, pct=True).to_numpy()
xu50 = (xu / pd.Series(xu).rolling(50).mean()).to_numpy()
gun = np.timedelta64(1, "D")

# Çeyreklik kâr: açıklanma tarihi KAP'taki finansal rapordan
CEYREK = {}
if os.path.exists("data/ceyrek.csv.gz"):
    q = pd.read_csv("data/ceyrek.csv.gz")
    ad = k.kucuk(q.kalem)
    q["tur"] = np.select([ad.str.contains("ana ortaklık"), ad.str.contains("dönem") & ad.str.contains("net|kar|kâr"),
                          ad.str.contains("satış gelir|hasılat"), ad.str.contains("faaliyet kar")], ["ana", "kar", "satis", "faal"], "")
    q = q[q.tur != ""].dropna(subset=["deger"])
    nums = q.donem.str.findall(r"\d+")
    q["yil"], q["ay"] = nums.str[0].astype(int), nums.str[1].astype(int) * 3  # donem "2025Q2" biçiminde
    q = q.drop_duplicates(["sembol", "tur", "yil", "ay"])
    for (s, tur), g in q.groupby(["sembol", "tur"]):
        CEYREK.setdefault(s, {})[tur] = {(y, m): float(v) for y, m, v in zip(g.yil, g.ay, g.deger)}


def donem_of(z):
    z = pd.Timestamp(z)
    return (z.year - 1, 12) if z.month <= 3 else (z.year, 3 if z.month <= 6 else 6 if z.month <= 9 else 9)


def ceyreklik(seri, y, m):
    v = seri.get((y, m))
    if v is None or m == 3:
        return v
    once = seri.get((y, m - 3))
    return None if once is None else v - once


def kar_ozellik(s, z_rapor):
    y, m = donem_of(z_rapor)
    d = CEYREK.get(s, {})
    out = {}
    for ad, tur in (("kar", "ana"), ("faal", "faal"), ("satis", "satis")):
        seri = d.get(tur) or (d.get("kar", {}) if tur == "ana" else {})
        a, o = ceyreklik(seri, y, m), ceyreklik(seri, y - 1, m)
        if a is None or o is None or abs(a) + abs(o) == 0:
            out[f"{ad}_degisim"] = np.nan
        else:
            out[f"{ad}_degisim"] = (a - o) / (abs(a) + abs(o))
        if ad == "kar":
            out["zararda"] = np.nan if a is None else float(a < 0)
            out["kara_gecti"] = np.nan if a is None or o is None else float(a > 0 > o)
            out["zarara_dustu"] = np.nan if a is None or o is None else float(a < 0 < o)
    return out


def idx(t):
    return (TARIH[t] + pd.Timedelta(hours=17, minutes=50)).to_datetime64()


def ozellik(t, j):
    s = b.SEMBOL[j]
    g = G.get(s)
    r = {"f_r20": r20[t, j], "f_r120": r120[t, j], "f_tepe": tepe[t, j], "f_hacim": hk[t, j], "f_atr": atrp[t, j], "f_tl": tl[t, j], "f_xu50": xu50[t]}
    if g is None:
        return r
    z = g.zaman.to_numpy()
    simdi = idx(t)
    son = z.searchsorted(simdi, "right")
    bas = lambda n: z.searchsorted(simdi - n * gun)
    bk = g.bk.to_numpy()
    for n in (3, 10, 30, 90):
        say = np.bincount(bk[bas(n):son][bk[bas(n):son] >= 0], minlength=len(BASLIK))
        for i in np.flatnonzero(say):
            r[f"k_b{i}_{n}"] = say[i]
    for n in (10, 30):
        for ws in g.kel.iloc[bas(n):son]:
            for w in ws:
                r[f"k_w{w}_{n}"] = 1
        r[f"k_icAl{n}"] = g.ic_al.iloc[bas(n):son].sum()
        r[f"k_icSat{n}"] = g.ic_sat.iloc[bas(n):son].sum()
    r["k_yogunluk"] = (son - bas(30)) / max((son - bas(365)) / 12, 1)
    # haber tepkisi: rutin olmayan bildirim gelen günlerde piyasaya göre hareket
    tepki = []
    for zz in z[bas(10):son][~g.rutin.to_numpy()[bas(10):son]]:
        u = tarih64.searchsorted((zz - np.timedelta64(18, "h")).astype("datetime64[D]") + gun)  # 18:00 sonrası -> ertesi gün
        if u <= t and not np.isnan(asiri[u, j]):
            tepki.append((u, asiri[u, j]))
    tekil = dict(tepki)
    r["k_tepki10"] = sum(tekil.values()) if tekil else 0.0
    fr = z[:son][bk[:son] == kod.get("Finansal Rapor", -9)]
    if len(fr):
        zr = fr[-1]
        r["q_gun"] = (simdi - zr) / gun
        u = tarih64.searchsorted((zr - np.timedelta64(18, "h")).astype("datetime64[D]") + gun)
        r["q_tepki"] = float(np.nansum(asiri[u:min(u + 2, t + 1), j]))
        r.update({f"q_{a}": v for a, v in kar_ozellik(s, zr).items()})
        gecen = z[(bk == kod.get("Finansal Rapor", -9)) & (z > simdi - 365 * gun) & (z <= simdi - 345 * gun)]
        r["q_bilanco_yakin"] = float(len(gecen) > 0)
    return r


def islemler(ad):
    S = b.SIG[ad] & b.evren & ~b.tv & ~np.isnan(b.a)
    rows = []
    for j in np.flatnonzero(S.any(0)):
        son = -1
        for t in np.flatnonzero(S[:, j]):
            if t <= son or TARIH[t] < pd.Timestamp("2020-01-01"):
                continue
            son, px = b.cikis(t, j, b.AYAR[ad], 0, "-")
            r = {"sembol": b.SEMBOL[j], "tarih": TARIH[t], "acik": son >= b.T, "ilk100": bool(k.ILK100[t, j]),
                 "ret": px / b.c[t, j] - 1, "fazla": px / b.c[t, j] - 1 - (xu[min(son, b.T - 1)] / xu[t] - 1)}
            for n in (5, 20, 60):
                r[f"fazla{n}"] = cf[t + n, j] / cf[t, j] - xu[t + n] / xu[t] if t + n < b.T else np.nan
            r.update(ozellik(t, j))
            rows.append(r)
    return pd.DataFrame(rows).sort_values("tarih").reset_index(drop=True)


if __name__ == "__main__":
    for ad in ("T2", "RSI30"):
        d = islemler(ad)
        d.to_pickle(f"/tmp/ozellik_{ad}.pkl")
        print(ad, d.shape, "kâr verisi olan:", int(d.get("q_kar_degisim", pd.Series(dtype=float)).notna().sum()))
