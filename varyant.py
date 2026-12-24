"""B üzerinde değişiklik testleri: kâr al, zarar kes, kademeli ekleme, sahte sinyal filtreleri."""
from ara import *

f = lambda df: df.to_numpy(float)
c, cf, o, h = f(C), f(CF), f(O), f(H)
atr, taban, tavan = f(ATR), TABAN.to_numpy(bool), TAVAN.to_numpy(bool)
s5, s10, s20 = sma(5), sma(10), sma(20)
ust = f((s20 + 2 * C.rolling(20).std()).shift())  # dünkü üst bant = gün içi limit emir
xu_ok = (XU > XU.rolling(50).mean()).to_numpy()
temel = EVREN & (R > 0) & (sma(100) > sma(100).shift(20)) & (C > sma(200))
kesisim = kes(s5, s20)
s10n, mom = f(s10), f((CF / CF.shift(60)).fillna(0))


def kos2(a, b, giris=None, tp=("atr", 6), stop=1.5, iz=3, sma_cik=True, ekle=0):
    """ekle>0: yuvanın yarısıyla girilir, alış*(1-ekle) kapanışında diğer yarı eklenir."""
    g = b2(temel & kesisim) if giris is None else giris
    nakit, poz, egri, islem = 1.0, [], [], []
    for t in range(a, b):
        satilan = set()
        for p in list(poz):
            j = p["j"]
            if np.isnan(c[t, j]):
                continue
            fiyat = None
            hedef = None
            if tp and tp[0] == "atr":
                hedef = p["ilk"] + tp[1] * p["atr"]
            elif tp and tp[0] == "bb" and ust[t, j] > p["ort"]:
                hedef = ust[t, j]
            if t > p["gun"] and hedef is not None and h[t, j] >= hedef:
                fiyat = max(o[t, j], hedef)
            elif t > p["gun"]:
                p["tepe"] = max(p["tepe"], c[t, j])
                if ((sma_cik and c[t, j] < s10n[t, j]) or (stop and c[t, j] <= p["ilk"] - stop * p["atr"])
                        or (iz and c[t, j] <= p["tepe"] - iz * atr[t, j])):
                    p["bekle"] = True
                if p["bekle"] and not taban[t, j]:
                    fiyat = c[t, j]
            if fiyat is not None:
                nakit += p["adet"] * fiyat
                islem.append(fiyat / p["ort"] - 1)
                poz.remove(p)
                satilan.add(j)
            elif ekle and p["kalan"] > 0 and not p["bekle"] and c[t, j] <= p["ilk"] * (1 - ekle) and not taban[t, j]:
                tutar = min(p["kalan"], nakit)
                yeni = tutar / c[t, j]
                p["ort"] = (p["ort"] * p["adet"] + tutar) / (p["adet"] + yeni)
                p["adet"] += yeni
                p["kalan"] = 0
                nakit -= tutar
        if xu_ok[t]:
            while len(poz) < 2:
                elde = {p["j"] for p in poz}
                ad = [j for j in np.flatnonzero(g[t]) if j not in elde and j not in satilan and not tavan[t, j]]
                if not ad:
                    break
                j = max(ad, key=lambda k: mom[t, k])
                ozk = nakit + sum(p["adet"] * cf[t, p["j"]] for p in poz)
                ayrilan = sum(p["kalan"] for p in poz)  # ekleme için ayrılmış para
                yuva = min(nakit - ayrilan, ozk / 2)
                if yuva <= 1e-9:
                    break
                tutar = yuva / 2 if ekle else yuva
                poz.append(dict(j=j, adet=tutar / c[t, j], ilk=c[t, j], ort=c[t, j], atr=atr[t, j], tepe=c[t, j],
                                gun=t, bekle=False, kalan=yuva - tutar))
                nakit -= tutar
        egri.append(nakit + sum(p["adet"] * cf[t, p["j"]] for p in poz))
    return np.array(egri), np.array(islem)


DONEM = [("2012-23", T0, T1), ("2024-25", gun_no("2024-01-01"), gun_no("2026-01-01")), ("2026", gun_no("2026-01-01"), len(C))]


def satir(ad, **kw):
    s = f"{ad:34s}"
    for etiket, a, b in DONEM:
        e, r = kos2(a, b, **kw)
        cagr, dd = ozet(e, 0, b - a)
        deger = e[-1] - 1 if etiket == "2026" else cagr
        s += f"| {deger * 100:5.0f} {dd * 100:4.0f} {100 * (r > 0).mean():3.0f} {len(r):4d} "
    print(s, flush=True)


if __name__ == "__main__":
    e, r = kos2(DONEM[2][1], len(C))
    g = pickle.load(open("/tmp/secim.pkl", "rb"))["B (düşüş<=%30)"]
    e0, i0 = kos(g, t0=DONEM[2][1], t1=len(C))
    print("kontrol (yeni motor / eski motor):", round(e[-1], 4), len(r), "/", round(e0[-1], 4), len(i0))
    print("sütunlar: getiri%(2026 toplam, diğerleri yıllık) düşüş% kazanan% işlem")
    print(f"{'':34s}| {'2012-23':18s}| {'2024-25':18s}| 2026")
    satir("B (mevcut: 6ATR, stop 1.5ATR)")
    for ad, kw in (("kar al 2 ATR", dict(tp=("atr", 2))), ("kar al 3 ATR", dict(tp=("atr", 3))),
                   ("kar al 4 ATR", dict(tp=("atr", 4))), ("kar al Bollinger üst", dict(tp=("bb",))),
                   ("kar al yok", dict(tp=None)), ("zarar kes yok", dict(stop=0)), ("zarar kes 1 ATR", dict(stop=1)),
                   ("zarar kes 2.5 ATR", dict(stop=2.5)),
                   ("-10'da ekle (stop yok)", dict(ekle=0.10, stop=0, iz=0)),
                   ("-10'da ekle, sadece 6ATR/SMA10", dict(ekle=0.10, stop=0)),
                   ("-10'da ekle, SMA10 çıkışı yok", dict(ekle=0.10, stop=0, iz=0, sma_cik=False)),
                   ("-10'da ekle, BB, SMA10 çıkışı yok", dict(ekle=0.10, stop=0, iz=0, sma_cik=False, tp=("bb",)))):
        satir(ad, **kw)
    vo = V / V.rolling(20).mean().shift()
    iki_gun = kesisim.shift(1, fill_value=False) & (s5 > s20)
    for ad, m in (("filtre: hacim > ortalama", temel & kesisim & (vo > 1)),
                  ("filtre: hacim > 1.5x", temel & kesisim & (vo > 1.5)),
                  ("filtre: mum üst %30'da kapanış", temel & kesisim & ((C - L) > 0.7 * (H - L))),
                  ("filtre: RSI14 > 50", temel & kesisim & (rsi(14) > 50)),
                  ("filtre: RSI14 < 70", temel & kesisim & (rsi(14) < 70)),
                  ("filtre: SMA20 yükseliyor", temel & kesisim & (s20 > s20.shift())),
                  ("filtre: ertesi gün teyit", temel & iki_gun)):
        satir(ad, giris=b2(m))
