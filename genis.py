"""Eski geniş + evrimsel tarama, yeni evrenle (yalnız 5 hisse hariç). Seçim 2012-23, kontrol 2024-26."""
import pickle
import runpy
import sys
import warnings; warnings.filterwarnings("ignore")
import motor

C_ = motor.C
motor.EVREN = C_.notna() & C_.shift(60).notna() & ~motor.pd.Series(C_.columns.isin(["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]), index=C_.columns)
motor.FIYAT = motor.FIYAT[:-1] + (motor.b2(motor.EVREN),)

asama = sys.argv[1]
if asama == "1":
    runpy.run_path("tarama.py", run_name="__main__")
elif asama == "2":
    sys.argv = ["ara.py", "1"]
    runpy.run_path("ara.py", run_name="__main__")
else:
    from ara import *
    g_ = pickle.load(open("/tmp/evrim1.pkl", "rb"))
    aday, say = [], {}
    for g in sorted(g_, key=lambda g: -g_[g][0]):
        k = (g[0], g[5], g[10])
        if k in say or sum(a[0] == g[0] for a in aday) >= 5:
            continue
        say[k] = 1
        aday.append(g)
        if len(aday) == 200:
            break

    def donem(fn, a, b):
        egri, islem = fn(a, b)
        cagr, dd = ozet(egri, 0, b - a)
        return cagr * 100, dd * 100, len(islem) / ((b - a) / 250)

    D = [(T0, T1), (gun_no("2024-01-01"), gun_no("2026-01-01")), (gun_no("2026-01-01"), len(C))]
    olc_ = lambda g: [donem(lambda a, b: kos(g, t0=a, t1=b), a, b) for a, b in D]
    baz = {}
    xu50 = (XU > XU.rolling(50).mean()).to_numpy()
    va = V.rolling(20).mean()

    def ozel(giris, pz, skor, tp, sl, sure):
        return [donem(lambda a, b: sim(*FIYAT, giris, X["yok"], SKOR[skor], pz, 2, tp, sl, 0, sure, False, a, b), a, b) for a, b in D]

    t2 = b2(kes(sma(5), sma(20)) & (V > va))
    hep = np.ones(len(C), bool)
    mcap = pd.read_csv("data/piyasa_degeri.csv").drop_duplicates("sembol").set_index("sembol").piyasa_degeri.reindex(C.columns)
    SKOR["pdeger"] = f2((CF / CF.iloc[-1] * mcap).fillna(0))
    baz["T2 (1.5ATR stop, 20g)"] = ozel(t2, xu50, "mom120", 3, 1.5, 20)
    baz["T2 senin ayar (stopsuz, 30g)"] = ozel(t2, xu50, "mom120", 3, 0, 30)
    baz["RSI30 (3ATR stop)"] = ozel(b2(kes(rsi(14), 30) & (V > va)), hep, "pdeger", 2, 3, 0)
    t2o = baz["T2 (1.5ATR stop, 20g)"]
    sonuc = [(g, olc_(g)) for g in aday]

    def gecer(r, hedef):
        return all(x[0] > y[0] and x[1] > y[1] and x[2] >= .8 * y[2] for x, y in zip(r, hedef))

    fmt = lambda r: " | ".join(f"{x[0]:.0f},{x[1]:.0f} ({x[2]:.0f})" for x in r)
    print("denenen evrim", len(g_), "| dönemler 2012-23 | 2024-25 | 2026  (yıllık,düşüş (işlem/yıl))")
    for k, r in baz.items():
        print(f"{k:30s}", fmt(r))
    print("XU100", [round(((XU.iloc[b - 1] / XU.iloc[a - 1]) ** (250 / (b - a)) - 1) * 100) for a, b in D])
    print("\n2012-23'ün en iyi 8'i (sonraki dönemlerde ne yaptı):")
    for g, r in sonuc[:8]:
        print([GEN[i][v] for i, v in enumerate(g)], fmt(r))
    for ad, h in (("T2", t2o), ("RSI30", baz["RSI30 (3ATR stop)"])):
        gec = [(g, r) for g, r in sonuc if gecer(r, h)]
        print(f"\n200 adaydan üç dönemde de getiri ve düşüşte {ad}'yi geçen: {len(gec)}")
        for g, r in gec[:6]:
            print([GEN[i][v] for i, v in enumerate(g)], fmt(r))
    pickle.dump(sonuc, open("/tmp/genis_sonuc.pkl", "wb"))
