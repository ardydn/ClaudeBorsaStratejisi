"""9 modelin (3 ufuk x 3 yöntem) ortalama sırası; oynak hisseler dışarıda. Ayarlar sonuca bakılmadan sabit."""
import numpy as np, pandas as pd
src = open("model_sinyal.py").read()
exec(src[:src.index('print("2022-2026, 100 bin')])

topla, say = np.zeros((T, N)), 0
for n in (10, 20, 60):
    for model in ("gbm", "orman", "dogrusal"):
        P = tahmin(n, model, np.ones(len(adlar), bool))
        topla += np.nan_to_num(df(np.where(evren, P, np.nan)).rank(axis=1, pct=True).to_numpy()); say += 1
P = np.where(evren & (topla > 0), topla / say, np.nan)
sakin = np.where((b.a / c) < .054, P, np.nan)
for ad, Q_ in (("topluluk", P), ("topluluk, sakin hisseler (ATR<%5,4)", sakin)):
    for tut in (20, 60):
        for kasa in (2, 5, 10):
            for sart in (False, True):
                p, dd, isl = portfoy(Q_, tut, kasa, sart)
                print(f"{ad:38s} tut {tut} kasa {kasa:2d} {'XU>SMA50' if sart else '        '}: {p:.0f}bin düşüş {dd:.0f}% kazanan {(isl > 0).mean() * 10:.1f}/10 ağır {(isl <= -.15).mean() * 100:.0f}/100 | yıl yıl "
                      + " ".join(f"{v:.0f}" for v in yil_yil(Q_, tut, kasa, sart)), flush=True)
# en yüksek puanlı 5 hissenin sonraki 20 günde endeksi geçme oranı
for ad, Q_ in (("topluluk", P), ("sakin", sakin)):
    w, f = [], []
    for t in range(t2022, T - 20):
        i = np.flatnonzero(~np.isnan(Q_[t]) & evren[t])
        i = i[np.argsort(-Q_[t, i])][:5]
        fazla = cf[t + 20, i] / cf[t, i] - x[t + 20] / x[t]
        mutlak = cf[t + 20, i] / cf[t, i] - 1
        w += list(mutlak > 0); f += list(fazla > 0)
    print(ad, f"ilk 5 hisse, 20 gün sonra: kârda olma %{np.mean(w) * 100:.0f}, endeksi geçme %{np.mean(f) * 100:.0f}")
