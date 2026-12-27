"""N mum sonra stopu giriş fiyatına çekmek: RSI30, T2, T4. mod A: kapanış <= giriş ise sat; mod B: giriş üstüne çıkınca gün içi stop."""
import numpy as np, pandas as pd, motor
from motor import C, CF, O, H, L, V, ATR, TABAN, TAVAN, XU, SEMBOL, kes, sma, rsi, gun_no

ele = ["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]
evren = (C.notna() & (V > 0)).to_numpy() & ~np.isin(SEMBOL, ele)[None, :]
va = V.rolling(20, min_periods=20).mean()
s5, s20, s50 = sma(5), sma(20), sma(50)
xu_ok = (XU > XU.rolling(50).mean()).to_numpy()[:, None]
hacimli = (V > va).to_numpy()
cross = kes(s5, s20).to_numpy()
SIG = {
    "RSI30": kes(rsi(14), 30).to_numpy() & hacimli,
    "T2": cross & hacimli & xu_ok,
    "T4": cross & (C > 0.9 * H.rolling(250, min_periods=250).max()).to_numpy() & (C > s50).to_numpy() & xu_ok,
}
bb = (s20 + 2 * C.rolling(20).std(ddof=0)).shift().to_numpy()
mc = pd.read_csv("data/piyasa_degeri.csv").set_index("sembol")
mc = mc[mc.columns[0]].reindex(SEMBOL).fillna(0).to_numpy()
PUAN = {"RSI30": np.broadcast_to(mc, C.shape), "T2": (C / C.shift(120) - 1).fillna(-9).to_numpy(), "T4": (V / va).fillna(0).to_numpy()}
# hedef ATR, bant takibi, stop ATR, en fazla gün, SMA5 altında sat
AYAR = {"RSI30": (2, True, 0, 0, False), "T2": (3, False, 0, 30, False), "T4": (6, False, 1.5, 15, True)}
c, o, h, l, a, cf, tb, tv, s5_ = (x.to_numpy() for x in (C, O, H, L, ATR, CF, TABAN, TAVAN, s5))
T = len(C)


def cikis(t0, j, ayar, N, mod):
    tp, bant, sl, sure, sma5 = ayar
    al, at = c[t0, j], a[t0, j]
    for t in range(t0 + 1, T):
        if np.isnan(c[t, j]):
            continue
        hed = al + tp * at
        if bant and not np.isnan(bb[t, j]):
            hed = min(hed, bb[t, j])
        if mod == "B" and N and t - t0 >= N and cf[t - 1, j] > al and l[t, j] <= al and not tb[t, j]:
            return t, min(o[t, j], al)
        if h[t, j] >= hed:
            return t, max(o[t, j], hed)
        if not tb[t, j]:
            v = c[t, j]
            if ((mod == "A" and N and t - t0 >= N and v <= al) or (sl and v <= al - sl * at)
                    or (sure and t - t0 >= sure) or (sma5 and v < s5_[t, j])):
                return t, v
    return T, cf[T - 1, j]


D = [("2012-19", "2012-01-01", "2020-01-01"), ("2020-23", "2020-01-01", "2024-01-01"),
     ("2024-25", "2024-01-01", "2026-01-01"), ("2026", "2026-01-01", None)]
D = [(n, gun_no(x), gun_no(y) if y else T) for n, x, y in D]


def portfoy(S, puan, ex, t0, t1):
    nakit, poz = [.5, .5], [None, None]
    egri = []
    for t in range(t0, t1):
        satilan = set()
        for k in range(2):
            if poz[k] and poz[k][1] == t:
                nakit[k] = poz[k][2] * poz[k][3]
                satilan.add(poz[k][0]); poz[k] = None
        if None in poz:
            ad = np.flatnonzero(S[t])
            for j in ad[np.argsort(-puan[t, ad])]:
                if None not in poz:
                    break
                if j in satilan or any(p and p[0] == j for p in poz):
                    continue
                k = poz.index(None)
                x, px = ex(t, j)
                poz[k] = (j, x, nakit[k] / c[t, j], px); nakit[k] = 0
        egri.append(sum(nakit) + sum(p[2] * cf[t, p[0]] for p in poz if p))
    e = np.array(egri)
    return (e[-1] ** (250 / len(e)) - 1) * 100, (e / np.maximum.accumulate(np.maximum(e, 1)) - 1).min() * 100



def main():
    rng = np.random.default_rng(0)
    RAST = [rng.random(C.shape) for _ in range(20)]
    for ad, sig in SIG.items():
        S = sig & evren & ~tv & ~np.isnan(a)
        print(f"\n{ad}: mod N | dönem: işlem başı ort%/kazanma%/başabaşta çıkan% ; portföy yıllık,düşüş ; rastgele sıra yıllık,düşüş")
        for mod, N in [("-", 0)] + [(m, n) for m in "AB" for n in (1, 2, 3, 5, 7, 10, 15, 20) if not (ad == "T4" and n >= 15)]:
            memo = {}

            def ex(t, j):
                if (t, j) not in memo:
                    memo[t, j] = cikis(t, j, AYAR[ad], N, mod)
                return memo[t, j]

            out = f"{mod}{N:<3d}"
            for n, x, y in D:
                # tüm sinyaller (hisse başına üst üste binmeden), sıralama şansından bağımsız
                g = []
                for j in np.flatnonzero(S[x:y].any(0)):
                    son = -1
                    for t in np.flatnonzero(S[x:y, j]) + x:
                        if t > son:
                            son, px = ex(t, j)
                            g.append(px / c[t, j] - 1)
                g = np.array(g)
                p = portfoy(S, PUAN[ad], ex, x, y)
                r = np.median([portfoy(S, q, ex, x, y) for q in RAST], axis=0)
                out += f"| {g.mean()*100:.1f}/{(g>0).mean()*100:.0f}/{(np.abs(g)<.005).mean()*100:.0f} ; {p[0]:.0f},{p[1]:.0f} ; {r[0]:.0f},{r[1]:.0f} "
            print(out, flush=True)


if __name__ == "__main__":
    main()
