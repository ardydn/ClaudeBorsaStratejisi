"""Stoplu T2 (20 gün): hedef ve stop ATR katları."""
import numpy as np
exec(open("basabas.py").read().split("rng = np.random")[0])
D = [("2012-23", gun_no("2012-01-01"), gun_no("2024-01-01")), ("2024-25", gun_no("2024-01-01"), gun_no("2026-01-01")), ("2026", gun_no("2026-01-01"), T)]
S = SIG["T2"] & evren & ~tv & ~np.isnan(a)
RAST = [np.random.default_rng(k).random(C.shape) for k in range(20)]
print("hedef/stop | dönem: yıllık,düşüş ; rastgele yıllık ; işlem başı% / kazanan% / stop olan%")
for tp in (2, 3):
    for sl in (1.5, 2, 3, 0):
        memo = {}
        def ex(t, j):
            if (t, j) not in memo:
                memo[t, j] = cikis(t, j, (tp, False, sl, 20, False), 0, "-")
            return memo[t, j]
        out = f"{tp}/{sl or 'yok'}"
        for n, x, y in D:
            p = portfoy(S, PUAN["T2"], ex, x, y)
            r = np.median([portfoy(S, q, ex, x, y)[0] for q in RAST])
            g, st = [], []
            for j in np.flatnonzero(S[x:y].any(0)):
                son = -1
                for t in np.flatnonzero(S[x:y, j]) + x:
                    if t > son:
                        son, px = ex(t, j)
                        g.append(px / c[t, j] - 1); st.append(bool(sl) and px <= c[t, j] - sl * a[t, j])
            g = np.array(g)
            out += f" | {p[0]:.0f},{p[1]:.0f} ; {r:.0f} ; {g.mean()*100:.1f}/{(g>0).mean()*100:.0f}/{np.mean(st)*100:.0f}"
        print(out, flush=True)
