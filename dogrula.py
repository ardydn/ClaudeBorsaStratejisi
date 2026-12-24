"""B stratejisinin 2024-26 işlemlerini motordan bağımsız olarak tek tek kontrol eder."""
import pickle

from ara import *

g = pickle.load(open("/tmp/secim.pkl", "rb"))["B (düşüş<=%30)"]
_, islem = kos(g, t0=gun_no("2024-01-01"), t1=len(C))
s5, s10, s20, s100, s200 = (C.rolling(n).mean() for n in (5, 10, 20, 100, 200))
xu_ok = XU > XU.rolling(50).mean()
hata = []
for j, gi, ci, r, *_ in islem:
    j, gi, ci = int(j), int(gi), int(ci)
    s, c = SEMBOL[j], C[SEMBOL[j]]
    kosul = [s5[s].iat[gi] > s20[s].iat[gi], s5[s].iat[gi - 1] <= s20[s].iat[gi - 1], c.iat[gi] > c.iat[gi - 1],
             s100[s].iat[gi] > s100[s].iat[gi - 20], c.iat[gi] > s200[s].iat[gi], xu_ok.iat[gi], EVREN[s].iat[gi]]
    alis, a0, tepe, cikis, bekle = c.iat[gi], ATR[s].iat[gi], c.iat[gi], None, False
    for t in range(gi + 1, len(C)):
        if np.isnan(c.iat[t]):
            continue
        if H[s].iat[t] >= alis + 6 * a0:
            cikis = (t, max(O[s].iat[t], alis + 6 * a0)); break
        tepe = max(tepe, c.iat[t])
        bekle |= bool(c.iat[t] < s10[s].iat[t] or c.iat[t] <= alis - 1.5 * a0 or c.iat[t] <= tepe - 3 * ATR[s].iat[t])
        if bekle and not TABAN[s].iat[t]:
            cikis = (t, c.iat[t]); break
    if not all(kosul) or cikis is None or cikis[0] != ci or abs(cikis[1] / alis - 1 - r) > 1e-9:
        hata.append((s, str(TARIH[gi].date()), kosul, cikis, ci, r))
print(len(islem), "kapanan islem,", len(hata), "uyumsuz", hata[:3])
for j, gi, ci, r in islem[-6:]:
    print(SEMBOL[int(j)], TARIH[int(gi)].date(), TARIH[int(ci)].date(), f"{r * 100:.1f}%")
