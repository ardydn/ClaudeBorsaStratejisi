"""2026 senaryosu: evren son 60 günde TL hacmi ilk 100 (+ adı geçen hisseler hariç); öncelik piyasa değeri."""
import contextlib
import io
import runpy

import rapor2026 as r
from motor import *

HARIC = ["QNBTR", "QNBFK", "KENT", "KLNMA", "ISBTR"]
eski = r.sinyal.copy()
yeni = (kes(rsi(14), 30) & (V > V.rolling(20).mean()) & EVREN).to_numpy(bool).copy()
yeni[:, [SEMBOL.index(s) for s in HARIC]] = False
r.sinyal = yeni
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("ekpara2026.py")
ek = g["calistir2"]
ek.__globals__["calistir"] = r.calistir

a = gun_no("2026-01-01")
elenen = sorted({SEMBOL[j] for t, j in zip(*np.nonzero(eski[a:] & ~yeni[a:]))})
tl = (C * V).iloc[a:].median()
print("elenen sinyal hisseleri:", [(s, round(tl[s] / 1e6)) for s in elenen])
for haber in (True, False):
    deger, isl = r.calistir(haber)
    d2, yatan = ek(haber)
    k = np.array([i[4] for i in isl])
    print(f"haber={haber} | 100bin -> {sum(deger):,.0f} ({deger[0]:,.0f}+{deger[1]:,.0f}) islem {len(isl)} kazanan {(k > 0).sum()} | aylik ekli {sum(d2):,.0f} / {yatan:,.0f}")
    for i in isl:
        print("  ", i[0], i[1], f"{i[2]:%d.%m}", f"{i[3]:%d.%m}" if i[3] is not None else "acik", f"{i[4] * 100:+.1f}", f"{i[6]:+,.0f}")
