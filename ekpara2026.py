"""rapor2026 senaryosu + her ayın ilk işlem günü 50.000 TL (kasalara 25.000'er), Şubat-Aralık."""
from rapor2026 import *


def calistir2(haber, ek=50000.0):
    _, isl = calistir(haber)
    nakit, poz, ay, yatan = [50000.0, 50000.0], [None, None], 1, 100000.0
    for t in range(gun_no("2026-01-01"), len(C)):
        if TARIH[t].month != ay:
            ay = TARIH[t].month
            nakit = [n + ek / 2 for n in nakit]
            yatan += ek
        for k in (0, 1):
            if poz[k] and poz[k][3] == TARIH[t]:
                nakit[k] += poz[k][7]
                poz[k] = None
        for i in isl:
            if i[2] == TARIH[t]:
                k = i[0] - 1
                poz[k] = i[:7] + (nakit[k] * (1 + i[4]),)
                nakit[k] = 0.0
    return [nakit[k] + (poz[k][7] if poz[k] else 0) for k in (0, 1)], yatan


for haber in (True, False):
    deger, yatan = calistir2(haber)
    print(haber, [round(v) for v in deger], round(sum(deger)), "yatan", yatan, "kar", round(sum(deger) - yatan), round(100 * (sum(deger) / yatan - 1), 1))
