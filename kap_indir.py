"""KAP bildirim geçmişi (Aralık 2019-bugün), gün gün. Sonuç: data/kap.csv.gz"""
import csv
import datetime as dt
import gzip
import time

import httpx

URL = "https://www.kap.org.tr/tr/api/disclosure/list/main"
ALAN = ["publishDate", "stockCode", "relatedStocks", "disclosureClass", "disclosureType",
        "disclosureCategory", "title", "summary", "disclosureIndex"]
gun, son = dt.date(2019, 12, 1), dt.date.today()
hata, sayilar = [], []
with httpx.Client(timeout=90) as c, gzip.open("data/kap.csv.gz", "wt", newline="") as f:
    w = csv.DictWriter(f, ALAN, extrasaction="ignore")
    w.writeheader()
    while gun <= son:
        g = f"{gun:%d.%m.%Y}"
        for deneme in range(4):
            try:
                r = c.post(URL, json={"fromDate": g, "toDate": g, "memberTypes": ["IGS", "DDK"]})
                r.raise_for_status()
                d = [x["disclosureBasic"] for x in r.json()]
                w.writerows(d)
                sayilar.append((len(d), g))
                break
            except Exception as e:
                time.sleep(20 * (deneme + 1))
        else:
            hata.append(g)
            if len(hata) > 30:
                raise SystemExit("Çok fazla hata, duruyorum: " + " ".join(hata))
        gun += dt.timedelta(1)
        time.sleep(1)
# Aynı en yüksek sayı çok tekrar ediyorsa sunucu sonucu kırpıyor demektir
with open("data/kap_ozet.txt", "w") as f:
    f.write(f"gün {len(sayilar)}, kayıt {sum(n for n, _ in sayilar)}\nen dolu günler {sorted(sayilar)[-10:]}\nhatalı {hata}\n")
