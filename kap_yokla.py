"""list/main sorgusunun kayıt sınırı ve filtre davranışı. Sonuç data/kap_yoklama.txt'ye."""
import collections
import time

import httpx

URL = "https://www.kap.org.tr/tr/api/disclosure/list/main"
out = []


def cek(a, b, tipler=("IGS", "DDK"), **ek):
    r = httpx.post(URL, json={"fromDate": a, "toDate": b, "memberTypes": list(tipler), **ek}, timeout=90)
    time.sleep(1.5)
    try:
        d = [x["disclosureBasic"] for x in r.json()]
    except Exception:
        out.append(f"{a}-{b} {tipler}: HTTP {r.status_code} {r.text[:200]}")
        return []
    t = sorted(x["publishDate"] for x in d if x.get("publishDate"))
    out.append(f"{a}-{b} {tipler} {ek}: {len(d)} kayıt; sınıf {dict(collections.Counter(x.get('disclosureClass') for x in d))}")
    return d


for yil in (2014, 2022):
    top = sum(len(cek(f"{g:02d}.03.{yil}", f"{g:02d}.03.{yil}")) for g in range(7, 12))
    out.append(f"{yil} tek tek 5 gün toplamı: {top}")
    cek(f"07.03.{yil}", f"11.03.{yil}")
    cek(f"01.03.{yil}", f"31.03.{yil}")
for tip in ("IGS", "DDK", "BDK", "DCS", "YK", "PYS"):
    d = cek("07.03.2022", "07.03.2022", (tip,))
    out.append("  örnek: " + " | ".join(f"{x.get('companyTitle', '')[:30]}:{x.get('stockCode')}:{x.get('relatedStocks')}:{x.get('title', '')[:40]}" for x in d[:4]))
d = cek("07.03.2022", "07.03.2022")
if d:
    out.append(str(d[0]))
    out.append("başlıklar: " + str(collections.Counter(x.get("title") for x in d).most_common(40)))
open("data/kap_yoklama.txt", "w").write("\n".join(out) + "\n")
