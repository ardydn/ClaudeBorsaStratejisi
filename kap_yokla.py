"""KAP bildirim geçmişi ne kadar geriye gidiyor? Sonuç data/kap_yoklama.txt'ye."""
import datetime as dt
import json

import httpx
from borsapy._providers.kap import KAPProvider

out = []
k = KAPProvider()
for s in ["THYAO", "ASELS", "TBORG", "SASA"]:
    try:
        d = k.get_disclosures(s, limit=100000)
        out.append(f"{s}: {len(d)} bildirim; ilk {d.Date.iloc[-1] if len(d) else '-'}; son {d.Date.iloc[0] if len(d) else '-'}")
    except Exception as e:
        out.append(f"{s}: {type(e).__name__} {e}")
url = "https://www.kap.org.tr/tr/api/disclosure/list/main"
for yil in (2014, 2018, 2022, 2026):
    govde = {"fromDate": f"01.03.{yil}", "toDate": f"31.03.{yil}", "memberTypes": ["IGS", "DDK"], "stockCodes": "THYAO"}
    try:
        r = httpx.post(url, json=govde, timeout=30, headers={"Accept": "application/json"})
        out.append(f"{yil}: HTTP {r.status_code}; {r.text[:700]}")
    except Exception as e:
        out.append(f"{yil}: {type(e).__name__} {str(e)[:200]}")
open("data/kap_yoklama.txt", "w").write(f"{dt.datetime.now():%F %T}\n" + "\n".join(out) + "\n")
