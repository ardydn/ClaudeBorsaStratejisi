"""Kıvanç Özbilgiç'in açık kaynak TradingView kodlarını indirir (başlıktaki lisans notları korunur)."""
import re, time, json, os, html
import httpx

os.makedirs("pine_kivanc", exist_ok=True)
gunluk = []
def log(*a):
    s = " ".join(map(str, a)); print(s, flush=True); gunluk.append(s)

cl = httpx.Client(timeout=30, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-script", "Accept-Language": "en"})

def al(url):
    r = cl.get(url); time.sleep(1.5)
    return r

linkler = {}
for s in range(1, 9):
    url = "https://www.tradingview.com/u/KivancOzbilgic/" + (f"page-{s}/" if s > 1 else "")
    r = al(url)
    bul = re.findall(r'https://www\.tradingview\.com/script/([A-Za-z0-9]{8})(-[^/"?#\\]*)?/', r.text)
    yeni = [k for k, _ in bul if k not in linkler]
    for k, ad in bul:
        if ad or k not in linkler:
            linkler[k] = ad.strip("-")
    log("sayfa", s, r.status_code, len(r.text), "yeni", len(set(yeni)))
    if s == 1:
        for anahtar in ("/script/", "script_id", "scriptId", "chart_url", "PUB", "is_script", "captcha"):
            yer = [m.start() for m in re.finditer(re.escape(anahtar), r.text)]
            log("ANAHTAR", anahtar, len(yer), [r.text[max(0, i - 150):i + 150] for i in yer[:2]])
    if s == 1:
        open("pine_kivanc/_sayfa1_ornek.txt", "w").write(r.text[:3000] + "\n...\n" + "\n".join(sorted(set(re.findall(r'(?:scriptIdPart|script_id_part|PUB[;%]3?B?)[^,]{0,60}', r.text)))[:40]))
    if r.status_code != 200 or not yeni:
        break
log("toplam script linki", len(linkler))

sonuc, hata = [], 0
for i, (kod, ad) in enumerate(linkler.items()):
    r = al(f"https://www.tradingview.com/script/{kod}/")
    if r.status_code in (403, 429):
        log("engellendi", r.status_code, "duruluyor"); break
    m = re.search(r'"(?:scriptIdPart|script_id_part)"\s*:\s*"(PUB;[^"]+)"', r.text) or re.search(r'(PUB;[0-9a-f]{16,}|PUB;\d+)', html.unescape(r.text))
    if i == 0:
        open("pine_kivanc/_script_ornek.txt", "w").write(f"{r.status_code} {len(r.text)}\n" + "\n".join(x for x in re.findall(r'.{0,80}(?:PUB;|PUB%3B|scriptIdPart|script_id_part|pine_id).{0,80}', r.text)[:20]))
    if not m:
        hata += 1; continue
    pid = m.group(1)
    q = al(f"https://pine-facade.tradingview.com/pine-facade/get/{pid.replace(';', '%3B')}/last")
    if q.status_code in (403, 429):
        log("kod servisi engelledi", q.status_code, "duruluyor"); break
    try:
        kaynak = q.json().get("source")
    except Exception:
        kaynak = None
    if not kaynak:
        hata += 1
        if hata <= 3: log("kaynak yok", kod, ad, q.status_code, q.text[:200])
        continue
    dosya = re.sub(r"[^A-Za-z0-9_-]+", "-", ad or kod)[:60] + f"_{kod}.pine"
    open("pine_kivanc/" + dosya, "w").write(kaynak)
    sonuc.append({"kod": kod, "ad": ad, "pid": pid, "dosya": dosya})
log("indirilen", len(sonuc), "alınamayan", hata)
json.dump(sonuc, open("pine_kivanc/_liste.json", "w"), ensure_ascii=False, indent=1)
open("pine_kivanc/_gunluk.txt", "w").write("\n".join(gunluk))
