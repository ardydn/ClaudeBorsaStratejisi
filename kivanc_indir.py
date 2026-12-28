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

# Profil sayfası listeyi JavaScript ile yüklüyor; açık script arama servisi kullanılır
ARAMA = ["KivancOzbilgic", "Kivanc", "SuperTrend", "AlphaTrend", "MOST", "OTT", "PMax", "Profit Maximizer", "TOTT", "SOTT", "HOTT", "LOTT",
         "Trend Magic", "Tillson", "T3", "VAR", "VIDYA", "Range Filter", "Chandelier", "Follow Line", "Stochastic", "RSI", "MACD", "Moving Average",
         "CCI", "ADX", "ATR", "Bollinger", "Fibonacci", "Pivot", "Ichimoku", "WaveTrend", "Fisher", "Volume", "VWAP", "SSL", "Hull", "Zero Lag",
         "Kaufman", "Kijun", "Donchian", "Keltner", "Momentum", "Oscillator", "Trend", "Cross", "Signal", "Divergence", "Channel", "Strategy"]
linkler, ornek = {}, False
for terim in ARAMA:
    for offset in (0,):
        r = al("https://www.tradingview.com/pubscripts-suggest-json/?search=" + terim.replace(" ", "%20"))
        if r.status_code in (403, 429):
            log("arama engellendi", r.status_code); break
        try:
            liste = r.json().get("results", [])
        except Exception:
            log("arama JSON değil", terim, r.status_code, r.text[:200]); continue
        if not ornek and liste:
            log("ÖRNEK", json.dumps(liste[0])[:700]); ornek = True
        for x in liste:
            yazar = (x.get("author") or {}).get("username", "")
            if yazar.lower() == "kivancozbilgic":
                linkler[x["scriptIdPart"]] = x
log("toplam script", len(linkler))

sonuc, hata = [], 0
for pid, x in linkler.items():
    ad = x.get("scriptName", pid)
    q = al(f"https://pine-facade.tradingview.com/pine-facade/get/{pid.replace(';', '%3B')}/last")
    if q.status_code in (403, 429):
        log("kod servisi engelledi", q.status_code, "duruluyor"); break
    try:
        kaynak = q.json().get("source")
    except Exception:
        kaynak = None
    if not kaynak:
        hata += 1
        if hata <= 5: log("kaynak yok", ad, q.status_code, q.text[:200])
        continue
    dosya = re.sub(r"[^A-Za-z0-9_-]+", "-", ad)[:60] + f"_{len(sonuc):03d}.pine"
    open("pine_kivanc/" + dosya, "w").write(kaynak)
    sonuc.append({"ad": ad, "pid": pid, "dosya": dosya, "begeni": x.get("agreeCount"), "erisim": x.get("access")})
log("indirilen", len(sonuc), "alınamayan", hata)
json.dump(sonuc, open("pine_kivanc/_liste.json", "w"), ensure_ascii=False, indent=1)
open("pine_kivanc/_gunluk.txt", "w").write("\n".join(gunluk))
