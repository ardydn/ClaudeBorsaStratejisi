"""AlphaTrend2.pine ve BIST_strateji.pine (T2 endeks çıkışı) işlemlerini Python testiyle karşılaştırır (PineTS)."""
import json, subprocess
import numpy as np, pandas as pd
import karsilastir as K
import basabas as b
from motor import C, O, H, L, V, TARIH, SEMBOL

ms = TARIH.as_unit("ms").asi8
xs = ",".join(str(t) for t, f in zip(ms, K.xu50ust) if f)
TAKLIT = f'str.contains("{xs}", str.tostring(time))'
ISTEK = 'request.security("BIST:XU100", "D", close > ta.sma(close, 50))'
ek = {"a2": '\nplot(al ? 1 : 0, "al")\nplot(islem, "n")\nplot(kasa, "k")\n', "t2": '\nplot(tYeni ? 1 : 0, "al")\nplot(t.islem, "n")\nplot(t.kasa, "k")\n'}
for ad, dosya in (("a2", "AlphaTrend2.pine"), ("t2", "BIST_strateji.pine")):
    kod = open(dosya).read()
    assert ISTEK in kod
    if ad == "a2":
        xst = ",".join(str(t) for t, f in zip(ms, K.xu_yon == 1) if f)
        kod = kod.replace('request.security("BIST:XU100", "D", f_xu())', f'(str.contains("{xst}", str.tostring(time)) ? 1 : -1)')
    open(f"/tmp/pine/{ad}.pine", "w").write(kod.replace(ISTEK, TAKLIT) + ek[ad])

sec = ["THYAO", "TBORG", "ISDMR", "ASELS", "AKBNK", "BIMAS", "EREGL", "FROTO", "KCHOL", "SISE", "TUPRS", "SASA", "HEKTS", "TOASO", "ARCLK", "DOAS"]
sec += list(np.random.default_rng(1).choice([s for s in SEMBOL if s not in sec], 40, replace=False))

# Python referansı: evren ve tavan süzgeci olmadan, hisse başına işlem sırası
K.evren = (C.notna() & (V > 0)).to_numpy()
K.tv = np.zeros(C.shape, bool)
import sys
if "tabansiz" in sys.argv:  # Pine taban kilidini bilmez: farkın kaynağını ayırmak için
    K.tb = np.zeros(C.shape, bool)
    b.tb = K.tb
_, ex_a = K.alpha(0.5, "st", 3.0, "hacim+sma50")
S_a = K.al_sinyali(K.alpha_yuk(0.5) & (K.xu_yon == 1)[:, None]) & K.hacim & K.sma50ust
_, ex_t = K.sabit("T2", True)
S_t = b.SIG["T2"] & K.evren & ~np.isnan(b.a)
bas = b.gun_no("2015-01-01")
veri, ref = {}, {}
for s in sec:
    j = SEMBOL.index(s)
    df = pd.DataFrame({"openTime": ms, "closeTime": ms + 86399999, "open": O[s], "high": H[s], "low": L[s], "close": C[s], "volume": V[s]}, index=TARIH).dropna()
    df = df[df.volume > 0]
    if len(df) < 120:
        continue
    veri[s] = df.to_dict("records")
    for ad, S, ex in (("a2", S_a, ex_a), ("t2", S_t, ex_t)):
        giris, son, n, k = [], -1, 0, 1.0
        for t in np.flatnonzero(S[:, j]):
            if t <= son or t < bas:
                continue
            son, px = ex(t, j)
            giris.append(int(ms[t]))
            if son < b.T:
                n += 1
                k *= px / b.c[t, j]
        ref[ad, s] = (giris, n, k)
json.dump(veri, open("/tmp/pine/v.json", "w"))
open("/tmp/pine/d2.cjs", "w").write("""const fs=require('fs');const {PineTS}=require('pinets');
(async()=>{const all=JSON.parse(fs.readFileSync('v.json'));const out={};
for(const ad of ['a2','t2']){const code=fs.readFileSync(ad+'.pine','utf8');out[ad]={};
for(const [s,d] of Object.entries(all)){const c=await new PineTS(d).run(code);const g=k=>c.plots[k].data.map(x=>Number(x.value));
out[ad][s]={al:g('al').map((v,i)=>v>0?d[i].openTime:0).filter(x=>x),n:g('n').at(-1),k:g('k').at(-1)};}}
fs.writeFileSync('d2out.json',JSON.stringify(out));})().catch(e=>{console.log('HATA',e.stack);process.exit(1)});""")
r = subprocess.run(["node", "d2.cjs"], cwd="/tmp/pine", capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
out = json.load(open("/tmp/pine/d2out.json"))
for ad in ("a2", "t2"):
    topl = ortak = pine = 0
    farkli = []
    for s in veri:
        g, n, k = ref[ad, s]
        p = out[ad][s]
        topl += len(g); pine += len(p["al"]); ortak += len(set(g) & set(p["al"]))
        if set(g) != set(p["al"]) or abs(p["k"] / k - 1) > .02:
            farkli.append((s, len(g), len(p["al"]), len(set(g) ^ set(p["al"])), round(k, 2), round(p["k"], 2)))
    print(ad, f"hisse {len(veri)} | Python alış {topl}, Pine alış {pine}, ortak {ortak} | farklı hisse {len(farkli)}: {farkli[:8]}")
