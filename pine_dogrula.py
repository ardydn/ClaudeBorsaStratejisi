"""T4_stratejisi.pine sinyallerini Python referansıyla karşılaştırır (PineTS; XU100 şartı tarih listesiyle taklit edilir)."""
import json, subprocess, numpy as np, pandas as pd
import motor
from motor import C, CF, O, H, L, V, ATR, XU, TARIH, SEMBOL, kes, sma

ms = TARIH.as_unit("ms").asi8
xok = XU > XU.rolling(50).mean()
s5, s20, s50 = sma(5), sma(20), sma(50)
al = kes(s5, s20) & (C > 0.9 * H.rolling(250, min_periods=100).max()) & (C > s50) & np.broadcast_to(xok.to_numpy()[:, None], C.shape)
BAS = pd.Timestamp("2015-01-01")
sec = ["THYAO", "TBORG", "ISDMR", "ASELS", "AKBNK", "BIMAS", "EREGL", "FROTO", "KCHOL", "SISE", "TUPRS", "SASA", "HEKTS", "TOASO", "ARCLK", "DOAS"]
rng = np.random.default_rng(1)
sec += list(rng.choice([s for s in SEMBOL if s not in sec], 40, replace=False))
kod = open("T4_stratejisi.pine").read()
xs = ",".join(str(t) for t, f in zip(ms, xok) if f)
kod = kod.replace('request.security("BIST:XU100", "D", close > ta.sma(close, 50))', f'str.contains("{xs}", str.tostring(time))')
kod += '\nplot(yeni ? 1 : 0, "dbg_al")\nplot(acik ? 1 : 0, "dbg_acik")\nplot(islem, "dbg_n")\nplot(kasa, "dbg_k")\n'
open("/tmp/pine/t4.pine", "w").write(kod)
open("/tmp/pine/t4.cjs", "w").write("""const fs=require('fs');const {PineTS}=require('pinets');
(async()=>{const code=fs.readFileSync('t4.pine','utf8');const all=JSON.parse(fs.readFileSync('t4.json'));const out={};
for(const [s,d] of Object.entries(all)){const c=await new PineTS(d).run(code);const g=k=>c.plots[k].data.map(x=>Number(x.value));
out[s]={al:g('dbg_al'),acik:g('dbg_acik'),n:g('dbg_n'),k:g('dbg_k')};}
fs.writeFileSync('t4out.json',JSON.stringify(out));})().catch(e=>{console.log('HATA',e.stack);process.exit(1)});""")
veri, ref, cik = {}, {}, {}
for s in sec:
    df = pd.DataFrame({"openTime": ms, "closeTime": ms + 86399999, "open": O[s], "high": H[s], "low": L[s], "close": C[s], "volume": V[s]}, index=TARIH).dropna()
    if len(df) < 120:
        continue
    veri[s] = df.to_dict("records")
    # referans: yalnız hissenin işlem gördüğü mumlar (TradingView gibi)
    o, h, l, c, v = (df[k].reset_index(drop=True) for k in ["open", "high", "low", "close", "volume"])
    a5, a20, a50 = (c.rolling(n).mean() for n in (5, 20, 50))
    zir = h.rolling(250, min_periods=100).max()
    xf = xok.reindex(df.index).to_numpy()
    sig = (a5 > a20) & (a5.shift() <= a20.shift()) & (c > 0.9 * zir) & (c > a50) & xf
    tr = np.maximum(h - l, np.maximum((h - c.shift()).abs(), (l - c.shift()).abs()))
    tr[0] = h[0] - l[0]
    atr = np.full(len(c), np.nan)
    atr[13] = tr[:14].mean()
    for i in range(14, len(c)):
        atr[i] = (atr[i - 1] * 13 + tr[i]) / 14
    acik, giris, k, islem = False, [], 1.0, 0
    for t in range(len(c)):
        if acik:
            tepe = max(tepe, c[t])
            px = None
            if h[t] >= hed:
                px = max(o[t], hed)
            elif c[t] <= stp or c[t] <= tepe - 2 * atr[t] or c[t] < a5[t] or t - g >= 15:
                px = c[t]
            if px is not None:
                k *= px / c[g]; islem += 1; acik = False; cik.setdefault(s, []).append((t, px / c[g] - 1))
        elif sig[t] and df.index[t] >= BAS:
            acik, g, tepe, hed, stp = True, t, c[t], c[t] + 6 * atr[t], c[t] - 1.5 * atr[t]
            giris.append(t)
    ref[s] = (giris, islem, k)
json.dump(veri, open("/tmp/pine/t4.json", "w"))
r = subprocess.run(["node", "t4.cjs"], cwd="/tmp/pine", capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
out = json.load(open("/tmp/pine/t4out.json"))
topl, farkli = 0, []
for s, (giris, islem, k) in ref.items():
    p = out[s]
    pg = [i for i, x in enumerate(p["al"]) if x > 0]
    topl += len(giris)
    if pg != giris or int(p["n"][-1]) != islem or abs(p["k"][-1] / k - 1) > 0.01:
        farkli.append((s, len(giris), len(pg), len(set(giris) ^ set(pg)), islem, int(p["n"][-1]), round(k, 3), round(p["k"][-1], 3)))
print("hisse", len(ref), "| referans alış", topl, "| farklı hisse", len(farkli), farkli[:10])

