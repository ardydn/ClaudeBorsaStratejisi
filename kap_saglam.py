import numpy as np, pandas as pd, sys

import kap_test as k, basabas as b
from motor import TARIH
k.KAT["devre kesici"]=r"devre kesici"
k.KAT["tedbir/brüt takas"]=r"brüt takas|tedbir|tek fiyat|yakın izleme|açığa satış ve kredili|kredili işlem yasa"
# ay bilgisini eklemek için islemler'i sar
src=open('kap_test.py').read().replace('"yil": TARIH[t].year,','"yil": TARIH[t].year, "ay": TARIH[t].strftime("%Y-%m"),')
ns={}; exec(compile(src.replace('if __name__ == "__main__":\n    main()',''),'kt','exec'),ns); ns["KAT"].update(k.KAT)
kap=ns["yukle"]()
ham=pd.read_csv("data/kap.csv.gz",usecols=["title","summary"])
m=k.kucuk(ham.title)+" "+k.kucuk(ham.summary)
for ad in ("yeni iş/ihale","tedbir/brüt takas","geri alım","bedelli/sermaye artırımı"):
    print(ad, ham.title[m.str.contains(k.KAT[ad])].value_counts().head(8).to_dict())
rng=np.random.default_rng(0)
for ad in ("T2","RSI30"):
    for geri in (10,30):
        d=ns["islemler"](kap,ad,geri,False)
        d["f"]=d.fazla.clip(d.fazla.quantile(.01),d.fazla.quantile(.99))
        d["g"]=d.f-d.groupby("ay").f.transform("mean")
        aylar=[g for _,g in d.groupby("ay")]
        print(f"\n{ad} {geri}g: aynı ay içindeki fark, puan [%90 aralık] | yıl yıl işaret | medyan fazla var/yok")
        for c in ("yeni iş/ihale","geri alım","bedelli/sermaye artırımı","SPK/soruşturma/dava","tedbir/brüt takas","devre kesici","temettü/bedelsiz","olağandışı fiyat açıklaması"):
            s=np.array([[a.g[a[c]].sum(),a[c].sum(),a.g[~a[c]].sum(),(~a[c]).sum()] for a in aylar])
            f=lambda i:(s[i,0].sum()/s[i,1].sum()-s[i,2].sum()/s[i,3].sum())*100
            boot=[f(rng.integers(0,len(s),len(s))) for _ in range(2000)]
            yil=[np.sign(y.g[y[c]].mean()-y.g[~y[c]].mean()) for _,y in d.groupby("yil") if y[c].sum()>=5]
            print(f"{c:28s} n={int(d[c].sum()):5d} {f(np.arange(len(s))):+.1f} [{np.nanpercentile(boot,5):+.1f},{np.nanpercentile(boot,95):+.1f}] | {int(sum(x>0 for x in yil))}+ {int(sum(x<0 for x in yil))}- | {d[d[c]].fazla.median()*100:.1f}/{d[~d[c]].fazla.median()*100:.1f}")

print("\nFİLTRE: veto = yeni iş/ihale(10g) | bedelli(30g) | gerçek tedbir(30g). Hücre: n / ort getiri / endekse fazla / kazanma%")
for ad in ("T2","RSI30"):
    for e in (True,False):
        a10=ns["islemler"](kap,ad,10,e); a30=ns["islemler"](kap,ad,30,e)
        veto=a10["yeni iş/ihale"]|a30["bedelli/sermaye artırımı"]|a30["tedbir/brüt takas"]
        for etiket,mask in (("hepsi",veto|True),("veto sonrası",~veto),("elenen",veto),("geri alım var(10g) ve veto yok",a10["geri alım"]&~veto)):
            s=f"{ad:6s} {'ilk100' if e else 'tümü  '} {etiket:30s}"
            for x,y in ((2020,2023),(2024,2026)):
                v=a10[mask&a10.yil.between(x,y)]
                s+=f"| {x}-{y%100} {len(v)} / {v.ret.mean()*100:.1f} / {v.fazla.mean()*100:.1f} / {(v.ret>0).mean()*100:.0f} "
            print(s)
