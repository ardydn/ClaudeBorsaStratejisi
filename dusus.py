"""Ağır kaybeden T2/RSI işlemleri: prompt kuralları onları yakalar mıydı?"""
import numpy as np, pandas as pd
import derin as D, kap_test as k, basabas as b
from motor import TARIH

kap = k.yukle()
sira = {s: j for j, s in enumerate(b.SEMBOL)}
for ad in ("T2", "RSI30"):
    d = pd.read_pickle(f"/tmp/ozellik_{ad}.pkl")
    d = d[~d.acik].reset_index(drop=True)
    yeni, serm, tedbir, sonra, piyasa, gun = [], [], [], [], [], []
    for r in d.itertuples():
        t, j = TARIH.get_loc(r.tarih), sira[r.sembol]
        g = kap.get(r.sembol)
        simdi = TARIH[t] + pd.Timedelta(hours=17, minutes=50)
        var = lambda c, n: bool(g is not None and g[(g.zaman > simdi - pd.Timedelta(days=n)) & (g.zaman <= simdi)][c].any())
        yeni.append(var("yeni iş/ihale", 10)); serm.append(var("bedelli/sermaye artırımı", 30))
        g2 = D.G.get(r.sembol)
        x = g2[(g2.zaman > simdi - pd.Timedelta(days=30)) & (g2.zaman <= simdi)] if g2 is not None else None
        tedbir.append(bool(x is not None and k.kucuk(x.title + " " + x.summary.fillna("")).str.contains("brüt takas|tedbir|tek fiyat|yakın izleme").any()))
        son = b.cikis(t, j, b.AYAR[ad], 0, "-")[0]
        son = min(son, b.T - 1)
        piyasa.append(b.XU.iloc[son] / b.XU.iloc[t] - 1); gun.append(son - t)
    d["yeni"], d["serm"], d["tedbir"], d["piyasa"], d["gun"] = yeni, serm, tedbir, piyasa, gun
    d["kar_kotu"] = (d.q_kar_degisim < -.33) | (d.q_zarara_dustu == 1)
    d["bilanco"] = d.q_bilanco_yakin == 1
    d["alma"] = d.yeni | d.serm | d.tedbir
    d["bekle"] = ~d.alma & (d.kar_kotu | d.bilanco)
    d["al"] = ~d.alma & ~d.bekle
    esik = -.15
    k_ = d.ret <= esik
    print(f"\n{ad}: {len(d)} işlem, %15+ kaybeden {k_.sum()} (%{k_.mean()*100:.1f})")
    print("  grup: tüm işlemlerde payı / ağır kaybedenlerde payı / o gruptaki ağır kayıp oranı / ort getiri")
    for c in ("alma", "bekle", "al"):
        print(f"  {c:6s} %{d[c].mean()*100:.0f} / %{d[c][k_].mean()*100:.0f} / %{k_[d[c]].mean()*100:.1f} / {d.ret[d[c]].mean()*100:.1f}")
    print(f"  ağır kayıpta endeksin aynı sürede getirisi: medyan {d.piyasa[k_].median()*100:.1f} (diğerleri {d.piyasa[~k_].median()*100:.1f}); endeks %5+ düşmüşken olan ağır kayıp %{(d.piyasa[k_] < -.05).mean()*100:.0f}")
    print(f"  ağır kaybedenlerin süresi medyan {d.gun[k_].median():.0f} gün; oynaklık ATR% medyan {d.f_atr[k_].median()*100:.1f} vs {d.f_atr[~k_].median()*100:.1f}")
    for u in (.04, .054, .07):
        m = d.f_atr >= u
        print(f"    ATR% >= {u*100:.1f}: işlemlerin %{m.mean()*100:.0f}, ağır kayıpların %{m[k_].mean()*100:.0f}, ort getiri {d.ret[m].mean()*100:.1f} vs {d.ret[~m].mean()*100:.1f}")
    ay = d.tarih.dt.strftime("%Y-%m")
    print("  ağır kayıpların en yoğun 6 ayı:", ay[k_].value_counts().head(6).to_dict(), f"-> toplamın %{ay[k_].value_counts().head(6).sum()/k_.sum()*100:.0f}")
