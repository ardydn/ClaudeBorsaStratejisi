"""Denetim: (1) sinyalden sonraki veriyi silince özellikler aynı kalıyor mu, (2) bilanço dönemi doğru eşleniyor mu."""
import numpy as np, pandas as pd
import derin as D, basabas as b
from motor import TARIH

d = pd.read_pickle("/tmp/ozellik_T2.pkl").sample(150, random_state=1)
sira = {s: j for j, s in enumerate(b.SEMBOL)}
tam, farkli = dict(D.G), 0
for r in d.itertuples():
    t, j = TARIH.get_loc(r.tarih), sira[r.sembol]
    a = D.ozellik(t, j)
    if r.sembol in tam:
        g = tam[r.sembol]
        D.G[r.sembol] = g[g.zaman <= pd.Timestamp(D.idx(t))]
    k = D.ozellik(t, j)
    D.G.update(tam)
    ks = [x for x in set(a) | set(k) if x.startswith(("k_", "q_"))]
    farkli += any(not np.isclose(a.get(x, 0), k.get(x, 0), equal_nan=True) for x in ks)
print("gelecek veriden etkilenen sinyal:", farkli, "/", len(d))
h = D.ham[D.ham.title == "Finansal Rapor"].drop_duplicates(["hisse", "zaman"])
m = h.summary.fillna("").str.extractall(r"(31\.03|30\.06|30\.09|31\.12)[./](20\d\d)")
m = m.groupby(level=0).last()
ay = m[0].str[3:].astype(int)
tahmin = [D.donem_of(z) for z in h.zaman.loc[m.index]]
print("özette dönem yazan rapor:", len(m), "eşleşme %", round(100 * np.mean([(int(y), a) == p for y, a, p in zip(m[1], ay, tahmin)]), 1))
