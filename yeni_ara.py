from yeni import *
rows = []
for gi in GIRIS:
    for fi in FILTRE:
        m = maske(gi, fi)
        L = {k: liste(m, k) for k in ("piyasa_degeri", "momentum", "hacim_kati")}
        R_ = [liste(m, "rastgele", k) for k in range(5)]
        for i, ck in enumerate(CIKIS):
            r = np.array([olc(l, ck, "2020-23") for l in R_])
            med = np.median(r, axis=0)
            for onc, l in L.items():
                rows.append((gi, fi, onc, i, *olc(l, ck, "2020-23"), med[0], med[1]))
df = pd.DataFrame(rows, columns=["giris", "filtre", "oncelik", "cikis", "yil", "dd", "islem", "kaz", "agir", "r_yil", "r_dd"])
df.to_parquet("/tmp/yeni.parquet")
base = [ozet(*BAZ, d) for d in DONEM]
br = [ozet("senin", "-", "rastgele", (2, 3, 0, 0, 0), d) for d in DONEM]
for d, b, r in zip(DONEM, base, br):
    print("senin", d, "pd:", b.round(0), "rastgele:", r.round(0), "XU100", round(((XU.iloc[DONEM[d][1] - 1] / XU.iloc[DONEM[d][0] - 1]) ** (250 / (DONEM[d][1] - DONEM[d][0])) - 1) * 100))
b, r = base[0], br[0]
# seçim yalnız 2020-23: hem sıralı hem rastgele öncelikte senden iyi getiri ve düşüş, işlem sayısı en az seninki
q = df[(df.yil > max(b[0], r[0])) & (df.r_yil > r[0]) & (df.dd > max(b[1], r[1])) & (df.r_dd > r[1]) & (df.islem >= r[2])].copy()
q["puan"] = np.minimum(q.yil, q.r_yil) / -np.minimum(q.dd, q.r_dd)
q = q.sort_values("puan", ascending=False)
print("denenen", len(df), "| 2020-23'te her ölçüde iyi", len(q))


def gecer(row, d, bz):
    v = ozet(row.giris, row.filtre, row.oncelik, CIKIS[row.cikis], d)
    return v, v[0] > bz[0] and v[1] > bz[1] and v[2] >= bz[2]


top = q.drop_duplicates(["giris", "cikis"]).groupby("giris", sort=False).head(12).head(150)
son = []
for row in top.itertuples():
    v1, g1 = gecer(row, "2024-25", np.where(np.arange(5) == 2, br[1], base[1] if base[1][0] > br[1][0] else br[1]))
    v2, g2 = gecer(row, "2026", br[2])
    son.append((row, v1, g1, v2, g2))
print("ilk", len(son), "adaydan 2024-25'te geçen", sum(z[2] for z in son), "| 2026'da geçen", sum(z[4] for z in son), "| ikisinde", sum(z[2] and z[4] for z in son))
for row, v1, g1, v2, g2 in [z for z in son if z[2] and z[4]][:10]:
    print(row.giris, row.filtre, row.oncelik, CIKIS[row.cikis], "| 20-23", round(row.yil), round(row.dd), round(row.islem), "(ras", round(row.r_yil), ") | 24-25", v1[:4].round(0), "| 26", v2[:4].round(0))
