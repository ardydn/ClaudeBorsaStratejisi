from ayar import *
rows = []
for sev in (25, 28, 30, 31, 33, 35):
    for kat in (1.0, 1.2, 1.5):
        ls = [liste(sev, kat, TEMIZ)] + [liste(sev, kat, TEMIZ, s) for s in range(12)]
        for p in CIKIS:
            x = olc(ls, p, "2012-23")
            rows.append((sev, kat, *p, x[0, 0], np.median(x[:, 0]), x[:, 0].min(), np.median(x[:, 1]), np.median(x[:, 3])))
        print(sev, kat, flush=True)
df = pd.DataFrame(rows, columns=["rsi", "vkat", "tpk", "bb", "slk", "slp", "rsi70", "mc", "med", "enkotu", "dd", "n"])
df.to_csv("ayar_sonuc.csv", index=False)
