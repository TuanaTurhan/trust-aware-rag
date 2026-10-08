import json
d = json.load(open("data/popqa/output/craglog_selfrag7b.txt.flags.json"))
scores, n = d["scores"], d["n_docs"]

def kararlar(ust, alt):
    sonuc = []
    for i in range(0, len(scores), n):
        grup = scores[i:i+n]
        if any(s >= ust for s in grup):
            sonuc.append(2)
        elif any(s >= alt for s in grup):
            sonuc.append(1)
        else:
            sonuc.append(0)
    return sonuc

def yaz(ust, alt):
    k = kararlar(ust, alt)
    print("ust %6.3f  alt %7.3f | Correct %4d | Ambiguous %4d | Incorrect %4d" % (ust, alt, k.count(2), k.count(1), k.count(0)))

print("=== Alt esik degisirse (ust = 0.592 sabit) ===")
for alt in [-0.98, -0.99, -0.993, -0.995, -0.997, -0.999, -1.001, -1.005, -1.01, -1.02]:
    yaz(0.592, alt)
print("\n=== Ust esik degisirse (alt = -0.995 sabit) ===")
for ust in [0.0, 0.3, 0.5, 0.592, 0.7, 0.8, 0.9]:
    yaz(ust, -0.995)
