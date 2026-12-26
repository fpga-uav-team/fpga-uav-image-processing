"""Eğitim ya da doğrulama setinde çok benzeri olan test görüntülerini eler.

Kullanım: python benzer_kare_bul.py <hit_uav_hazirla.py çıktı klasörü> temiz_test.txt
Görüntüler 32x26 piksele küçültülür, korelasyonu 0,90'ı geçen test görüntüsü elenir.
"""
import os
import sys

import cv2
import numpy as np

ESIK = 0.90


def oku(klasor):
    adlar = sorted(os.listdir(klasor))
    x = []
    for ad in adlar:
        g = cv2.imread(os.path.join(klasor, ad), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (32, 26), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        g -= g.mean()
        x.append(g / (np.linalg.norm(g) + 1e-6))
    return adlar, np.array(x)


veri, cikti = sys.argv[1], sys.argv[2]
egitim = np.vstack([oku(os.path.join(veri, "images", s))[1] for s in ("train", "val")])
adlar, test = oku(os.path.join(veri, "images", "test"))
benzerlik = (test @ egitim.T).max(axis=1)
temiz = [a for a, b in zip(adlar, benzerlik) if b <= ESIK]
with open(cikti, "w") as f:
    f.write("\n".join(temiz) + "\n")
print(f"{len(adlar)} test görüntüsünden {len(temiz)} tanesi kaldı")
