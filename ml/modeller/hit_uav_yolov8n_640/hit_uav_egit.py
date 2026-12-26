"""YOLOv8n modelini HIT-UAV ile bu bilgisayarda egitir, sonra test eder.

Yarida kesilirse EGIT.bat tekrar calistirilinca kaldigi yerden devam eder.
"""
import csv
import os
import sys

import torch
from ultralytics import YOLO

BURASI = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BURASI, "veri", "hit.yaml")
KOSULAR = os.path.join(BURASI, "egitim")
GPU = torch.cuda.is_available()

# Ayarlar: istersen buradan degistir
EPOCH = 100 if GPU else 30     # en fazla tur sayisi
SABIR = 20                     # bu kadar tur iyilesme olmazsa durur
BOYUT = 640 if GPU else 512    # goruntu boyutu
BATCH = -1 if GPU else 16      # -1: ekran karti bellegine gore otomatik
AD = f"yolov8n_{BOYUT}"


def uyku_kapat():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def egit():
    klasor = os.path.join(KOSULAR, AD)
    son = os.path.join(klasor, "weights", "last.pt")
    en_iyi = os.path.join(klasor, "weights", "best.pt")
    bitti = os.path.join(klasor, "bitti.txt")
    if os.path.exists(bitti):
        print("Bu egitim zaten bitmis, sadece test ediliyor.")
        return en_iyi
    if os.path.exists(son):
        print("Yarim kalan egitime devam ediliyor...")
        YOLO(son).train(resume=True)
    else:
        YOLO("yolov8n.pt").train(
            data=DATA, epochs=EPOCH, patience=SABIR, imgsz=BOYUT, batch=BATCH,
            device=0 if GPU else "cpu", workers=4 if GPU else 2, seed=0,
            project=KOSULAR, name=AD, exist_ok=True)
    open(bitti, "w").close()
    return en_iyi


def temiz_yaml():
    # Egitim setinde benzeri olmayan test goruntuleri
    test = os.path.join(BURASI, "veri", "images", "test")
    with open(os.path.join(BURASI, "temiz_test.txt")) as f:
        adlar = f.read().split()
    liste = os.path.join(BURASI, "veri", "temiz.txt")
    with open(liste, "w", encoding="utf-8") as f:
        f.write("\n".join(os.path.join(test, a) for a in adlar))
    yaml = os.path.join(BURASI, "veri", "hit_temiz.yaml")
    with open(DATA, encoding="utf-8") as f:
        icerik = f.read().replace("test: images/test", "test: temiz.txt")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write(icerik)
    return yaml


def olc(model, data, boyut):
    r = YOLO(model).val(data=data, split="test", imgsz=boyut, batch=16,
                        device=0 if GPU else "cpu", workers=0, plots=False, verbose=False)
    s = {r.names[c]: float(r.box.ap50[i]) for i, c in enumerate(r.ap_class_index)}
    s["HEPSI"] = float(r.box.map50)
    return s


def main():
    uyku_kapat()
    print("Egitim:", torch.cuda.get_device_name(0) if GPU else "islemci (yavas, saatler surer)")
    yeni = egit()
    eski = os.path.join(BURASI, "hit_uav_yolov8n_512.pt")
    satirlar = []
    for ad, data in (("tum test", DATA), ("temiz test", temiz_yaml())):
        a, b = olc(eski, data, 512), olc(yeni, data, BOYUT)
        satirlar += [[ad, k, a[k], b[k]] for k in a]
    with open(os.path.join(KOSULAR, AD, "karsilastirma.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["test", "sinif", "ilayda_mAP50", "yeni_mAP50"])
        wr.writerows([s[:2] + [f"{v:.4f}" for v in s[2:]] for s in satirlar])
    print(f"\n{'test':<12}{'sinif':<14}{'Ilayda':>8}{'yeni':>8}{'fark':>9}")
    for t, k, x, y in satirlar:
        print(f"{t:<12}{k:<14}{x:>8.3f}{y:>8.3f}{y - x:>+9.3f}")
    print("\nModel:", yeni)


if __name__ == "__main__":
    main()
