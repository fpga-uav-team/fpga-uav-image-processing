"""Eğitilmiş modeli HIT-UAV test kümesinde ölçer, sonuçları CSV olarak yazar.

Kullanım:
    python hit_uav_test.py <best.pt> <hit.yaml> <çıktı klasörü>

Çıktılar (MATLAB'da readtable ile açılır):
    test_sinif_sonuclari.csv  sınıf başına P, R, mAP50, mAP50-95
    test_tespitler.csv        her test görüntüsündeki her tespit kutusu
"""
import csv
import os
import sys

from ultralytics import YOLO

w, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
m = YOLO(w)
r = m.val(data=data, split="test", imgsz=512, batch=16, device="cpu",
          project=out, name="test_val", exist_ok=True, plots=True)

names = r.names
with open(os.path.join(out, "test_sinif_sonuclari.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["sinif", "kutu_sayisi", "P", "R", "mAP50", "mAP50_95"])
    nt = r.nt_per_class
    for i, c in enumerate(r.ap_class_index):
        p, rc, a50, a = r.class_result(i)
        wr.writerow([names[c], int(nt[c]), f"{p:.4f}", f"{rc:.4f}", f"{a50:.4f}", f"{a:.4f}"])
    wr.writerow(["HEPSI", int(nt.sum()), f"{r.box.mp:.4f}", f"{r.box.mr:.4f}",
                 f"{r.box.map50:.4f}", f"{r.box.map:.4f}"])
print("hız (ms/görüntü):", r.speed)

test_dir = os.path.join(os.path.dirname(data), "images", "test")
with open(os.path.join(out, "test_tespitler.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["dosya", "sinif", "guven", "x1", "y1", "x2", "y2"])
    for res in m.predict(test_dir, imgsz=512, device="cpu", stream=True,
                         conf=0.25, verbose=False):
        fn = os.path.basename(res.path)
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            wr.writerow([fn, names[int(b.cls)], f"{float(b.conf):.3f}",
                         f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}"])
print("yazıldı:", out)
