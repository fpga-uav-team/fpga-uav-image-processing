"""HIT-UAV termal veri setini YOLO (Ultralytics) klasör düzenine getirir.

Kullanım:
    python hit_uav_hazirla.py <HIT-UAV klasörü> <çıktı klasörü>

<HIT-UAV klasörü> içinde normal_xml/JPEGImages ve yolo_labels/{train,val,test}
olmalı (GitHub'dan indirilen ZIP'in açılmış hali). Görüntüler kopyalanmaz,
yalnızca etiketler kopyalanır; görüntüler için kısayol (symlink) açılır.
Windows'ta symlink izni yoksa görüntüler kopyalanır.

Sınıflar (tools/info/category.txt): 0 Person, 1 Car, 2 Bicycle, 3 OtherVehicle
Kaynak: https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset (CC-BY-4.0)
"""
import os
import shutil
import sys

src, dst = sys.argv[1], sys.argv[2]
img_dir = os.path.join(src, "normal_xml", "JPEGImages")
for s in ("train", "val", "test"):
    os.makedirs(os.path.join(dst, "images", s), exist_ok=True)
    os.makedirs(os.path.join(dst, "labels", s), exist_ok=True)
    lab_dir = os.path.join(src, "yolo_labels", s)
    n = 0
    for f in sorted(os.listdir(lab_dir)):
        if not f.endswith(".txt"):
            continue
        b = os.path.splitext(f)[0]
        shutil.copy(os.path.join(lab_dir, f), os.path.join(dst, "labels", s, f))
        img_src = os.path.join(img_dir, b + ".jpg")
        img_dst = os.path.join(dst, "images", s, b + ".jpg")
        if not os.path.exists(img_dst):
            try:
                os.symlink(os.path.abspath(img_src), img_dst)
            except OSError:
                shutil.copy(img_src, img_dst)
        n += 1
    print(s, n, "görüntü")

with open(os.path.join(dst, "hit.yaml"), "w", encoding="utf-8") as y:
    y.write(f"path: {os.path.abspath(dst)}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names: {0: Person, 1: Car, 2: Bicycle, 3: OtherVehicle}\n")
print("hazır:", os.path.join(dst, "hit.yaml"))
