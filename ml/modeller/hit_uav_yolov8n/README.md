# 4.2: HIT-UAV termal veri seti ile YOLOv8n temel sonucu

Kendi verimiz toplanana kadar hazır bir veri setiyle doğruluk ölçme düzeneği kurmak için yapıldı. Kendi verimiz gelince aynı betikler ve aynı ölçü (mAP) kullanılacak.

## Veri seti

[HIT-UAV](https://github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset) (CC-BY-4.0): İHA'dan çekilmiş 2898 termal görüntü, 640×512, gri tonlu. Veri repoya konmadı, kendi linkinden indirilir.

| Bölüm | Görüntü | Person | Car | Bicycle | OtherVehicle |
|---|---|---|---|---|---|
| train | 2029 | 8533 | 5253 | 3630 | 102 |
| val | 290 | 1168 | 719 | 554 | 12 |
| test | 579 | 2611 | 1339 | 796 | 34 |

Veri setinin kendi train/val/test ayrımı ve hazır YOLO etiketleri (`yolo_labels/`) değiştirilmeden kullanıldı. Görüntüler `normal_xml/JPEGImages/` klasöründen alındı.

## Eğitim

- Model: YOLOv8n (Ultralytics 8.4, ~3,1 M parametre), COCO ile önceden eğitilmiş ağırlıklardan başlandı
- Görüntü boyutu 512, batch 16, 9 epoch (1,4 saatlik süre sınırı), yalnızca CPU (ekran kartı yok)
- Ayrıntılı ayarlar: `egitim_ayarlari.yaml`, epoch başına sonuçlar: `egitim_epoch_sonuclari.csv`

## Test kümesi sonucu (579 görüntü, eğitimde hiç kullanılmadı)

| Sınıf | Kutu | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| Person | 2611 | 0,73 | 0,83 | 0,84 | 0,40 |
| Car | 1339 | 0,83 | 0,91 | 0,93 | 0,65 |
| Bicycle | 796 | 0,81 | 0,75 | 0,84 | 0,47 |
| OtherVehicle | 34 | 0,41 | 0,38 | 0,36 | 0,24 |
| **Hepsi (4 sınıf)** | 4780 | 0,70 | 0,72 | **0,74** | 0,44 |

İlk 3 sınıfın ortalama mAP50 değeri 0,87.

![Örnek tespitler](ornek_tespitler.jpg)

**Notlar**
- OtherVehicle sınıfında eğitimde yalnızca 102 örnek var, bu yüzden sonucu güvenilir değil.
- Bu bir temel sonuç (baseline): kısa ve düşük çözünürlüklü bir eğitimle elde edildi. Doğrulama mAP'i son epoch'larda hâlâ artıyordu; ekran kartıyla 640 pikselde daha uzun eğitilirse sonuç yükselir.
- Ölçülen hız (CPU'da görüntü başına ~55 ms) PC prototipine ait, FPGA ile ilgisi yok. Tam kareyi işleyen bu boyuttaki bir model Tang Nano 9K'ya sığmıyor (bkz. `docs/fizibilite`); 4.3'te daha küçük bir model gerekecek.
- Model ağırlığı (`.pt`) `.gitignore` kuralı gereği repoda yok, ekip içinde ayrıca paylaşıldı.

## Yeniden üretmek

```bash
pip install ultralytics
python hit_uav_hazirla.py <HIT-UAV klasörü> <çıktı klasörü>
yolo train model=yolov8n.pt data=<çıktı klasörü>/hit.yaml epochs=10 time=1.4 imgsz=512 batch=16 device=cpu
python hit_uav_test.py runs/detect/train/weights/best.pt <çıktı klasörü>/hit.yaml sonuclar
```

MATLAB'da: `hit_uav_sonuc_goster` (CSV dosyalarıyla aynı klasörde çalıştır; görüntü üstüne kutu çizmek için içindeki `jpgKlasoru` yolunu düzelt).

## Dosyalar

| Dosya | Ne işe yarıyor |
|---|---|
| `hit_uav_hazirla.py` | İndirilen HIT-UAV klasörünü YOLO düzenine getirir, `hit.yaml` üretir |
| `hit_uav_test.py` | Modeli test kümesinde ölçer, iki CSV yazar |
| `hit_uav_sonuc_goster.m` | Sonuçları MATLAB'da grafik ve kutu olarak gösterir |
| `test_sinif_sonuclari.csv` | Sınıf başına P, R, mAP |
| `test_tespitler.csv` | Her test görüntüsündeki tespitler (güven ≥ 0,25) |
| `karisiklik_matrisi_test.svg` | Hangi sınıfın hangisiyle karıştığı |
| `ornek_tespitler.jpg` | 4 test görüntüsünde model çıktısı |
