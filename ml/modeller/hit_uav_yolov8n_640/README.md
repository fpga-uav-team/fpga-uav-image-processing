# 4.2: HIT-UAV ile YOLOv8n, 640 piksel ve 100 epoch

İlk temel sonucun ([#13](https://github.com/fpga-uav-team/fpga-uav-image-processing/pull/13), 512 piksel, 9 epoch, CPU) ekran kartında daha uzun eğitilmiş hali. Model aynı (YOLOv8n, ~3,1 M parametre), veri seti ve train/val/test ayrımı da aynı.

## Sonuç (mAP50)

| Sınıf | Tüm test: ilk model | Tüm test: bu model | Temiz test: ilk model | Temiz test: bu model |
|---|---|---|---|---|
| Person | 0,840 | 0,922 | 0,771 | **0,884** |
| Car | 0,933 | 0,973 | 0,939 | **0,979** |
| Bicycle | 0,841 | 0,914 | 0,847 | **0,914** |
| OtherVehicle | 0,357 | 0,655 | 0,293 | 0,756 |
| **Hepsi** | 0,743 | **0,866** | 0,712 | **0,883** |
| İlk 3 sınıf | 0,871 | 0,936 | 0,852 | **0,926** |

Temiz testte bu modelin mAP50-95 değeri 0,588, P 0,90, R 0,83. Sınıf bazında P, R ve mAP50-95: `test_sinif_sonuclari.csv`.

## Temiz test nedir?

HIT-UAV görüntüleri aynı videoların karelerinden oluşuyor ve hazır ayrımda karışık dağıtılmış. Bu yüzden test görüntülerinin bir kısmının neredeyse aynısı eğitim setinde de var. `benzer_kare_bul.py`, eğitim ya da doğrulama setinde çok benzeri olan 238 görüntüyü eler, geriye 341 görüntü kalır (`temiz_test.txt`).

## Sonucu yorumlarken

- Genel artışın büyük kısmı OtherVehicle sınıfından geliyor. Bu sınıftan temiz testte yalnızca 27 kutu var, yani güvenilir değil. İlk 3 sınıfın ortalaması (0,852 → 0,926) daha sağlam bir karşılaştırma.
- Fark yeni bir yöntemden değil, daha uzun eğitim ve daha büyük görüntüden geliyor.
- Temiz test yalnızca neredeyse aynı kareleri eler, aynı mekândan başka kareler kalmış olabilir. Kesin sonuç için veri sahneye göre ayrılmalı.
- Modelin boyutu değişmedi, Tang Nano 9K'ya sığmaz. 4.3'teki küçük model için karşılaştırma noktası.

## Eğitim

- Google Colab, Tesla T4, 47 dakika
- 640 piksel, 100 epoch (erken durmadı), batch 55 (otomatik), AdamW, seed 0
- Ultralytics 8.4.260, PyTorch 2.14.1

## Yeniden üretmek

`hit_uav_hazirla.py` ve ilk modelin ağırlığı #13'ten gelir.

```bash
pip install ultralytics
python hit_uav_hazirla.py <HIT-UAV klasörü> veri
python hit_uav_egit.py
```

`hit_uav_egit.py`, yanında `veri/` klasörünü ve ilk modeli `hit_uav_yolov8n_512.pt` adıyla bekler. Eğitim bitince iki modeli tüm testte ve temiz testte karşılaştırır.

Model ağırlığı `.gitignore` kuralı gereği repoda yok, ekip içinde `hit_uav_yolov8n_640.pt` adıyla paylaşılır.
