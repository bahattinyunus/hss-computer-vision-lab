# Ders 4: Nesne Tespiti, Hedef Takibi ve YOLO'ya Giriş

<p align="center">
  <img src="../assets/hsv_ve_maskeleme.jpg" alt="HSV Renk Maskeleme ve Hedef Takibi" width="95%" />
</p>

Serinin bu final dersinde tüm öğrendiklerimizi **gerçek zamanlı tespit ve takip sistemlerine** dönüştürüyoruz: Haar Cascade yüz tespiti, canlı FPS ölçümü, HSS/İHA hedef kilitlenme (`dx, dy` sapma vektörü), MOG2 hareket takibi ve modern derin öğrenme (**YOLO**) girişi.

## Çalıştırma

```bash
cd Ders4
python deneme.py
```

## Konular
1. Haar Cascade ile Yüz Tespiti (`cv.data.haarcascades`, `detectMultiScale`)
2. Canlı Webcam Tespiti ve FPS Ölçümü (`time.time()`)
3. HSS / İHA Hedef Kilitlenme HUD & Sapma Vektörü (`dx, dy`, `arrowedLine`)
4. Videoda Hareket Tabanlı Takip (`createBackgroundSubtractorMOG2`)
5. Derin Öğrenme & YOLO'ya Giriş (`ultralytics` opsiyonel) + 4 Bitirme Ödevi
