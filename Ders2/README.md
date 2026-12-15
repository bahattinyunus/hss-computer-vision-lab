# Ders 2: OpenCV Temelleri

<p align="center">
  <img src="../assets/banner.jpg" alt="Ders 2: OpenCV Temelleri" width="100%" />
</p>

Bu derste OpenCV'nin temel yapı taşlarını uygulamalı olarak öğreniyoruz: görüntü ve video okuma, yeniden boyutlandırma, şekil/yazı çizme, temel görüntü işleme fonksiyonları, geometrik dönüşümler ve kontur bulma.

## Çalıştırma

```bash
cd Ders2
python deneme.py
```

1. `Ders2_OpenCV_Temeller.ipynb` dosyasını ders notu olarak aç.
2. İstediğin kod hücresini kopyalayıp `deneme.py` içine yapıştır ve çalıştır.
3. Fotoğraf pencerelerini kapatmak için herhangi bir tuşa, video pencerelerini kapatmak için `q` tuşuna bas.

## Konular
1. Görüntü, Video ve Webcam Okuma (`imread`, `imshow`, `VideoCapture`, `waitKey`)
2. Yeniden Boyutlandırma (`resize`, `INTER_AREA`, `capture.set`)
3. Şekil ve Yazı Çizme (`rectangle`, `circle`, `line`, `putText`) + İHA HUD Alıştırması
4. Temel Fonksiyonlar (`cvtColor`, `GaussianBlur`, `Canny`, `dilate`, `erode`, kırpma)
5. Geometrik Dönüşümler (`warpAffine`, `getRotationMatrix2D`, `flip`)
6. Kontur Bulma ve İlkel Nesne Tespiti (`findContours`, `contourArea`, `boundingRect`) + 4 Ödev

<p align="center">
  <img src="../assets/pipeline_akis.jpg" alt="OpenCV Görüntü İşleme Akışı" width="95%" />
</p>
