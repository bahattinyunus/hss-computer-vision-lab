"""
Ders 2 - Çalışma Dosyası (deneme.py)
------------------------------------
Bu dosya, `Ders2_OpenCV_Temeller.ipynb` notebook'undaki kod hücrelerini
kopyalayıp terminalden çalıştırmak (`python deneme.py`) için kullanılır.

Mevcut örnek (Bölüm 6.e):
  Görüntü -> Gri Ton -> Bulanıklaştırma -> Canny Kenar -> Dilate -> Kontur & Kutu Çizimi
"""

import cv2 as cv          # OpenCV kütüphanesi (görüntü işleme fonksiyonları)
import numpy as np        # NumPy kütüphanesi (matris ve çekirdek/kernel oluşturma)

# 1. Görüntüyü diskten BGR (Mavi-Yeşil-Kırmızı) formatında oku
img = cv.imread('../Resources/Photos/lady.jpg')

# Dosya bulunamazsa `imread` hata vermez, `None` döndürür; bunu kontrol etmek iyi alışkanlıktır
if img is None:
    raise FileNotFoundError("Görüntü bulunamadı! Dosya yolunu kontrol et: ../Resources/Photos/lady.jpg")

# 2. Görüntüyü 3 kanallı BGR'den tek kanallı gri tona (Grayscale) çevir
#    Kenar bulma algoritmaları renge değil parlaklık değişimine bakar; gri ton 3 kat daha hızlıdır
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# 3. Gaussian Blur ile küçük gürültüleri yumuşat (çekirdek boyutu tek sayı olmalı: 7x7)
#    0 -> sigmaX değerini OpenCV'nin çekirdek boyutundan otomatik hesaplamasını sağlar
blur = cv.GaussianBlur(gray, (7, 7), 0)

# 4. Canny algoritması ile kenarları bul (alt eşik=50, üst eşik=150)
#    Parlaklığın keskin değiştiği pikseller beyaz (255), diğerleri siyah (0) olur
canny = cv.Canny(blur, 50, 150)

# 5. Dilate (genişletme): Beyaz kenar çizgilerini kalınlaştırarak kopuk kenarları birleştirir
#    np.ones((5, 5), np.uint8) -> 5x5'lik 1'lerden oluşan çekirdek (kernel) matrisi
canny = cv.dilate(canny, np.ones((5, 5), np.uint8), iterations=1)   # <-- DEĞİŞTİ
cv.imshow('Canny + Dilate', canny)

# 6. İkili (siyah-beyaz) görüntüdeki dış konturları (nesne sınırlarını) bul
#    RETR_EXTERNAL       -> Sadece en dıştaki konturları al (iç içe olanları atla)
#    CHAIN_APPROX_SIMPLE -> Düz çizgileri yalnızca uç noktalarıyla sakla (bellek tasarrufu)
contours, hierarchies = cv.findContours(canny, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

# 7. Bulunan her kontur için alan kontrolü yap ve etrafına yeşil kutu çiz
for c in contours:
    # Alanı 500 pikselden küçük olan konturları gürültü sayıp atla
    if cv.contourArea(c) < 500:    # <-- DEĞİŞTİ
        continue

    # Konturu çevreleyen en küçük dik dikdörtgenin koordinatlarını al:
    # (x, y) -> sol üst köşe, w -> genişlik, h -> yükseklik
    x, y, w, h = cv.boundingRect(c)

    # Orijinal görüntü üzerine yeşil (BGR: 0, 255, 0) ve 2 piksel kalınlığında kutu çiz
    cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# 8. Sonucu yeni bir pencerede göster
cv.imshow('Boxes', img)

# Bir tuşa basılana kadar pencereleri açık tut (0 = sınırsız bekle), ardından temiz kapat
cv.waitKey(0)
cv.destroyAllWindows()
