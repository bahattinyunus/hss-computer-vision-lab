"""
Ders 3 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders3_Ileri_OpenCV.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders3` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Bölüm 5): HSV Renk Uzayı ile Hedef Maskeleme + Morfolojik Temizlik
"""

import cv2 as cv
import numpy as np

# 1. Görüntüyü oku ve BGR'den HSV renk uzayına dönüştür
img = cv.imread('../Resources/Photos/park.jpg')
if img is None:
    raise FileNotFoundError("Görüntü bulunamadı! Terminalde 'cd Ders3' klasöründe olduğundan emin ol.")

hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

# 2. Yeşil tonlar için HSV alt ve üst sınırları belirle (H: 0-179, S: 0-255, V: 0-255)
alt_yesil = np.array([35, 40, 40])
ust_yesil = np.array([85, 255, 255])

# 3. Aralık içindeki pikselleri beyaz (255), dışındakileri siyah (0) yap
maske = cv.inRange(hsv, alt_yesil, ust_yesil)

# 4. Morfolojik temizlik: Opening (gürültü sil) + Closing (boşluk kapat)
kernel = np.ones((5, 5), np.uint8)
maske_temiz = cv.morphologyEx(maske, cv.MORPH_OPEN, kernel)
maske_temiz = cv.morphologyEx(maske_temiz, cv.MORPH_CLOSE, kernel)

# 5. Maskeyi orijinal görüntüye uygula
sonuc = cv.bitwise_and(img, img, mask=maske_temiz)

cv.imshow('Orijinal', img)
cv.imshow('HSV Maske (Temiz)', maske_temiz)
cv.imshow('Sadece Yesil Alanlar', sonuc)

cv.waitKey(0)
cv.destroyAllWindows()
