"""
Ders 1 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders1_NumPy_ve_Goruntu_Temelleri.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders1` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Bölüm 4.a): NumPy toplama taşması vs. OpenCV cv.add farkı
"""

import cv2 as cv
import numpy as np

# Görüntüyü üst klasördeki ortak Resources dizininden oku
img = cv.imread('../Resources/Photos/park.jpg')
if img is None:
    raise FileNotFoundError("Görüntü bulunamadı! Terminalde 'cd Ders1' klasöründe olduğundan emin ol.")

# Tüm piksellere 80 eklemek için aynı boyutta 80'lerden oluşan uint8 matris
ekle = np.full(img.shape, 80, dtype=np.uint8)

# NumPy '+' işlemi 255'i aşınca başa sarar (overflow); cv.add ise 255'te sabitler
numpy_toplam  = img + ekle
opencv_toplam = cv.add(img, ekle)

cv.imshow('Orijinal', img)
cv.imshow('NumPy + 80 (Tasma / Bozuk)', numpy_toplam)
cv.imshow('cv.add + 80 (Dogru)', opencv_toplam)

cv.waitKey(0)
cv.destroyAllWindows()
