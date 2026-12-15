"""
Ders 4 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders4_Nesne_Tespiti_ve_Takip.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders4` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Bölüm 3): HSS / İHA Hedef Kilitlenme HUD ve Sapma Vektörü (dx, dy)
"""

import cv2 as cv
import numpy as np

# 1. Görüntüyü oku ve ekran merkezini (nişangâh) hesapla
img = cv.imread('../Resources/Photos/park.jpg')
if img is None:
    raise FileNotFoundError("Görüntü bulunamadı! Terminalde 'cd Ders4' klasöründe olduğundan emin ol.")

h_img, w_img = img.shape[:2]
ekran_cx, ekran_cy = w_img // 2, h_img // 2

# 2. HSV renk uzayında hedef rengi maskele ve morfolojik temizlik yap
hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
maske = cv.inRange(hsv, np.array([35, 60, 50]), np.array([85, 255, 255]))
kernel = np.ones((7, 7), np.uint8)
maske = cv.morphologyEx(maske, cv.MORPH_OPEN, kernel)
maske = cv.morphologyEx(maske, cv.MORPH_CLOSE, kernel)

# 3. Dış konturları bul ve en büyük konturu ana hedef seç
contours, _ = cv.findContours(maske, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

# Ekran merkezine nişangâh (+) çiz
cv.line(img, (ekran_cx - 20, ekran_cy), (ekran_cx + 20, ekran_cy), (255, 255, 0), 2)
cv.line(img, (ekran_cx, ekran_cy - 20), (ekran_cx, ekran_cy + 20), (255, 255, 0), 2)

if contours:
    hedef = max(contours, key=cv.contourArea)
    if cv.contourArea(hedef) > 1500:
        x, y, w, h = cv.boundingRect(hedef)
        hedef_cx, hedef_cy = x + w // 2, y + h // 2

        # Kamera merkezinden hedef merkezine piksel sapması
        dx = hedef_cx - ekran_cx
        dy = hedef_cy - ekran_cy

        # Kilitlenme kutusu, hedef merkezi ve sapma vektörü oku
        cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv.circle(img, (hedef_cx, hedef_cy), 5, (0, 0, 255), -1)
        cv.arrowedLine(img, (ekran_cx, ekran_cy), (hedef_cx, hedef_cy), (0, 255, 255), 2)

        cv.putText(img, f'LOCKED | dx={dx:+d}, dy={dy:+d}', (15, 35),
                   cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

cv.imshow('HSS Hedef Kilitlenme HUD', img)
cv.waitKey(0)
cv.destroyAllWindows()
