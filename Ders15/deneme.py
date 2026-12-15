"""
Ders 15 - Çalışma Dosyası (deneme.py)
-------------------------------------
`Ders15_Termal_Gece_Gorusu_ve_Iyilestirme.ipynb` içindeki hücreleri buraya
yapıştırıp `cd Ders15` -> `python deneme.py` ile çalıştırabilirsin.

Mevcut örnek:
  1) Gece sahnesini Gamma LUT + LAB-CLAHE ile kurtarma
  2) Sentetik Termal (INFERNO) Hotspot hedef tespiti
"""

import cv2 as cv
import numpy as np


def gamma_duzelt(img, gamma=1.0):
    tablo = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv.LUT(img, tablo)


# --- BÖLÜM A: Gece Görüşü İyileştirme (Gamma LUT + LAB-CLAHE) ---
img = cv.imread('../Resources/Photos/park.jpg')
if img is None:
    raise FileNotFoundError("Görüntü bulunamadı! Terminalde 'cd Ders15' klasöründe olduğundan emin ol.")

gece = gamma_duzelt(img, gamma=3.0)
lab = cv.cvtColor(gece, cv.COLOR_BGR2LAB)
l_ch, a_ch, b_ch = cv.split(lab)
clahe = cv.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
gece_kurtarilmis = cv.cvtColor(cv.merge([clahe.apply(l_ch), a_ch, b_ch]), cv.COLOR_LAB2BGR)
gece_kurtarilmis = gamma_duzelt(gece_kurtarilmis, gamma=0.55)

# --- BÖLÜM B: Sentetik Termal INFERNO + Hotspot Tespiti ---
rng = np.random.default_rng(42)
termal_ham = cv.GaussianBlur(rng.normal(55, 8, (420, 640)).clip(0, 255).astype(np.uint8), (21, 21), 0)
cv.circle(termal_ham, (470, 140), 22, 245, -1)
cv.ellipse(termal_ham, (180, 310), (42, 18), 0, 0, 360, 225, -1)
termal_ham = cv.GaussianBlur(termal_ham, (15, 15), 0)
termal_renkli = cv.applyColorMap(termal_ham, cv.COLORMAP_INFERNO)

_, hot_mask = cv.threshold(termal_ham, 190, 255, cv.THRESH_BINARY)
contours, _ = cv.findContours(hot_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
for i, c in enumerate(contours, 1):
    if cv.contourArea(c) < 150:
        continue
    x, y, w, h = cv.boundingRect(c)
    sicaklik_c = 10.0 + (int(termal_ham[y:y + h, x:x + w].max()) / 255.0) * 65.0
    cv.rectangle(termal_renkli, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv.putText(termal_renkli, f'HOTSPOT #{i} ({sicaklik_c:.1f}C)', (x, y - 8),
               cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

cv.imshow('1. Gece (Ham) vs Kurtarilmis (LAB-CLAHE + Gamma)', np.hstack([gece, gece_kurtarilmis]))
cv.imshow('2. Termal INFERNO + Hotspot Tespiti', termal_renkli)
cv.waitKey(0)
cv.destroyAllWindows()
