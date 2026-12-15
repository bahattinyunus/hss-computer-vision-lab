"""
Ders 9 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders9_Segmentasyon_ve_Pose.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders9` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Bölüm 3): GrabCut ile Ön Plan / Arka Plan Ayırma (`lady.jpg`)
"""

import cv2 as cv
import numpy as np

# 1. Görüntüyü oku ve boyutlarını al
img = cv.imread('../Resources/Photos/lady.jpg')
if img is None:
    raise FileNotFoundError("Görüntü bulunamadı! Terminalde 'cd Ders9' klasöründe olduğundan emin ol.")

h, w = img.shape[:2]

# 2. GrabCut için gerekli başlangıç maskesi ve iç modeller (Gaussian Mixture Models)
mask = np.zeros((h, w), np.uint8)
bgd_model = np.zeros((1, 65), np.float64)   # Arka plan renk modeli
fgd_model = np.zeros((1, 65), np.float64)   # Ön plan renk modeli

# 3. Ön plan nesnesini kapsayan dikdörtgen (x, y, genislik, yukseklik)
# Not: Dikdörtgenin dışı kesin arka plan, içi olası ön plan olarak başlar
rect = (int(w * 0.12), int(h * 0.05), int(w * 0.76), int(h * 0.92))

# 4. GrabCut algoritmasını 5 iterasyon çalıştır
cv.grabCut(img, mask, rect, bgd_model, fgd_model, 5, cv.GC_INIT_WITH_RECT)

# 5. Maske etiketleri:
# 0 = Kesin Arka Plan, 2 = Olası Arka Plan -> 0 yap
# 1 = Kesin Ön Plan,   3 = Olası Ön Plan   -> 1 yap
fg_mask = np.where((mask == cv.GC_BGD) | (mask == cv.GC_PR_BGD), 0, 1).astype('uint8')

# 6. Maskeyi orijinal görüntüye uygula (arka plan siyaha döner)
foreground = img * fg_mask[:, :, np.newaxis]

# 7. Görselleştirme: Orijinal + ROI, Maske ve Ayrıştırılmış Ön Plan
orijinal_roi = img.copy()
x, y, rw, rh = rect
cv.rectangle(orijinal_roi, (x, y), (x + rw, y + rh), (0, 255, 0), 2)
cv.putText(orijinal_roi, 'Orijinal + ROI', (12, 30),
           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

mask_vis = cv.cvtColor(fg_mask * 255, cv.COLOR_GRAY2BGR)
cv.putText(mask_vis, 'GrabCut Maske', (12, 30),
           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

fg_vis = foreground.copy()
cv.putText(fg_vis, 'On Plan (Segmentasyon)', (12, 30),
           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# Üç görseli yan yana birleştir (ekrana sığması için hafifçe küçült)
sonuc = np.hstack([orijinal_roi, mask_vis, fg_vis])
if sonuc.shape[1] > 1400:
    olcek = 1400 / sonuc.shape[1]
    sonuc = cv.resize(sonuc, (0, 0), fx=olcek, fy=olcek)

cv.imshow('Ders 9 - GrabCut On Plan / Arka Plan Ayirma', sonuc)
cv.waitKey(0)
cv.destroyAllWindows()
