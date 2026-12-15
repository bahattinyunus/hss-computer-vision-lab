"""
Ders 5 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders5_YOLO_ve_Ozel_Egitim.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders5` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Bölüm 1): IoU (Intersection over Union) Hesaplama ve
`cv.dnn.NMSBoxes` ile Çakışan Kutu Temizleme (Ekstra model indirme gerektirmez!)
"""

import cv2 as cv
import numpy as np


def hesapla_iou(kutu1, kutu2):
    """
    İki kutu arasındaki IoU (Kesişim / Birleşim) oranını 0.0 - 1.0 arasında hesaplar.
    Kutu formatı: [x, y, w, h]
    """
    x1, y1, w1, h1 = kutu1
    x2, y2, w2, h2 = kutu2

    # Kesişim (Intersection) dikdörtgeninin köşelerini bul
    kesisim_x1 = max(x1, x2)
    kesisim_y1 = max(y1, y2)
    kesisim_x2 = min(x1 + w1, x2 + w2)
    kesisim_y2 = min(y1 + h1, y2 + h2)

    # Kesişim genişliği ve yüksekliği negatifse kutular hiç çakışmıyor demektir
    kesisim_w = max(0, kesisim_x2 - kesisim_x1)
    kesisim_h = max(0, kesisim_y2 - kesisim_y1)
    kesisim_alani = kesisim_w * kesisim_h

    # Birleşim (Union) = Alan1 + Alan2 - Kesişim Alanı
    alan1 = w1 * h1
    alan2 = w2 * h2
    birlesim_alani = alan1 + alan2 - kesisim_alani

    if birlesim_alani == 0:
        return 0.0
    return kesisim_alani / birlesim_alani


# 1. Görüntüyü oku
img = cv.imread('../Resources/Photos/cats.jpg')
if img is None:
    raise FileNotFoundError(
        "Görüntü bulunamadı! Terminalde 'cd Ders5' klasöründe olduğundan emin ol."
    )

# 2. YOLO'nun NMS öncesi ham tahminlerini simüle edelim: [x, y, w, h]
# Aynı kedi üzerinde birden fazla çakışan aday kutu üretildiğini düşünelim
ham_kutular = [
    [60, 75, 220, 290],    # 1. Kedi - En yüksek güven skoru (kazanan aday)
    [78, 90, 215, 280],    # 1. Kedi - Çakışan kopya kutu
    [48, 65, 235, 300],    # 1. Kedi - Çakışan başka bir kopya kutu
    [335, 85, 235, 285],   # 2. Kedi - En yüksek güven skoru (kazanan aday)
    [350, 98, 225, 275],   # 2. Kedi - Çakışan kopya kutu
    [318, 78, 250, 295],   # 2. Kedi - Düşük skorlu çakışan kopya
]
guven_skorlari = [0.94, 0.82, 0.68, 0.91, 0.79, 0.35]

# Örnek olarak 1. kedinin ilk iki aday kutusu arasındaki IoU değerini yazdıralım
ornek_iou = hesapla_iou(ham_kutular[0], ham_kutular[1])
print(f"Kutu 0 ve Kutu 1 arasındaki IoU: {ornek_iou:.2f}")

# 3. NMS Öncesi görüntüyü hazırla (tüm ham kutular kırmızı ile çizilir)
once_img = img.copy()
for kutu, skor in zip(ham_kutular, guven_skorlari):
    x, y, w, h = kutu
    cv.rectangle(once_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv.putText(once_img, f'{skor:.2f}', (x, y - 6),
               cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
cv.putText(once_img, f'NMS ONCESI ({len(ham_kutular)} kutu)', (15, 32),
           cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)

# 4. OpenCV NMSBoxes ile çakışan kopya kutuları ele!
# score_threshold=0.50 -> %50 altındaki zayıf tahminleri direkt at
# nms_threshold=0.45   -> IoU > 0.45 olan çakışan kutulardan sadece en yüksek skorluyu tut
kazanan_indeksler = cv.dnn.NMSBoxes(
    bboxes=ham_kutular,
    scores=guven_skorlari,
    score_threshold=0.50,
    nms_threshold=0.45,
)

# OpenCV sürümüne göre dönen dizi 1B veya 2B olabilir; flatten() ile güvenle düzleştiriyoruz
if len(kazanan_indeksler) > 0:
    kazanan_indeksler = np.array(kazanan_indeksler).flatten()
else:
    kazanan_indeksler = []

print(f"NMS öncesi kutu sayısı: {len(ham_kutular)} -> NMS sonrası: {len(kazanan_indeksler)}")

# 5. NMS Sonrası görüntüyü hazırla (sadece kazanan kutular yeşil ile çizilir)
sonra_img = img.copy()
for i in kazanan_indeksler:
    x, y, w, h = ham_kutular[i]
    skor = guven_skorlari[i]
    cv.rectangle(sonra_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv.putText(sonra_img, f'Kedi {skor:.2f}', (x, y - 8),
               cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
cv.putText(sonra_img, f'NMS SONRASI ({len(kazanan_indeksler)} kutu)', (15, 32),
           cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)

# 6. İki görüntüyü yan yana birleştirip göster
karsilastirma = np.hstack([once_img, sonra_img])
cv.imshow('Ders 5 - IoU ve NMS Karsilastirmasi (Kapatmak icin bir tusa bas)', karsilastirma)
cv.waitKey(0)
cv.destroyAllWindows()
