"""
Ders 13 - Çalışma Dosyası (deneme.py)
-------------------------------------
`Ders13_Yuz_Tanima_ve_Embedding.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders13` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek: Yüz Tespiti + 4x4 Blok Histogram Embedding + Kosinüs Benzerliği
"""

import cv2 as cv
import numpy as np


def basit_embedding_cikar(yuz_bgr):
    """Yüzü 128x128'e ölçekler, 4x4 blok histogramlarını birleştirip L2-normalize eder."""
    gray = cv.cvtColor(cv.resize(yuz_bgr, (128, 128)), cv.COLOR_BGR2GRAY)
    gray = cv.equalizeHist(gray)
    parcalar = []
    for r in range(0, 128, 32):
        for c in range(0, 128, 32):
            hist = cv.calcHist([gray[r:r + 32, c:c + 32]], [0], None, [16], [0, 256]).flatten()
            parcalar.append(hist)
    vektor = np.concatenate(parcalar).astype(np.float32)
    return vektor / (np.linalg.norm(vektor) + 1e-8)


face_cascade = cv.CascadeClassifier(
    cv.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

img_lady = cv.imread('../Resources/Photos/lady.jpg')
img_grup = cv.imread('../Resources/Photos/group 1.jpg')
if img_lady is None or img_grup is None:
    raise FileNotFoundError("Görüntüler bulunamadı! Terminalde 'cd Ders13' klasöründe olduğundan emin ol.")

# İki görüntüden ilk tespit edilen yüzleri al
lx, ly, lw, lh = face_cascade.detectMultiScale(cv.cvtColor(img_lady, cv.COLOR_BGR2GRAY), 1.1, 5)[0]
gx, gy, gw, gh = face_cascade.detectMultiScale(cv.cvtColor(img_grup, cv.COLOR_BGR2GRAY), 1.1, 5)[0]

yuz_lady = img_lady[ly:ly + lh, lx:lx + lw]
yuz_lady_parlak = cv.convertScaleAbs(yuz_lady, alpha=1.15, beta=15)
yuz_grup = img_grup[gy:gy + gh, gx:gx + gw]

e_lady = basit_embedding_cikar(yuz_lady)
e_lady_parlak = basit_embedding_cikar(yuz_lady_parlak)
e_grup = basit_embedding_cikar(yuz_grup)

skor_ayni = float(np.dot(e_lady, e_lady_parlak))
skor_farkli = float(np.dot(e_lady, e_grup))

print(f'Aynı kişi (farklı ışık) Kosinüs Benzerliği : {skor_ayni:.4f}')
print(f'Farklı kişiler Kosinüs Benzerliği          : {skor_farkli:.4f}')

# Yan yana görsel karşılaştırma
p1 = cv.resize(yuz_lady, (220, 220))
p2 = cv.resize(yuz_lady_parlak, (220, 220))
p3 = cv.resize(yuz_grup, (220, 220))

cv.putText(p1, 'Referans', (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
cv.putText(p2, f'Skor: {skor_ayni:.2f}', (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
cv.putText(p3, f'Skor: {skor_farkli:.2f}', (10, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

cv.imshow('Yuz Embedding & Kosinus Benzerligi', np.hstack([p1, p2, p3]))
cv.waitKey(0)
cv.destroyAllWindows()
