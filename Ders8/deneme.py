"""
Ders 8 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders8_Feature_Matching_ve_Optik_Akis.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders8` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Bölüm 2): ORB + BFMatcher + Lowe's Ratio Test + RANSAC Homografi
(`park.jpg` içinden kesilip döndürülen bir parçayı tam sahnede yeniden bulma)
"""

import cv2 as cv
import numpy as np

# 1. Tam sahneyi oku
sahne = cv.imread('../Resources/Photos/park.jpg')
if sahne is None:
    raise FileNotFoundError(
        "Görüntü bulunamadı! Terminalde 'cd Ders8' klasöründe olduğundan emin ol."
    )

h, w = sahne.shape[:2]

# 2. Sahnenin dokusu zengin orta bölgesinden bir parça kes ve 20 derece döndür
y1, y2 = int(h * 0.25), int(h * 0.70)
x1, x2 = int(w * 0.25), int(w * 0.70)
parca_ham = sahne[y1:y2, x1:x2].copy()

ph, pw = parca_ham.shape[:2]
donme_matrisi = cv.getRotationMatrix2D((pw / 2, ph / 2), 20, 0.9)
parca = cv.warpAffine(parca_ham, donme_matrisi, (pw, ph))

# 3. Gri tonlamaya çevir ve ORB ile anahtar noktaları (keypoints) + betimleyicileri (descriptors) çıkar
gray_parca = cv.cvtColor(parca, cv.COLOR_BGR2GRAY)
gray_sahne = cv.cvtColor(sahne, cv.COLOR_BGR2GRAY)

orb = cv.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(gray_parca, None)
kp2, des2 = orb.detectAndCompute(gray_sahne, None)

print(f'Parça anahtar nokta sayısı: {len(kp1)} | Sahne anahtar nokta sayısı: {len(kp2)}')

# 4. BFMatcher (ORB ikili/binary betimleyici kullandığı için NORM_HAMMING seçilir)
bf = cv.BFMatcher(cv.NORM_HAMMING)
eslesmeler = bf.knnMatch(des1, des2, k=2)

# Lowe's Ratio Test: En iyi eşleşme, ikinci en iyi eşleşmeden belirgin biçimde yakınsa kabul et
iyi_eslesmeler = []
for pair in eslesmeler:
    if len(pair) == 2:
        m, n = pair
        if m.distance < 0.75 * n.distance:
            iyi_eslesmeler.append(m)

print(f"Lowe's Ratio Test sonrası güvenilir eşleşme sayısı: {len(iyi_eslesmeler)}")

# 5. Yeterli eşleşme varsa RANSAC Homografi ile parçanın sahnedeki konumunu çiz
sahne_sonuc = sahne.copy()
if len(iyi_eslesmeler) >= 10:
    src_pts = np.float32([kp1[m.queryIdx].pt for m in iyi_eslesmeler]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in iyi_eslesmeler]).reshape(-1, 1, 2)

    H, mask = cv.findHomography(src_pts, dst_pts, cv.RANSAC, 5.0)
    if H is not None:
        inlier_sayisi = int(mask.ravel().sum())
        print(f'RANSAC uyumlu (inlier) eşleşme sayısı: {inlier_sayisi}')

        # Parçanın 4 köşesini tam sahne koordinatlarına dönüştür
        koseler = np.float32([[0, 0], [0, ph - 1], [pw - 1, ph - 1], [pw - 1, 0]]).reshape(-1, 1, 2)
        sahne_koseleri = cv.perspectiveTransform(koseler, H)
        cv.polylines(sahne_sonuc, [np.int32(sahne_koseleri)], True, (0, 255, 0), 3, cv.LINE_AA)
        cv.putText(
            sahne_sonuc,
            f'ESLESME BULUNDU ({inlier_sayisi} inlier)',
            (15, 35),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

# 6. En iyi 40 eşleşmeyi yan yana görselleştir
iyi_eslesmeler = sorted(iyi_eslesmeler, key=lambda x: x.distance)
gorsel = cv.drawMatches(
    parca,
    kp1,
    sahne_sonuc,
    kp2,
    iyi_eslesmeler[:40],
    None,
    flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
)

cv.imshow('Ders 8 - ORB + BFMatcher + RANSAC Homografi', gorsel)
cv.waitKey(0)
cv.destroyAllWindows()
