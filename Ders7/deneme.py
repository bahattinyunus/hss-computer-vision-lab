"""
Ders 7 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders7_Perspektif_Mesafe_ve_ArUco.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders7` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Bölüm 3): Sentetik ArUco Marker Üretme, Perspektif Yerleştirme,
Tespit Etme ve 4 Köşeden Mesafe Tahmini (Saf OpenCV + NumPy)
"""

import cv2 as cv
import numpy as np


def aruco_uret(sozluk, marker_id, boyut_px=180):
    """OpenCV 4.7+ ve eski sürümlerle uyumlu ArUco marker üretici."""
    if hasattr(cv.aruco, 'generateImageMarker'):
        return cv.aruco.generateImageMarker(sozluk, marker_id, boyut_px)
    # OpenCV < 4.7 geriye dönük uyumluluk
    return cv.aruco.drawMarker(sozluk, marker_id, boyut_px)


def aruco_tespit_et(gri_goruntu, sozluk):
    """OpenCV 4.7+ ArucoDetector ve eski sürümlerle uyumlu tespit fonksiyonu."""
    if hasattr(cv.aruco, 'ArucoDetector'):
        parametreler = cv.aruco.DetectorParameters()
        dedektor = cv.aruco.ArucoDetector(sozluk, parametreler)
        return dedektor.detectMarkers(gri_goruntu)
    # OpenCV < 4.7 geriye dönük uyumluluk
    parametreler = cv.aruco.DetectorParameters_create()
    return cv.aruco.detectMarkers(gri_goruntu, sozluk, parameters=parametreler)


# 1. ArUco sözlüğünü seç (4x4 bitlik 50 benzersiz marker -> İHA inişi için ideal)
sozluk = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)

# 2. Beyaz bir test tuvali oluştur (yükseklik=500, genişlik=800)
tuval = np.full((500, 800, 3), 240, dtype=np.uint8)

# 3. İki farklı ArUco marker üret: ID=7 (yakın/büyük) ve ID=23 (uzak ve hafif eğik)
marker_7 = aruco_uret(sozluk, marker_id=7, boyut_px=180)
marker_7_bgr = cv.cvtColor(marker_7, cv.COLOR_GRAY2BGR)
tuval[150:330, 90:270] = marker_7_bgr

marker_23 = aruco_uret(sozluk, marker_id=23, boyut_px=140)
marker_23_bgr = cv.cvtColor(marker_23, cv.COLOR_GRAY2BGR)

# ID=23 marker'ını perspektif dönüşümü ile hafif eğik olarak sağ tarafa yerleştir
kaynak_koseler = np.float32([[0, 0], [140, 0], [140, 140], [0, 140]])
hedef_koseler = np.float32([[490, 175], [615, 195], [600, 315], [475, 305]])
M = cv.getPerspectiveTransform(kaynak_koseler, hedef_koseler)
egik_katman = cv.warpPerspective(marker_23_bgr, M, (800, 500))
maske = cv.warpPerspective(np.full((140, 140), 255, dtype=np.uint8), M, (800, 500))
tuval[maske > 0] = egik_katman[maske > 0]

# 4. Görüntüyü griye çevir ve ArUco marker'ları tespit et
gri = cv.cvtColor(tuval, cv.COLOR_BGR2GRAY)
koseler, idler, _ = aruco_tespit_et(gri, sozluk)

# Pinhole mesafe tahmini sabitleri (örnek kalibrasyon değerleri)
W_GERCEK_CM = 15.0   # Gerçek marker kenar uzunluğu (15 cm)
F_ODAK_PX = 700.0    # Tek seferlik kalibrasyonla bulunan odak uzaklığı (piksel)

if idler is not None:
    for kose, marker_id in zip(koseler, idler.flatten()):
        pts = kose[0]  # 4 köşe: [sol-üst, sağ-üst, sağ-alt, sol-alt]

        # 4 kenar uzunluğunun ortalamasını alarak perspektif eğikliğini dengele
        kenarlar = [
            np.linalg.norm(pts[0] - pts[1]),
            np.linalg.norm(pts[1] - pts[2]),
            np.linalg.norm(pts[2] - pts[3]),
            np.linalg.norm(pts[3] - pts[0]),
        ]
        w_piksel = float(np.mean(kenarlar))

        # Pinhole formülü: Z = (F * W_gercek) / W_piksel
        mesafe_cm = (F_ODAK_PX * W_GERCEK_CM) / w_piksel

        # Marker merkezi
        cx = int(np.mean(pts[:, 0]))
        cy = int(np.mean(pts[:, 1]))

        # Çizimler: 4 köşe çerçevesi, köşe noktaları, merkez ve bilgi etiketi
        cv.polylines(tuval, [pts.astype(np.int32)], isClosed=True, color=(0, 200, 0), thickness=3)
        for p in pts.astype(np.int32):
            cv.circle(tuval, tuple(p), 5, (0, 0, 255), -1)
        cv.circle(tuval, (cx, cy), 5, (255, 0, 0), -1)

        etiket = f'ID:{marker_id} | {w_piksel:.0f}px | Z~{mesafe_cm:.1f} cm'
        cv.putText(tuval, etiket, (cx - 105, int(np.min(pts[:, 1])) - 15),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (20, 120, 20), 2)

        print(f'Marker ID={marker_id} | Merkez=({cx}, {cy}) | '
              f'Ort. Kenar={w_piksel:.1f} px | Tahmini Mesafe={mesafe_cm:.1f} cm')

cv.putText(tuval, 'Ders 7: ArUco Tespiti ve 4-Kose Mesafe Tahmini', (20, 38),
           cv.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2)

cv.imshow('Ders 7 - ArUco ve Mesafe Tahmini', tuval)
cv.waitKey(0)
cv.destroyAllWindows()
