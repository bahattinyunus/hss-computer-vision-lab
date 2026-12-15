"""
Ders 12: Stereo Görüş (3D Derinlik Haritası) ve Metre Cinsinden Mesafe Tahmini
=============================================================================
100% saf OpenCV + NumPy ile sentetik bir Sol/Sağ stereo kamera çifti üretir,
cv.StereoSGBM_create kullanarak disparity (kayma) haritasını hesaplar,
COLORMAP_TURBO ısı haritası ile görselleştirir ve nesnelerin metre cinsinden
uzaklıkları ile 3 koridorlu İHA engel sakınma kararını ekrana yazar.
"""

import cv2 as cv
import numpy as np


def sentetik_stereo_cifti_uret(genislik=640, yukseklik=400, f=500.0, B=0.12):
    """
    Zengin dokulu (textured) sentetik bir Sol ve Sağ stereo görüntü çifti üretir.

    Kamera parametreleri:
        f : Odak uzaklığı (piksel)
        B : İki kamera arası mesafe / Baseline (metre)

    Disparity formülü: d = (f * B) / Z
        - Arka plan  : Z = 10.0 m -> d = 6 px
        - Orta engel : Z =  4.0 m -> d = 15 px
        - Yakın engel: Z =  2.0 m -> d = 30 px
    """
    rng = np.random.default_rng(42)

    def dokulu_yuzey(h, w, temel_bgr, kontrast=45):
        """Stereo eşleştirmenin net çalışması için yüksek frekanslı doku üretir."""
        gurultu = rng.integers(-kontrast, kontrast + 1, size=(h, w, 3), dtype=np.int16)
        yuzey = np.clip(np.array(temel_bgr, dtype=np.int16) + gurultu, 0, 255).astype(np.uint8)
        # Hafif dikey/yatay ızgara ekleyerek blok eşleştirmeyi daha da keskinleştir
        yuzey[::16, :, :] = np.clip(yuzey[::16, :, :].astype(np.int16) - 25, 0, 255).astype(np.uint8)
        yuzey[:, ::16, :] = np.clip(yuzey[:, ::16, :].astype(np.int16) - 25, 0, 255).astype(np.uint8)
        return yuzey

    # 1. Arka plan (Z = 10.0 m -> d_bg = 6 px)
    d_bg = int(round((f * B) / 10.0))
    arka_plan = dokulu_yuzey(yukseklik, genislik + d_bg + 20, temel_bgr=(120, 105, 85), kontrast=35)
    sol = arka_plan[:, :genislik].copy()
    sag = arka_plan[:, d_bg:d_bg + genislik].copy()

    # 2. Orta mesafeli nesne (Z = 4.0 m -> d_orta = 15 px) - Sağ koridorda
    d_orta = int(round((f * B) / 4.0))
    x1, y1, w1, h1 = 420, 120, 130, 170
    nesne_orta = dokulu_yuzey(h1, w1, temel_bgr=(60, 170, 210), kontrast=55)
    cv.rectangle(nesne_orta, (12, 12), (w1 - 12, h1 - 12), (255, 255, 255), 2)
    sol[y1:y1 + h1, x1:x1 + w1] = nesne_orta
    sag[y1:y1 + h1, x1 - d_orta:x1 - d_orta + w1] = nesne_orta

    # 3. Yakın engel (Z = 2.0 m -> d_yakin = 30 px) - Orta koridorda
    d_yakin = int(round((f * B) / 2.0))
    x2, y2, w2, h2 = 240, 150, 130, 180
    nesne_yakin = dokulu_yuzey(h2, w2, temel_bgr=(65, 85, 225), kontrast=60)
    cv.circle(nesne_yakin, (w2 // 2, h2 // 2), 38, (240, 240, 240), 3)
    sol[y2:y2 + h2, x2:x2 + w2] = nesne_yakin
    sag[y2:y2 + h2, x2 - d_yakin:x2 - d_yakin + w2] = nesne_yakin

    nesneler = [
        {"ad": "Yakin Engel", "gercek_z": 2.0, "kutu": (x2, y2, w2, h2)},
        {"ad": "Orta Engel",  "gercek_z": 4.0, "kutu": (x1, y1, w1, h1)},
        {"ad": "Arka Plan",   "gercek_z": 10.0, "kutu": (90, 50, 110, 80)},
    ]
    return sol, sag, nesneler


def main():
    # Kamera kalibrasyon sabitleri
    f = 500.0   # Odak uzaklığı (piksel)
    B = 0.12    # Baseline: iki kamera merkezi arası mesafe (metre)
    num_disp = 64  # 16'nın katı olmalı (maksimum aranacak kayma)

    # 1. Sentetik stereo görüntü çiftini oluştur
    sol, sag, nesneler = sentetik_stereo_cifti_uret(f=f, B=B)
    sol_gri = cv.cvtColor(sol, cv.COLOR_BGR2GRAY)
    sag_gri = cv.cvtColor(sag, cv.COLOR_BGR2GRAY)

    # 2. StereoSGBM (Semi-Global Block Matching) ile Disparity hesapla
    block_size = 7
    sgbm = cv.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 1 * block_size * block_size,
        P2=32 * 1 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=50,
        speckleRange=2,
        mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    # OpenCV SGBM çıktısı 16 ile çarpılmış sabit noktalı (fixed-point) tam sayıdır
    disparity_ham = sgbm.compute(sol_gri, sag_gri)
    disparity = disparity_ham.astype(np.float32) / 16.0

    # 3. Disparity -> Metre cinsinden derinlik: Z = (f * B) / d
    derinlik_m = np.full_like(disparity, np.nan, dtype=np.float32)
    gecerli = disparity > 1.0
    derinlik_m[gecerli] = (f * B) / disparity[gecerli]

    # 4. Disparity haritasını COLORMAP_TURBO ile ısı haritasına dönüştür
    disp_norm = np.clip((disparity / 36.0) * 255.0, 0, 255).astype(np.uint8)
    isi_haritasi = cv.applyColorMap(disp_norm, cv.COLORMAP_TURBO)
    # Sol kenardaki ölü bölgeyi (num_disp piksel) koyulaştır
    isi_haritasi[:, :num_disp] = (isi_haritasi[:, :num_disp] * 0.25).astype(np.uint8)

    # 5. Nesne bölgelerindeki tahmini mesafeyi hesapla ve üzerine yaz
    sol_hud = sol.copy()
    print("=== Stereo SGBM Mesafe Tahminleri ===")
    for nesne in nesneler:
        x, y, w, h = nesne["kutu"]
        bolge_z = derinlik_m[y + 10:y + h - 10, x + 10:x + w - 10]
        gecerli_z = bolge_z[np.isfinite(bolge_z)]
        tahmin_z = float(np.median(gecerli_z)) if gecerli_z.size > 0 else float("nan")
        print(f"- {nesne['ad']:12s} | Gercek: {nesne['gercek_z']:4.1f} m | Tahmin: {tahmin_z:4.2f} m")

        renk = (0, 0, 255) if tahmin_z < 2.5 else ((0, 220, 255) if tahmin_z < 5.0 else (0, 255, 120))
        cv.rectangle(sol_hud, (x, y), (x + w, y + h), renk, 2)
        etiket = f"{nesne['ad']}: {tahmin_z:.2f} m"
        cv.putText(sol_hud, etiket, (x, max(22, y - 8)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.52, renk, 2, cv.LINE_AA)

    # 6. 3 Koridorlu İHA Engel Sakınma Kararı (Ölü bölge sonrası: x >= num_disp)
    gecerli_alan = derinlik_m[:, num_disp:]
    koridor_w = gecerli_alan.shape[1] // 3
    koridor_adlari = ["SOL", "ORTA", "SAG"]
    koridor_mesafeleri = {}

    for i, ad in enumerate(koridor_adlari):
        dilim = gecerli_alan[:, i * koridor_w:(i + 1) * koridor_w]
        vals = dilim[np.isfinite(dilim)]
        # %15 yüzdelik dilim: tek piksellik gürültüyü eler ama yakın engeli kaçırmaz
        koridor_mesafeleri[ad] = float(np.percentile(vals, 15)) if vals.size > 0 else 10.0

        # Isı haritasına koridor çizgisi ve mesafesi ekle
        cx = num_disp + i * koridor_w
        if i > 0:
            cv.line(isi_haritasi, (cx, 0), (cx, isi_haritasi.shape[0]), (255, 255, 255), 1)
        cv.putText(isi_haritasi, f"{ad}: {koridor_mesafeleri[ad]:.1f}m",
                   (cx + 10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv.LINE_AA)

    if koridor_mesafeleri["ORTA"] > 3.5:
        karar = "KARAR: DUZ GIT (Yol Acik)"
    elif koridor_mesafeleri["SOL"] >= koridor_mesafeleri["SAG"]:
        karar = "KARAR: SOLA KAC (Orta Engelli)"
    else:
        karar = "KARAR: SAGA KAC (Orta Engelli)"

    print(f"Koridorlar -> {koridor_mesafeleri} | {karar}")

    # Başlık şeritleri ve alt HUD paneli
    cv.putText(sol_hud, "Sol Kamera + Metre Tahmini", (12, 26),
               cv.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv.LINE_AA)
    cv.rectangle(isi_haritasi, (0, isi_haritasi.shape[0] - 38),
                 (isi_haritasi.shape[1], isi_haritasi.shape[0]), (20, 20, 20), -1)
    cv.putText(isi_haritasi, karar, (15, isi_haritasi.shape[0] - 12),
               cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2, cv.LINE_AA)

    panel = np.hstack([sol_hud, isi_haritasi])
    cv.imshow("Ders 12 - Stereo SGBM Derinlik Haritasi (COLORMAP_TURBO)", panel)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
