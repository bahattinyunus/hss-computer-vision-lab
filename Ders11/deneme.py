"""
Ders 11 - Otomatik Belge Tarayıcı (CamScanner Mantığı) Demo (deneme.py)
-----------------------------------------------------------------------
Bu script, harici hiçbir görüntü dosyasına ihtiyaç duymadan %100 çalışır:
1. Koyu renkli bir masa üzerinde perspektif olarak eğik duran sentetik bir
   belge görüntüsü üretir.
2. Kenar tespiti (Canny) + Kontur bulma + `cv.approxPolyDP` ile belgenin
   4 köşesini otomatik yakalar.
3. Köşeleri [sol-üst, sağ-üst, sağ-alt, sol-alt] sırasına dizer.
4. `cv.getPerspectiveTransform` ve `cv.warpPerspective` ile belgeyi kuş bakışı
   (düz) hale getirir.
5. `cv.adaptiveThreshold` ile CamScanner tarzı yüksek kontrastlı siyah-beyaz
   tarama çıktısı üretir ve 3 aşamayı yan yana gösterir.

Çalıştırma:
    cd Ders11
    python deneme.py

Çıkmak için herhangi bir tuşa (veya 'q' / ESC) basabilirsin.
"""

import cv2 as cv
import numpy as np


def sentetik_egik_belge_olustur(genislik=800, yukseklik=620):
    """
    Koyu bir masa arka planı üzerine perspektif olarak eğilmiş,
    yazılı ve çerçeveli sentetik bir A4 benzeri belge oluşturur.
    """
    # 1) Düz (temiz) belge sayfasını oluştur (450x600)
    sayfa_w, sayfa_h = 450, 600
    sayfa = np.full((sayfa_h, sayfa_w, 3), 245, dtype=np.uint8)

    # Belge üzerine başlık, çizgiler, sahte rapor metinleri ve kutu çiz
    cv.rectangle(sayfa, (22, 22), (sayfa_w - 22, sayfa_h - 22), (40, 40, 40), 2)
    cv.rectangle(sayfa, (22, 22), (sayfa_w - 22, 95), (30, 50, 90), -1)

    cv.putText(
        sayfa,
        "HSS / IHA UCUS RAPORU",
        (42, 68),
        cv.FONT_HERSHEY_SIMPLEX,
        0.92,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )

    satirlar = [
        ("BELGE NO : TR-2026-H27", 145, 0.72, 2),
        ("GOREV    : OTONOM PIST TARAMA", 190, 0.68, 2),
        ("KUYRUK   : HSS-01", 235, 0.68, 2),
        ("DURUM    : UCUDA HAZIR [OK]", 280, 0.68, 2),
        ("NOTLAR   : Kamera kalibrasyonu", 345, 0.62, 1),
        ("           tamamlandi. OCR ve", 380, 0.62, 1),
        ("           belge tarama aktif.", 415, 0.62, 1),
    ]
    for metin, y_pos, olcek, kalinlik in satirlar:
        cv.putText(
            sayfa,
            metin,
            (40, y_pos),
            cv.FONT_HERSHEY_SIMPLEX,
            olcek,
            (25, 25, 25),
            kalinlik,
            cv.LINE_AA,
        )

    # Alt kısma imza / onay kutusu ekle
    cv.line(sayfa, (40, 465), (sayfa_w - 40, 465), (120, 120, 120), 1)
    cv.rectangle(sayfa, (40, 490), (220, 555), (30, 30, 30), 2)
    cv.putText(
        sayfa,
        "ONAY: H-27",
        (60, 532),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (20, 20, 20),
        2,
        cv.LINE_AA,
    )

    # 2) Koyu masa yüzeyi oluştur (hafif doku + ışık gradyanı ile gerçekçi görünüm)
    rng = np.random.default_rng(42)
    masa = np.full((yukseklik, genislik, 3), (45, 38, 32), dtype=np.uint8)
    gurultu = rng.integers(-8, 9, size=(yukseklik, genislik, 3), dtype=np.int16)
    masa = np.clip(masa.astype(np.int16) + gurultu, 0, 255).astype(np.uint8)

    # 3) Düz sayfayı masaya perspektif eğimle yerleştir
    kaynak_koseler = np.array(
        [[0, 0], [sayfa_w - 1, 0], [sayfa_w - 1, sayfa_h - 1], [0, sayfa_h - 1]],
        dtype=np.float32,
    )
    hedef_koseler = np.array(
        [[195, 70], [585, 110], [665, 555], [135, 515]],
        dtype=np.float32,
    )

    M = cv.getPerspectiveTransform(kaynak_koseler, hedef_koseler)
    egik_sayfa = cv.warpPerspective(sayfa, M, (genislik, yukseklik))

    # Sayfa maskesi ile masanın üzerine temizce yapıştır
    maske = np.ones((sayfa_h, sayfa_w), dtype=np.uint8) * 255
    egik_maske = cv.warpPerspective(maske, M, (genislik, yukseklik))

    sahne = masa.copy()
    sahne[egik_maske > 127] = egik_sayfa[egik_maske > 127]

    # Hafif gölge / düzensiz aydınlatma simülasyonu (adaptiveThreshold farkını görmek için)
    x_grad = np.linspace(0.78, 1.08, genislik, dtype=np.float32)
    aydinlatma = np.tile(x_grad, (yukseklik, 1))[:, :, None]
    sahne = np.clip(sahne.astype(np.float32) * aydinlatma, 0, 255).astype(np.uint8)

    return sahne


def koseleri_sirala(noktalar):
    """
    4 köşe noktasını standart sıraya dizer:
    [0]: sol-üst  (x + y en küçük)
    [1]: sağ-üst  (y - x en küçük)
    [2]: sağ-alt  (x + y en büyük)
    [3]: sol-alt  (y - x en büyük)
    """
    pts = noktalar.reshape(4, 2).astype(np.float32)
    sirali = np.zeros((4, 2), dtype=np.float32)

    toplam = pts.sum(axis=1)
    sirali[0] = pts[np.argmin(toplam)]  # Sol-üst
    sirali[2] = pts[np.argmax(toplam)]  # Sağ-alt

    fark = np.diff(pts, axis=1)  # y - x
    sirali[1] = pts[np.argmin(fark)]    # Sağ-üst
    sirali[3] = pts[np.argmax(fark)]    # Sol-alt

    return sirali


def belge_koselerini_bul(goruntu):
    """
    Görüntüdeki en büyük 4 köşeli konturu (belge sınırını) tespit eder.
    """
    gri = cv.cvtColor(goruntu, cv.COLOR_BGR2GRAY)
    bulanik = cv.GaussianBlur(gri, (5, 5), 0)
    kenarlar = cv.Canny(bulanik, 50, 150)

    # Kopuk kenarları birleştirmek için hafif dilation
    kernel = np.ones((3, 3), np.uint8)
    kenarlar = cv.dilate(kenarlar, kernel, iterations=1)

    konturlar, _ = cv.findContours(kenarlar, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    # Alanı en büyükten küçüğe sırala
    konturlar = sorted(konturlar, key=cv.contourArea, reverse=True)

    for kontur in konturlar[:5]:
        cevre = cv.arcLength(kontur, True)
        yaklasim = cv.approxPolyDP(kontur, 0.02 * cevre, True)
        if len(yaklasim) == 4:
            return koseleri_sirala(yaklasim)

    return None


def perspektif_duzelt(goruntu, sirali_koseler):
    """
    4 köşe koordinatından hedef genişlik/yüksekliği hesaplar ve
    kuş bakışı (top-down) perspektif dönüşümü uygular.
    """
    sol_ust, sag_ust, sag_alt, sol_alt = sirali_koseler

    # Üst ve alt kenar uzunluklarından maksimum genişliği bul
    genislik_alt = np.linalg.norm(sag_alt - sol_alt)
    genislik_ust = np.linalg.norm(sag_ust - sol_ust)
    max_w = int(max(genislik_alt, genislik_ust))

    # Sağ ve sol kenar uzunluklarından maksimum yüksekliği bul
    yukseklik_sag = np.linalg.norm(sag_ust - sag_alt)
    yukseklik_sol = np.linalg.norm(sol_ust - sol_alt)
    max_h = int(max(yukseklik_sag, yukseklik_sol))

    hedef = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype=np.float32,
    )

    M = cv.getPerspectiveTransform(sirali_koseler, hedef)
    duz_belge = cv.warpPerspective(goruntu, M, (max_w, max_h))
    return duz_belge


def camscanner_efekti_uygula(duz_belge):
    """
    Düzeltilmiş belgeyi griye çevirir ve yerel aydınlatma farklarına dayanıklı
    Adaptive Thresholding ile keskin siyah-beyaz taranmış belgeye dönüştürür.
    """
    gri = cv.cvtColor(duz_belge, cv.COLOR_BGR2GRAY)
    taranmis = cv.adaptiveThreshold(
        gri,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY,
        blockSize=21,
        C=10,
    )
    return taranmis


def main():
    print("=" * 60)
    print("Ders 11 - Otomatik 4-Kose Belge Tarayici (CamScanner Mantigi)")
    print("=" * 60)

    # 1. Sentetik eğik belgeyi üret
    sahne = sentetik_egik_belge_olustur()

    # 2. Belgenin 4 köşesini otomatik bul
    koseler = belge_koselerini_bul(sahne)
    if koseler is None:
        raise RuntimeError("4 koseli belge konturu tespit edilemedi!")

    etiketler = ["Sol-Ust", "Sag-Ust", "Sag-Alt", "Sol-Alt"]
    print("Tespit edilen 4 kose koordinati:")
    for ad, (x, y) in zip(etiketler, koseler):
        print(f"  - {ad:<8}: ({x:6.1f}, {y:6.1f})")

    # Tespit görselleştirmesi
    tespit_gorsel = sahne.copy()
    cv.drawContours(tespit_gorsel, [koseler.astype(np.int32)], -1, (0, 255, 0), 3)
    for ad, (x, y) in zip(etiketler, koseler):
        cv.circle(tespit_gorsel, (int(x), int(y)), 8, (0, 0, 255), -1)
        cv.putText(
            tespit_gorsel,
            ad,
            (int(x) + 10, int(y) - 8),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
        )

    # 3. Perspektifi düzelt
    duz_belge = perspektif_duzelt(sahne, koseler)
    print(f"Perspektif duzeltilmis belge boyutu: {duz_belge.shape[1]}x{duz_belge.shape[0]}")

    # 4. CamScanner Adaptive Thresholding
    taranmis = camscanner_efekti_uygula(duz_belge)
    taranmis_bgr = cv.cvtColor(taranmis, cv.COLOR_GRAY2BGR)

    # 5. Üç aşamayı aynı yüksekliğe getirip yan yana birleştir
    hedef_h = 520

    def yukseklige_olcekle(img, h, baslik):
        oran = h / img.shape[0]
        yeni_w = int(img.shape[1] * oran)
        olcekli = cv.resize(img, (yeni_w, h), interpolation=cv.INTER_AREA)
        # Üste başlık şeridi ekle
        serit = np.full((36, yeni_w, 3), (30, 30, 30), dtype=np.uint8)
        cv.putText(
            serit,
            baslik,
            (10, 25),
            cv.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
        return np.vstack([serit, olcekli])

    panel_1 = yukseklige_olcekle(tespit_gorsel, hedef_h, "1. Egik Belge + 4 Kose")
    panel_2 = yukseklige_olcekle(duz_belge, hedef_h, "2. Perspektif Duzeltme")
    panel_3 = yukseklige_olcekle(taranmis_bgr, hedef_h, "3. Adaptive Threshold")

    ayrac = np.full((hedef_h + 36, 8, 3), (90, 90, 90), dtype=np.uint8)
    ozet_ekran = np.hstack([panel_1, ayrac, panel_2, ayrac, panel_3])

    print("Pencere acildi. Kapatmak icin herhangi bir tusa bas...")
    cv.imshow("Ders 11 - Otomatik Belge Tarayici (CamScanner)", ozet_ekran)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
