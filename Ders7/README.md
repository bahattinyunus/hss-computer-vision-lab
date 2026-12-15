# Ders 7: Perspektif Dönüşümü (Homografi), Mesafe Tahmini ve ArUco Marker

<p align="center">
  <img src="../assets/mesafe_aruco_homografi.jpg" alt="Perspektif Dönüşümü, Mesafe Tahmini ve ArUco Marker" width="95%" />
</p>

Bu derste 2B piksel dünyasından **3B gerçek dünya ölçümüne** geçiyoruz: eğik görüntüleri kuş bakışına çeviren perspektif dönüşümü (homografi), tek kamera ile Pinhole mesafe tahmini, İHA ve robotların otonom inişte kullandığı **ArUco marker** üretme/tespit etme, canlı iniş rehberi HUD'ı ve kamera kalibrasyonu temelleri.

## Çalıştırma

```bash
cd Ders7
python deneme.py
```

## Konular
1. Perspektif Dönüşümü / Homografi (`cv.getPerspectiveTransform`, `cv.warpPerspective`)
2. Pinhole Kamera Modeli ve Tek Kamera ile Mesafe Tahmini (`Z = F * W_gercek / W_piksel`)
3. ArUco Marker Üretme, Tespit Etme ve Köşe Tabanlı Mesafe Ölçümü (`cv.aruco`)
4. Canlı Kamerada ArUco ile Otonom İniş Rehberi (HUD: ID, Mesafe, `dx, dy` Hizalama)
5. Kamera Kalibrasyonu ve Lens Bozulması (`K` matrisi, `cv.undistort`, satranç tahtası akışı) + 🧪 Kendin Dene & 4 Ödev
