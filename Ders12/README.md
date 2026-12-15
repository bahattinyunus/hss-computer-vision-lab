# Ders 12: Stereo Görüş (3D Derinlik Haritası), Nokta Bulutu ve Monoküler Derinlik

<p align="center">
  <img src="../assets/stereo_3d_ve_termal.jpg" alt="Stereo 3D Derinlik Haritası, Nokta Bulutu ve Monoküler Derinlik" width="95%" />
</p>

Bu derste iki boyutlu (`2D`) görüntülerden **üç boyutlu (`3D`) dünya ve mesafe bilgisi** çıkarmayı öğreniyoruz: insan gözünün derinlik algısını taklit eden stereo görüş geometrisinden (`Disparity`), OpenCV ile `StereoBM`/`StereoSGBM` eşleştirmesine, metre cinsinden **İHA engel sakınma (Obstacle Avoidance)** karar mekanizmasına, `.ply` **3D nokta bulutu (Point Cloud)** üretimine ve tek kameradan yapay zekâ ile derinlik tahminine (`Depth Anything V2`) kadar uçtan uca ilerliyoruz.

## Çalıştırma

```bash
cd Ders12
python deneme.py
```

Çalıştırdığında tamamen OpenCV + NumPy ile üretilen sentetik bir **Sol / Sağ Stereo Kamera Çifti** (10 m arka plan, 4 m orta engel, 2 m yakın engel) üzerinde `cv.StereoSGBM_create` ile **Disparity & Derinlik Haritası (`COLORMAP_TURBO`)**, nesnelerin metre cinsinden tahmini uzaklıkları ve 3 koridorlu (`SOL / ORTA / SAĞ`) İHA kaçınma kararı görüntülenir. Çıkmak için herhangi bir tuşa bas.

## Konular
1. İnsan Gözü Nasıl Derinlik Algılar? Epipolar Geometri, Baseline (`B`), Odak Uzaklığı (`f`) ve Disparity (`Z = f * B / d`)
2. Stereo Eşleştirme: `cv.StereoBM_create` vs. `cv.StereoSGBM_create` ve `COLORMAP_TURBO` Isı Haritası
3. Disparity Haritasından Metre Cinsinden Derinlik & 3 Koridorlu İHA Engel Sakınma (`SOLA KAÇ / DÜZ GİT / SAĞA KAÇ`)
4. 3D Nokta Bulutu (Point Cloud — `X, Y, Z`) Üretimi, `matplotlib` 3D Görselleştirme ve `.ply` Dışa Aktarma
5. Tek Kameradan Yapay Zekâ ile Derinlik: Monoküler Depth (`Depth Anything V2` / `MiDaS`, Göreli vs. Metrik Derinlik)
6. 🧪 Kendin Dene (2.5 m Altı Kırmızı Tehlike Maskesi) + 📝 4 Pratik Ödev
