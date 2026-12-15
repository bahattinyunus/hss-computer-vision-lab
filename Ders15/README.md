# Ders 15: Termal / Kızılötesi (IR) Görüntü İşleme ve Gece Görüşü

<p align="center">
  <img src="../assets/stereo_3d_ve_termal.jpg" alt="Stereo 3D ve Termal Görüntü İşleme" width="95%" />
</p>

Zorlu hava ve düşük ışık koşullarında çalışan HSS / İHA sistemleri için **Gamma LUT**, **LAB-CLAHE**, **Sis Giderme (Dehazing)**, **Termal (LWIR) Hotspot Tespiti** ve **RGB + Termal Sensör Füzyonu**.

## Çalıştırma

```bash
cd Ders15
python deneme.py
```

## Konular
1. Gamma Düzeltme (`cv.LUT` ile 50× hızlandırma)
2. LAB Uzayında CLAHE (`cv.createCLAHE`) ile Renk Bozmadan Gece Görüşü
3. Sis Giderme (Dehazing) ve `fastNlMeansDenoisingColored`
4. Termal Sahte Renklendirme (`COLORMAP_INFERNO`) ve Hotspot Tespiti
5. RGB + Termal Sensör Füzyonu + 🧪 Alıştırma & 📝 4 Ödev

← [Ana Sayfaya Dön](../README.md)
