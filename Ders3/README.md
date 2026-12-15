# Ders 3: İleri OpenCV (Renk Uzayları, Maskeleme & Eşikleme)

<p align="center">
  <img src="../assets/hsv_ve_maskeleme.jpg" alt="HSV Renk Maskeleme ve Hedef Takibi" width="95%" />
</p>

Bu derste gerçek dünya ışık koşullarında güvenilir görüntü işleme yapmak için **HSV renk uzayı**, **kanalları ayırma**, **kenar koruyan bulanıklaştırma**, **bitwise maskeleme**, **adaptif eşikleme**, **gradyanlar** ve **histogramları** öğreniyoruz.

## Çalıştırma

```bash
cd Ders3
python deneme.py
```

## Konular
1. Renk Uzayları (`BGR`, `GRAY`, `HSV`, `LAB`, `RGB`)
2. Renk Kanallarını Ayırma ve Birleştirme (`split`, `merge`)
3. Bulanıklaştırma Çeşitleri (`blur`, `GaussianBlur`, `medianBlur`, `bilateralFilter`)
4. Bitwise İşlemler ve Dairesel ROI Maskeleme
5. HSV Renk Maskeleme (`inRange` + `morphologyEx`)
6. Eşikleme (`THRESH_BINARY`, `THRESH_OTSU`, `adaptiveThreshold`)
7. Gradyanlar (`Laplacian`, `Sobel`) & Histogramlar (`calcHist`) + 4 Ödev
