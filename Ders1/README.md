# Ders 1: NumPy ve Görüntü Temelleri

<p align="center">
  <img src="../assets/bgr_ve_koordinat.jpg" alt="Koordinat Sistemi ve BGR Renk Sırası" width="95%" />
</p>

Bu derste OpenCV'nin temelini oluşturan **NumPy matris mantığını** öğreniyoruz: piksel değerleri, `uint8` veri tipi, 3 kanallı BGR dizileri, dilimleme (slicing), `.copy()` tuzağı, `uint8` taşması (`img + 80` vs `cv.add`) ve boolean maskeleme.

## Çalıştırma

```bash
cd Ders1
python deneme.py
```

## Konular
1. Görüntü = Sayı Matrisi (8×8 matris, gri gradyan)
2. Renkli Görüntüler (3 kanal BGR, `shape`, `ndim`, `size`, `dtype`)
3. Dilimleme ve `.copy()` Tuzağı
4. Parlaklık, Negatif Görüntü ve `uint8` Taşma (Overflow) Farkı
5. Koşullu Filtreleme (Boolean Masking) + Satranç Tahtası Alıştırması & 4 Ödev
