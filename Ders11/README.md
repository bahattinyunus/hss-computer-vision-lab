# Ders 11: OCR (Optik Karakter Tanıma), Otomatik Belge Tarama ve Plaka/Yazı Okuma

Bu derste görüntülerden **belge, tabela, plaka ve karakter okuma** boru hatlarını (pipeline) sıfırdan inşa ediyoruz: CamScanner mantığıyla otomatik 4 köşe belge tarama, saf OpenCV şablon eşleştirme (`cv.matchTemplate`), morfolojik filtreleme ile plaka/tabela bölgesi ayıklama, modern derin öğrenme OCR motorları (`EasyOCR`, `Tesseract`, `PaddleOCR`) ve OCR doğruluğunu ciddi oranda artıran 5 altın ön işleme tekniği.

## Çalıştırma

```bash
cd Ders11
python deneme.py
```

Çalıştırdığında harici bir dosya gerektirmeden sentetik bir eğik belge üretilir; belgenin 4 köşesi otomatik tespit edilir, perspektifi düzeltilir ve `cv.adaptiveThreshold` ile CamScanner tarzı siyah-beyaz tarama çıktısı 3 aşamalı panelde gösterilir. Kapatmak için herhangi bir tuşa bas.

## Konular
1. **Otomatik Belge Tarayıcı (CamScanner Mantığı)**: `cv.approxPolyDP` ile 4 köşe tespiti, köşe sıralama, `cv.warpPerspective` ve `cv.adaptiveThreshold`
2. **Şablon Eşleştirme (`cv.matchTemplate`) ile Klasik Karakter/Sembol Tanıma**: Harici OCR kütüphanesi olmadan `TM_CCOEFF_NORMED` ile `"H-27"` pist/kuyruk kodu okuma
3. **Plaka / Tabela Bölgesi Tespiti**: Morfolojik `TOPHAT`/`BLACKHAT`, Sobel X, Closing ve en-boy oranı (`2.0 < w/h < 5.5`) filtreleme
4. **Modern Derin Öğrenme OCR Motorları**: `EasyOCR`, `Tesseract` ve `PaddleOCR` karşılaştırması + `EasyOCR` ile Türkçe metin okuma
5. **OCR Doğruluğunu Artıran 5 Altın Ön İşleme Tekniği**: Upscaling, Deskewing (`cv.minAreaRect`), Denoising, CLAHE Kontrast ve Thresholding
6. **🧪 Kendin Dene** (Eğik `"HSS-01"` Kuyruk Kodunu `minAreaRect` ile Düzelt) + **📝 4 Pratik Ödev**

---

[← Ana Sayfaya Dön](../README.md)
