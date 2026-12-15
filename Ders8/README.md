# Ders 8: Öznitelik Eşleştirme, Optik Akış ve Panorama

Bu derste klasik filtreleme ve nesne tespitinin ötesine geçerek **görüntüler arası geometrik ilişki kurmayı, piksel düzeyinde hareket tahmini yapmayı ve birden fazla kareyi tek bir panoramada birleştirmeyi** öğreniyoruz: köşe/anahtar nokta dedektörleri (Harris, Shi-Tomasi, ORB), `BFMatcher` + Lowe's Ratio Test + RANSAC homografi ile nesne bulma, Lucas-Kanade seyrek optik akış, Farneback yoğun optik akış (GPS'siz İHA hız/ego-motion tahmini) ve `cv.Stitcher_create()` ile otomatik panorama birleştirme.

## Çalıştırma

```bash
cd Ders8
python deneme.py
```

## Konular
1. Köşe ve Anahtar Noktalar: Harris (`cv.cornerHarris`), Shi-Tomasi (`cv.goodFeaturesToTrack`) ve ORB (`cv.ORB_create`)
2. Öznitelik Eşleştirme (`BFMatcher`, `knnMatch`, Lowe's Ratio Test) ve Homografi + RANSAC (`cv.findHomography`)
3. Seyrek Optik Akış — Lucas-Kanade (`cv.calcOpticalFlowPyrLK`) ile Hareket İzleri
4. Yoğun Optik Akış — Farneback (`cv.calcOpticalFlowFarneback`) ile HSV Hareket Haritası ve GPS'siz İHA Hız Tahmini
5. Görüntü Birleştirme / Panorama (`cv.Stitcher_create`)
6. 🧪 Kendin Dene (Farneback Hareket Dedektörü) + 📝 4 Pratik Ödev
