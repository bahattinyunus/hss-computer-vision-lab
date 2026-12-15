# Ders 5: Derin Öğrenme ile Nesne Tespiti — YOLO Derinlemesine ve Özel Veri Seti Eğitimi

<p align="center">
  <img src="../assets/pipeline_akis.jpg" alt="YOLO Nesne Tespiti ve Özel Eğitim Akışı" width="95%" />
</p>

Bu derste klasik görüntü işlemenin sınırlarını aşarak **YOLO (You Only Look Once)** mimarisinin perde arkasına iniyoruz: IoU ve Non-Maximum Suppression (NMS) matematiğini saf Python/OpenCV ile görselleştiriyor, YOLOv8 ile güven skoru (`conf`) ve sınıf filtreleme (`classes`) uyguluyor, videoda gerçek zamanlı **HSS / İHA hedef kilitlenme (`dx, dy`) + FPS** sistemi kuruyor ve kendi özel veri setimizle YOLO eğitiminin tüm adımlarını öğreniyoruz.

## Çalıştırma

```bash
cd Ders5
python deneme.py
```

1. `Ders5_YOLO_ve_Ozel_Egitim.ipynb` dosyasını ders notu olarak aç.
2. İstediğin kod hücresini kopyalayıp `deneme.py` içine yapıştır ve çalıştır.
3. Fotoğraf pencerelerini kapatmak için herhangi bir tuşa, video pencerelerini kapatmak için `q` tuşuna bas.
4. YOLO örnekleri için bir kez `pip install ultralytics` kurman yeterlidir (IoU, NMS ve etiket doğrulama hücreleri ek kurulum gerektirmez).

## Konular
1. **IoU (Intersection over Union) ve NMS (`cv.dnn.NMSBoxes`)** — Saf Python/NumPy/OpenCV ile çakışan kutu temizleme
2. **YOLOv8 ile Görüntüde Nesne Tespiti ve Güven Skoru (`conf`)** — `box.cls`, `box.conf`, `box.xyxy` ve `conf=0.25` vs `0.75`
3. **Sınıf Filtreleme (`classes`) ve Videoda YOLO + `dx, dy` Hedef Kilitlenme** — Özel HSS HUD + canlı FPS
4. **Kendi Özel Veri Setinle YOLO Eğitimi (HSS / İHA Rehberi)** — Klasör yapısı, normalize `.txt` etiketler, `data.yaml` doğrulama ve `model.train(...)`
5. **Model Değerlendirme Metrikleri** — Confusion Matrix (`TP, FP, FN`), `Precision`, `Recall`, `mAP50`, `mAP50-95`
6. **🧪 Kendin Dene & 📝 Ödevler** — Güvenlik kamerası kişi sayacı ve 4 uygulamalı ödev

---
[← Ana Sayfaya Dön](../README.md)
