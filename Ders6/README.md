# Ders 6: Çoklu Nesne Takibi (Tracking), Kalman Filtresi ve PID Kontrol

<p align="center">
  <img src="../assets/tracking_kalman_pid.jpg" alt="Çoklu Nesne Takibi, Kalman Filtresi ve PID Kontrol" width="95%" />
</p>

Bu derste tek karelik nesne tespitinin ötesine geçip **zaman boyunca kimlik koruyan takip (tracking)**, gürültülü veya kaybolan ölçümleri öngören **Kalman Filtresi** ve piksel hatasını (`dx, dy`) yumuşak servo/gimbal hareketine dönüştüren **PID Kontrolör** mimarilerini sıfırdan inşa ediyoruz.

## Çalıştırma

```bash
cd Ders6
python deneme.py
```

## Konular
1. Tespit (Detection) vs. Takip (Tracking) Farkı ve **Centroid Tracker** (Öklid mesafesi ile ID eşleştirme)
2. **Hedef İzi (Trajectory)** Çizme (`collections.deque(maxlen=30)` ile solan hareket izi)
3. **YOLO + ByteTrack** ile Çoklu Nesne Takibi (`model.track(..., persist=True, tracker='bytetrack.yaml')`)
4. **Kalman Filtresi** (`cv.KalmanFilter`) ile Konum & Hız Tahmini ve Kör Nokta (Occlusion) Öngörüsü
5. **PID Kontrolör** (`Kp, Ki, Kd`) ile Piksel Hatasından Servo / Gimbal Komutuna + Canlı Taret Simülasyonu
6. 🧪 Kendin Dene (PID Salınım / Overshoot Deneyi) + 📝 4 Pratik Ödev
