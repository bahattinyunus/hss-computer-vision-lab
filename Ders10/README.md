# Ders 10 (Capstone): Uçtan Uca HSS / İHA Görüntü İşleme Mimarisi ve Optimizasyon

<p align="center">
  <img src="../assets/tracking_kalman_pid.jpg" alt="HSS Hedef Takibi, Durum Makinesi ve Telemetri Mimarisi" width="95%" />
</p>

Bu bitirme (Capstone) dersinde tek tek öğrendiğimiz görüntü işleme tekniklerini **gerçek zamanlı, üretime hazır bir HSS / İHA hedef takip mimarisine** dönüştürüyoruz: aşama bazlı performans profilleme, multi-threading ile gecikmesiz kare okuma, kenar cihazlar için model optimizasyonu (ONNX / TensorRT / OpenVINO), durum makinesi (FSM) tasarımı ve JSONL telemetri kaydı.

## Çalıştırma

```bash
cd Ders10
python deneme.py
```

Çalıştırdığında `../Resources/Videos/dog.mp4` üzerinde tam entegre **HSS Akıllı Hedef Takip Sistemi** açılır ve kare bazlı telemetri verilerini `telemetri.jsonl` dosyasına kaydeder. Çıkmak için `q` veya `ESC` tuşuna bas.

## Sistem Mimarisi

```text
[ThreadedVideoStream] -> [MOG2 + Kontur Dedektörü] -> [HSSStateMachine (FSM)] -> [HUD + Telemetri (.jsonl)]
   (Arka Plan Thread)        (Ön İşleme & Tespit)       SEARCHING -> TRACKING       dx, dy, FPS, Gecikme (ms)
                                                          -> LOCKED -> LOST
```

## Konular
1. Performans Ölçümü ve Profilleme (`time.perf_counter`, darboğaz tespiti)
2. Multi-Threading ile Gecikmesiz Kamera Okuma (`ThreadedVideoStream`, `threading.Lock`)
3. Model Optimizasyonu ve Dağıtım (ONNX, TensorRT, OpenVINO, FP16, `cv.dnn.readNetFromONNX`)
4. Durum Makinesi (Finite State Machine) Tasarımı (`SEARCHING -> TRACKING -> LOCKED -> LOST`)
5. Telemetri Kaydı (`JSONL` uçuş/test logu + `cv.VideoWriter` ile video kayıt)
6. **Büyük Capstone**: Entegre HSS Akıllı Hedef Takip Sistemi (`deneme.py`)
7. 🧪 Kendin Dene (30 Kare Kilitlenme & Ekran Görüntüsü Kaydı) + 📝 4 Bitirme Projesi Görevi
