# Ders 16: Gömülü Yapay Zekâ (Edge AI), Quantization, ROS 2, MAVLink & MLOps

<p align="center">
  <img src="../assets/vlm_sam_ve_edge_ai.jpg" alt="Modern Yapay Zekâ ve Gömülü Edge AI" width="95%" />
</p>

Külliyatın final dersinde modellerimizi **NVIDIA Jetson / Raspberry Pi** gibi gömülü donanımlara taşıyor; **INT8 Quantization**, **TensorRT / OpenVINO**, **GStreamer / RTSP**, **ROS 2 & MAVLink** otopilot entegrasyonu ve **Saha MLOps (Active Learning)** döngüsünü öğreniyoruz.

## Çalıştırma

```bash
cd Ders16
python deneme.py
```

## Konular
1. Edge AI Donanımları (Jetson Orin, RPi 5 + Hailo-8, Intel OpenVINO)
2. Quantization Matematiği: FP32 → FP16 → INT8 (Saf NumPy Demo)
3. Pruning, Knowledge Distillation & TensorRT / OpenVINO Export
4. Düşük Gecikmeli Video Akışı: GStreamer & RTSP/UDP
5. ROS 2 (`cv_bridge`) & MAVLink (`pymavlink`) Hedef Komut Mimarisi
6. Saha MLOps: Data Drift & Active Learning + 🧪 Alıştırma & 📝 4 Final Ödev

← [Ana Sayfaya Dön](../README.md)
