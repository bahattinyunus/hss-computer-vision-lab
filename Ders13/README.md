# Ders 13: Yüz Tanıma (Face Recognition), Biyometrik Embedding ve Güvenlik

Bu derste yüz tespitinden bir adım ileri giderek **yüz hizalama (alignment)**, **vektör temsili (embedding)**, **kosinüs benzerliği**, **ArcFace / DeepFace** ve **canlılık tespiti (liveness / anti-spoofing)** kavramlarını öğreniyoruz.

## Çalıştırma

```bash
cd Ders13
python deneme.py
```

## Konular
1. Yüz Tespiti (Detection) vs. Doğrulama (1:1) vs. Tanıma (1:N)
2. Göz Açısı ile Yüz Hizalama (`getRotationMatrix2D` + `warpAffine`)
3. Embedding Vektörü ve Kosinüs Benzerliği (Saf NumPy + OpenCV)
4. Modern Derin Yüz Tanıma (`ArcFace`, `DeepFace`)
5. Canlılık Tespiti (Liveness / Anti-Spoofing) & KVKK / Etik
6. 🧪 Eşik & FAR/FRR Dengesi + 📝 4 Ödev

← [Ana Sayfaya Dön](../README.md)
