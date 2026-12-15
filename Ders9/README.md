# Ders 9: Görüntü Segmentasyonu, Poz Tahmini (Pose) ve Gelişmiş Yapay Zekâ Görevleri

Bu derste nesnelerin sadece "nerede" olduğunu kutu (Bounding Box) ile göstermekle yetinmeyip, **piksel düzeyinde sınırlarını çıkarmayı (Segmentasyon)** ve insan vücudunun **eklem/iskelet noktalarını (Pose Estimation)** tespit etmeyi öğreniyoruz. Klasik OpenCV algoritmalarından modern YOLOv8 segmentasyon, poz tahmini ve hava/İHA görüntüleri için yönelimli kutulara (**OBB**) uzanan kapsamlı bir yolculuk yapıyoruz.

## Çalıştırma

```bash
cd Ders9
python deneme.py
```

## Konular
1. Kutu (Detection) vs. Piksel Maskesi (Segmentation) — Semantic ve Instance Segmentasyon farkı
2. Klasik Segmentasyon 1: K-Means ile Renk Kümeleme (`cv.kmeans`, renk paleti çıkarımı ve bölge sadeleştirme)
3. Klasik Segmentasyon 2: GrabCut ile Ön Plan / Arka Plan Ayırma (`cv.grabCut`)
4. Klasik Segmentasyon 3: Watershed Algoritması (`cv.distanceTransform`, `cv.connectedComponents`, `cv.watershed`) ile bitişik nesneleri ayırma
5. Derin Öğrenme ile Instance Segmentation (`yolov8n-seg.pt`), Pose Estimation (`yolov8n-pose.pt`) ve İHA/Uydu görüntüleri için OBB (Oriented Bounding Box)
6. 🧪 Kendin Dene (Portre / Bokeh Efekti) + 📝 4 Pratik Ödev
