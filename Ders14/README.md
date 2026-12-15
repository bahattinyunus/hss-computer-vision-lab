# Ders 14: Vision Transformers (ViT), CLIP, SAM ve Görsel-Dil Modelleri (VLM)

<p align="center">
  <img src="../assets/vlm_sam_ve_edge_ai.jpg" alt="Vision Transformers, CLIP, SAM ve Multimodal VLM Mimarisi" width="95%" />
</p>

Bu derste klasik evrişimli sinir ağlarından (CNN) modern yapay zekânın kalbine — **Vision Transformer (ViT)**, **CLIP**, **YOLO-World / Grounding DINO**, **SAM (Segment Anything)** ve **Multimodal VLM (Gemini / LLaVA)** dünyasına adım atıyoruz. Artık sadece önceden eğitilmiş sabit 80 sınıfla sınırlı kalmayıp, **metin yazarak nesne tespit eden**, **tek tıkla piksel düzeyinde segmentasyon yapan** ve **sahneyi insan gibi yorumlayıp JSON raporu üreten** yeni nesil görsel yapay zekâ mimarilerini öğreniyoruz.

## Çalıştırma

```bash
cd Ders14
python deneme.py
```

Çalıştırdığında `../Resources/Photos/cats.jpg` görüntüsü **%100 saf NumPy + OpenCV** ile Vision Transformer (ViT) yamalarına (patch) bölünür. Görüntü üzerinde herhangi bir yamaya tıklayarak o token'ın tüm sahnedeki diğer yamalara olan **Self-Attention (Kosinüs Benzerliği) Isı Haritasını** anında görebilirsin.
- `1`, `2`, `3` tuşları: Patch boyutunu `16×16`, `32×32` veya `64×64` olarak değiştirir (token sayısının $N^2$ maliyetini canlı gözlemle!).
- Sol tık: Yeni bir **Query Token (Sorgu Yaması)** seçer.
- `q` veya `ESC`: Çıkış.

## Konular
1. **CNN'den Vision Transformer (ViT)'a Devrim**: Yerel alıcı alan (receptive field) vs. küresel Self-Attention, Patch Embedding ve saf NumPy/OpenCV ile patch dikkat ısı haritası
2. **CLIP (Contrastive Language-Image Pretraining) — Zero-Shot Sınıflandırma**: Ortak görsel-metin vektör uzayı, saf NumPy kosinüs benzerliği demosu ve HuggingFace `transformers` (`openai/clip-vit-base-patch32`) ile özel etiket sınıflandırması
3. **Open-Vocabulary Nesne Tespiti: YOLO-World & Grounding DINO**: Sabit COCO sınıflarını aşmak ve `model.set_classes([...])` ile metin isteminden anında tespit
4. **SAM (Segment Anything Model) — Tıkla veya Kutu Çiz, Anında Segmentle!**: Nokta istemi (Point Prompt), kutu istemi (Box Prompt), otomatik maske üretimi ve `ultralytics` `SAM('sam2_b.pt')` kullanımı
5. **Multimodal VLM'ler (Gemini / LLaVA) ile Otonom Sahne Anlama**: İHA / HSS yer istasyonlarında **60 FPS YOLO/Takip + 1–2 FPS VLM** çift hızlı (dual-speed) mimari, anomali tespiti ve yapılandırılmış JSON görev özetleri
6. **🧪 Kendin Dene** (ViT patch boyutları `16 / 32 / 64` ve $N^2$ hesaplama maliyeti deneyi) + **📝 4 Ödev**
