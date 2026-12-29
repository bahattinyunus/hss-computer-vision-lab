> *“İnsan bu dünyaya ilim ve dua vasıtasıyla tekemmül etmek için gelmiştir.”*  
> — **Bediüzzaman Said Nursî**

<p align="center">
  <img src="assets/lab_banner.jpg" alt="HSS Computer Vision Lab - 16 Derslik Tam Külliyat Banner" width="100%" />
</p>

<h1 align="center">HSS Computer Vision Lab</h1>

<p align="center">
  Sıfırdan klasik görüntü işlemeye, YOLO & ByteTrack'e, Kalman & PID kontrolüne, Stereo 3D'ye, OCR'a, Vision Transformers (ViT/CLIP/SAM) & VLM'lere, Termal/Gece Görüşüne ve gömülü Edge AI (INT8/TensorRT/ROS 2) mimarisine uzanan <strong>16 derslik kapsamlı Python & OpenCV külliyatı</strong>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV 4.x" />
  <img src="https://img.shields.io/badge/NumPy-Matris%20İşlemleri-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/16%20Ders-Tam%20Külliyat-10B981?style=for-the-badge" alt="16 Ders Tam Külliyat" />
</p>

---

## İçindekiler

- [16 Derslik Tam Müfredat](#16-derslik-tam-müfredat)
- [Kurulum ve Çalışma Yöntemi](#kurulum-ve-çalışma-yöntemi)
- [Klasör Yapısı](#klasör-yapısı)
- [Görsel Kavram Haritaları](#görsel-kavram-haritaları)
- [OpenCV & CV Mühendisliği Hızlı Başvuru Tablosu](#opencv--cv-mühendisliği-hızlı-başvuru-tablosu)
- [Sık Yapılan Hatalar ve İpuçları](#sık-yapılan-hatalar-ve-ipuçları)
- [Kaynaklar](#kaynaklar)

---

## 16 Derslik Tam Müfredat

Her ders kendi klasöründe; **açıklamalı Jupyter Notebook ders notu**, dış bağımlılık gerektirmeden tek başına çalışan **`deneme.py`** dosyası, ders içi **kendin dene (🧪)** alıştırması ve **4 uygulamalı ödev (📝)** içerir.

### Faz 1 — Temeller ve Klasik Görüntü İşleme (Ders 1–4)

| Ders | Başlık | İçerik & Öne Çıkan Kavramlar | Klasör / Notebook |
| :---: | :--- | :--- | :--- |
| **Ders 1** | **NumPy ve Görüntü Temelleri** | Piksel & matris mantığı, `uint8`, 3 kanallı BGR, dilimleme, `.copy()` tuzağı, `cv.add` overflow farkı, boolean maskeleme | [Ders1/](Ders1/) • [Notebook](Ders1/Ders1_NumPy_ve_Goruntu_Temelleri.ipynb) |
| **Ders 2** | **OpenCV Temelleri** | Görüntü/video/webcam okuma, `resize`, şekil & yazı çizme (HUD), `GaussianBlur`, `Canny`, `dilate/erode`, dönüşümler, konturlar | [Ders2/](Ders2/) • [Notebook](Ders2/Ders2_OpenCV_Temeller.ipynb) |
| **Ders 3** | **İleri OpenCV** | Renk uzayları (`HSV`, `LAB`), kanal ayırma (`split/merge`), `medianBlur` & `bilateralFilter`, bitwise & HSV hedef maskeleme (`inRange`), Otsu & Adaptif eşikleme, gradyanlar, histogramlar | [Ders3/](Ders3/) • [Notebook](Ders3/Ders3_Ileri_OpenCV.ipynb) |
| **Ders 4** | **Klasik Nesne Tespiti, Takip & YOLO'ya Giriş** | Haar Cascade yüz tespiti, canlı FPS ölçümü, HSS hedef kilitlenme HUD & sapma vektörü (`dx, dy`), MOG2 hareket takibi, YOLOv8'e giriş | [Ders4/](Ders4/) • [Notebook](Ders4/Ders4_Nesne_Tespiti_ve_Takip.ipynb) |

### Faz 2 — Derin Öğrenme, Takip, Kontrol ve Geometri (Ders 5–8)

| Ders | Başlık | İçerik & Öne Çıkan Kavramlar | Klasör / Notebook |
| :---: | :--- | :--- | :--- |
| **Ders 5** | **YOLO Derinlemesine & Özel Veri Seti Eğitimi** | IoU & NMS (`cv.dnn.NMSBoxes`), `conf` & sınıf filtreleme, video + `dx, dy` HUD, özel veri seti (`.txt`, `data.yaml`), `model.train()`, `Precision / Recall / mAP` | [Ders5/](Ders5/) • [Notebook](Ders5/Ders5_YOLO_ve_Ozel_Egitim.ipynb) |
| **Ders 6** | **Çoklu Nesne Takibi, Kalman Filtresi & PID Kontrol** | Centroid Tracker, hedef izi (`deque`), YOLO + **ByteTrack**, `cv.KalmanFilter` konum/hız tahmini, `dx, dy` hatasından servo/gimbal komutu üreten **PID Kontrolör** | [Ders6/](Ders6/) • [Notebook](Ders6/Ders6_Tracking_Kalman_ve_PID.ipynb) |
| **Ders 7** | **Perspektif (Homografi), Mesafe Tahmini & ArUco** | 4 noktalı `warpPerspective` kuşbakışı dönüşüm, Pinhole kamera modeli (`Z = (F × W) / P`), **ArUco Marker** üretme/tespit (`cv.aruco`), otonom iniş HUD'u, lens kalibrasyonu | [Ders7/](Ders7/) • [Notebook](Ders7/Ders7_Perspektif_Mesafe_ve_ArUco.ipynb) |
| **Ders 8** | **Öznitelik Eşleştirme, Optik Akış & Panorama** | Harris, Shi-Tomasi, **ORB**, `BFMatcher` + Lowe's Ratio Test + RANSAC Homografi, **Lucas-Kanade** & **Farneback** Optik Akış (GPS'siz İHA hareket analizi), `cv.Stitcher` panorama | [Ders8/](Ders8/) • [Notebook](Ders8/Ders8_Feature_Matching_ve_Optik_Akis.ipynb) |

### Faz 3 — Segmentasyon, Sistem Mimarisi, OCR ve 3D Görüş (Ders 9–12)

| Ders | Başlık | İçerik & Öne Çıkan Kavramlar | Klasör / Notebook |
| :---: | :--- | :--- | :--- |
| **Ders 9** | **Segmentasyon, Poz Tahmini (Pose) & OBB** | K-Means renk kümeleme, **GrabCut** ön plan ayırma, **Watershed** bitişik nesne sayma, `yolov8n-seg` piksel maskesi, `yolov8n-pose` iskelet eklemleri, hava görüntüleri için **OBB** | [Ders9/](Ders9/) • [Notebook](Ders9/Ders9_Segmentasyon_ve_Pose.ipynb) |
| **Ders 10** | **HSS / İHA Sistem Mimarisi, Optimizasyon & Capstone** | `time.perf_counter` profilleme, **Multi-Threaded** kamera (`ThreadedVideoStream`), ONNX/TensorRT, **Durum Makinesi** (`SEARCHING → TRACKING → LOCKED → LOST`), JSONL telemetri & Capstone | [Ders10/](Ders10/) • [Notebook](Ders10/Ders10_HSS_Mimari_Optimizasyon_Capstone.ipynb) |
| **Ders 11** | **OCR, Otomatik Belge Tarama & Plaka Okuma** | 4 köşeli CamScanner belge tarayıcı (`approxPolyDP` + `warpPerspective`), `cv.matchTemplate` karakter okuma, morfolojik plaka tespiti, `EasyOCR` / `Tesseract` / `PaddleOCR`, `minAreaRect` deskew | [Ders11/](Ders11/) • [Notebook](Ders11/Ders11_OCR_ve_Belge_Tarama.ipynb) |
| **Ders 12** | **Stereo 3D Derinlik, Nokta Bulutu & Depth Anything** | Epipolar geometri, `Z = (f × B) / d`, `StereoBM` vs `StereoSGBM`, 3 koridorlu İHA engel sakınma, 3D Nokta Bulutu (`.ply`), monoküler derinlik (**Depth Anything V2**) | [Ders12/](Ders12/) • [Notebook](Ders12/Ders12_Stereo_3D_ve_Derinlik.ipynb) |

### Faz 4 — Biyometri, Modern Yapay Zekâ (VLM), Termal ve Edge AI (Ders 13–16)

| Ders | Başlık | İçerik & Öne Çıkan Kavramlar | Klasör / Notebook |
| :---: | :--- | :--- | :--- |
| **Ders 13** | **Yüz Tanıma, Biyometrik Embedding & Güvenlik** | Detection vs 1:1 Verification vs 1:N Identification, göz açısıyla yüz hizalama, **Embedding & Kosinüs Benzerliği**, ArcFace / `DeepFace`, **Liveness (Anti-Spoofing)** & KVKK | [Ders13/](Ders13/) • [Notebook](Ders13/Ders13_Yuz_Tanima_ve_Embedding.ipynb) |
| **Ders 14** | **Vision Transformers (ViT), CLIP, SAM & VLM** | Patch Embedding & Global Self-Attention, **CLIP** Zero-Shot arama, **YOLO-World** Open-Vocabulary tespit, **SAM (Segment Anything)**, Dual-Speed (YOLO + **VLM**) İHA yer istasyonu | [Ders14/](Ders14/) • [Notebook](Ders14/Ders14_ViT_CLIP_SAM_ve_VLM.ipynb) |
| **Ders 15** | **Termal / IR Görüntü İşleme & Gece Görüşü** | **Gamma LUT** (50× hızlı), **LAB-CLAHE** renk bozmadan gece görüşü, sis giderme (Dehazing), `COLORMAP_INFERNO` **Hotspot** tespiti, **RGB + Termal Sensör Füzyonu** | [Ders15/](Ders15/) • [Notebook](Ders15/Ders15_Termal_Gece_Gorusu_ve_Iyilestirme.ipynb) |
| **Ders 16** | **Edge AI, Quantization (INT8), ROS 2, MAVLink & MLOps** | Jetson Orin / RPi 5 + Hailo, **FP32 → INT8 Quantization** matematiği, TensorRT / OpenVINO, **GStreamer & RTSP/UDP**, **ROS 2 (`cv_bridge`) & MAVLink**, Active Learning MLOps | [Ders16/](Ders16/) • [Notebook](Ders16/Ders16_Edge_AI_Quantization_ROS2_MLOps.ipynb) |

---

## Kurulum ve Çalışma Yöntemi

### 1. Depoyu indir ve kütüphaneleri kur

```bash
git clone https://github.com/bahattinyunus/hss-computer-vision-lab.git
cd hss-computer-vision-lab

# (Opsiyonel) Sanal ortam oluştur
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Temel paketleri kur (opencv-python, numpy, matplotlib)
pip install -r requirements.txt
```

> **Opsiyonel Derin Öğrenme / OCR / VLM Paketleri:**
> - Ders 4, 5, 6, 9, 10, 14, 16 (YOLO / SAM / Export): `pip install ultralytics`
> - Ders 11 (OCR): `pip install easyocr`
> - Ders 12 & 14 (Depth Anything / CLIP): `pip install transformers torch pillow`
> - Ders 13 (ArcFace): `pip install deepface`
>
> *(Not: Tüm 16 dersin `deneme.py` dosyaları ve klasik OpenCV hücreleri ekstra indirme olmadan yalnızca `requirements.txt` ile doğrudan çalışır!)*

### 2. Dersler nasıl işlenir?

> **Önemli:** Notebook dosyaları Jupyter içinde çalıştırılmak için değil, **ders notu ve kod deposu** olarak hazırlanmıştır. `cv.imshow()` pencereleri terminalden çalıştırılan `.py` script'lerinde çok daha kararlı çalışır.

1. Çalışacağın dersin klasörüne gir (örneğin `cd Ders12`).
2. O klasördeki `.ipynb` dosyasını aç, sıradaki kod hücresini kopyalayıp **`deneme.py`** içine yapıştır.
3. Terminalde çalıştır:
   ```bash
   python deneme.py
   ```
4. Fotoğraf pencerelerini **herhangi bir tuşla**, video ve webcam pencerelerini **`q`** tuşuyla kapat.
5. Ardışık hücrelerde değişen satırlar `# <-- DEĞİŞTİ` ile işaretlidir; her adımda bir önceki sonuçla farkı gözlemle!

---

## Klasör Yapısı

```text
hss-computer-vision-lab/
├── README.md                                        # Ana eğitim rehberi (bu dosya)
├── requirements.txt                                 # Temel Python bağımlılıkları
├── .gitignore
├── assets/                                          # 9 adet özel eğitim infografiği ve banner
│   ├── lab_banner.jpg                               # 16 derslik ana hero banner
│   ├── banner.jpg                                   # Ders 2 banner
│   ├── bgr_ve_koordinat.jpg                         # Koordinat sistemi & BGR sırası
│   ├── pipeline_akis.jpg                            # Klasik görüntü işleme akışı
│   ├── hsv_ve_maskeleme.jpg                         # HSV renk maskeleme & hedef kilitlenme
│   ├── tracking_kalman_pid.jpg                      # ByteTrack + Kalman + PID kontrol döngüsü
│   ├── mesafe_aruco_homografi.jpg                   # Pinhole mesafe tahmini, Homografi & ArUco
│   ├── stereo_3d_ve_termal.jpg                      # Stereo 3D derinlik & Termal / Gece görüşü
│   └── vlm_sam_ve_edge_ai.jpg                       # ViT/CLIP/SAM & Edge AI (INT8 / ROS 2)
├── Resources/                                       # Tüm derslerin paylaştığı ortak veri seti
│   ├── Photos/                                      # cat.jpg, cats.jpg, group 1.jpg, lady.jpg, park.jpg, ...
│   └── Videos/                                      # dog.mp4, kitten.mp4
├── Ders1/  ... Ders1_NumPy_ve_Goruntu_Temelleri.ipynb
├── Ders2/  ... Ders2_OpenCV_Temeller.ipynb
├── ...
└── Ders16/ ... Ders16_Edge_AI_Quantization_ROS2_MLOps.ipynb
```

---

## Görsel Kavram Haritaları

### 1. Koordinat Sistemi ve BGR Renk Sırası (Ders 1 & 2)
<p align="center">
  <img src="assets/bgr_ve_koordinat.jpg" alt="OpenCV Koordinat Sistemi ve BGR Renk Sırası" width="95%" />
</p>

### 2. Klasik Görüntü İşleme ve Kontur Akışı (Ders 2)
<p align="center">
  <img src="assets/pipeline_akis.jpg" alt="OpenCV Görüntü İşleme Akışı" width="95%" />
</p>

### 3. HSV Renk Maskeleme ve Hedef Kilitlenme (Ders 3 & 4)
<p align="center">
  <img src="assets/hsv_ve_maskeleme.jpg" alt="HSV Renk Maskeleme ve Hedef Takibi" width="95%" />
</p>

### 4. Hedef Takibi, Kalman Filtresi ve PID Kontrol Döngüsü (Ders 6 & 10)
<p align="center">
  <img src="assets/tracking_kalman_pid.jpg" alt="Hedef Takibi, Kalman Filtresi ve PID Kontrol Döngüsü" width="95%" />
</p>

### 5. Pinhole Mesafe Tahmini, Homografi ve ArUco Marker (Ders 7 & 8)
<p align="center">
  <img src="assets/mesafe_aruco_homografi.jpg" alt="Pinhole Mesafe Tahmini, Homografi ve ArUco Marker" width="95%" />
</p>

### 6. Stereo 3D Derinlik Haritası ve Termal / Gece Görüşü (Ders 12 & 15)
<p align="center">
  <img src="assets/stereo_3d_ve_termal.jpg" alt="Stereo 3D Derinlik ve Termal Görüntü İşleme" width="95%" />
</p>

### 7. Modern Yapay Zekâ (ViT / CLIP / SAM) ve Gömülü Edge AI (Ders 14 & 16)
<p align="center">
  <img src="assets/vlm_sam_ve_edge_ai.jpg" alt="Modern Yapay Zekâ ve Gömülü Edge AI" width="95%" />
</p>

---

## OpenCV & CV Mühendisliği Hızlı Başvuru Tablosu

| İşlem | Kod | Ders |
| :--- | :--- | :---: |
| Görüntü oku / kaydet | `img = cv.imread('../Resources/Photos/cat.jpg')` / `cv.imwrite('out.jpg', img)` | 1–2 |
| Güvenli toplama (taşmasız) | `cv.add(img, matris)` / `cv.subtract(img, matris)` | 1 |
| Yeniden boyutlandır / kırp | `cv.resize(img, (w, h), interpolation=cv.INTER_AREA)` / `img[y1:y2, x1:x2]` | 2 |
| Gri ton, Blur & Canny | `cv.cvtColor(img, cv.COLOR_BGR2GRAY)`, `cv.GaussianBlur(g, (7,7), 0)`, `cv.Canny(b, 50, 150)` | 2 |
| Kontur & Kutu | `contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)` → `cv.boundingRect(c)` | 2, 4 |
| HSV maskeleme & Morfoloji | `cv.inRange(hsv, alt, ust)` → `cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)` | 3, 4 |
| Otsu / Adaptif Eşikleme | `cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)` / `cv.adaptiveThreshold(...)` | 3 |
| Haar Cascade & MOG2 | `cv.CascadeClassifier(...)` / `cv.createBackgroundSubtractorMOG2()` | 4 |
| NMS & YOLOv8 | `cv.dnn.NMSBoxes(boxes, scores, 0.5, 0.4)` / `YOLO('yolov8n.pt')(img)` | 5 |
| ByteTrack & Kalman | `model.track(frame, persist=True)` / `cv.KalmanFilter(4, 2)` | 6 |
| Homografi & ArUco | `cv.warpPerspective(img, M, (w, h))` / `cv.aruco.ArucoDetector(dict, params)` | 7 |
| ORB & Optik Akış | `cv.ORB_create()` + `cv.BFMatcher(cv.NORM_HAMMING)` / `cv.calcOpticalFlowFarneback(...)` | 8 |
| GrabCut, Watershed & Seg | `cv.grabCut(...)` / `cv.watershed(img, markers)` / `YOLO('yolov8n-seg.pt')` | 9 |
| Threading & State Machine | `ThreadedVideoStream` + `Enum` (`SEARCHING → TRACKING → LOCKED`) | 10 |
| Belge Tarama & OCR | `cv.approxPolyDP(...)` + `cv.warpPerspective(...)` / `cv.matchTemplate(...)` | 11 |
| Stereo 3D Derinlik | `cv.StereoSGBM_create(...)` → `Z = (f * B) / d` → `cv.COLORMAP_TURBO` | 12 |
| Yüz Embedding & Benzerlik | `vektor / np.linalg.norm(vektor)` → `np.dot(e1, e2)` (Kosinüs Benzerliği) | 13 |
| Zero-Shot & SAM | `YOLOWorld(...)` / `SAM('sam2_b.pt')` / `CLIP` | 14 |
| Gece Görüşü & Termal | `cv.LUT(img, tablo)` / `cv.createCLAHE(...)` / `cv.COLORMAP_INFERNO` | 15 |
| INT8 Quantization & Edge | `scale = max(|W|)/127` → `model.export(format='engine', half=True)` / ROS 2 | 16 |

---

## Sık Yapılan Hatalar ve İpuçları

- **`!_src.empty()` hatası:** `cv.imread()` dosyayı bulamadığında `None` döner. `cd DersX` komutuyla ilgili ders klasörünün içinde olduğundan emin ol (`../Resources/...` göreli yolu oradan çalışır).
- **Kopyalama tuzağı:** `yeni = img` kopya oluşturmaz; orijinali korumak için her zaman `img.copy()` kullan.
- **`uint8` taşması:** `img + 80` 255'i aşınca renkleri bozar; parlaklık artırmak için `cv.add` kullan.
- **Ters koordinat sırası:** NumPy dilimlemede `[y, x]` (`shape` → `(H, W)`), OpenCV fonksiyonlarında `(x, y)` (`resize` → `(W, H)`) kullanılır.
- **Çift sayı çekirdek:** `GaussianBlur` ve `medianBlur` çekirdek boyutu her zaman **tek sayı** (`3, 5, 7...`) olmalıdır.
- **Pencere hemen kapanıyor:** Script sonunda `cv.waitKey(0)` ve `cv.destroyAllWindows()` bulunduğundan emin ol.

---

## Kaynaklar

- [jasmcaus/opencv-course (freeCodeCamp OpenCV Kursu)](https://github.com/jasmcaus/opencv-course)
- [OpenCV Resmi Python Dokümantasyonu](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
- [Ultralytics YOLO & SAM Dokümantasyonu](https://docs.ultralytics.com/)
- [Hugging Face Transformers (CLIP & Depth Anything)](https://huggingface.co/docs/transformers/)

---

<p align="center">
  <em>“İnsan bu dünyaya ilim ve dua vasıtasıyla tekemmül etmek için gelmiştir.”</em><br>
  <sub>— Bediüzzaman Said Nursî</sub>
</p>
