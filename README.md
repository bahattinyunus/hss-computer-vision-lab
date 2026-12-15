<p align="center">
  <img src="assets/lab_banner.jpg" alt="HSS Computer Vision Lab Banner" width="100%" />
</p>

<h1 align="center">HSS Computer Vision Lab</h1>

<p align="center">
  Sıfırdan gerçek zamanlı hedef takibine ve derin öğrenmeye (YOLO) uzanan, <strong>4 derslik uygulamalı Python & OpenCV</strong> görüntü işleme eğitim deposu.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV 4.x" />
  <img src="https://img.shields.io/badge/NumPy-Matris%20İşlemleri-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/4%20Ders-Başlangıçtan%20İleriye-10B981?style=for-the-badge" alt="4 Ders" />
</p>

---

## İçindekiler

- [Eğitim Müfredatı (4 Ders)](#eğitim-müfredatı-4-ders)
- [Kurulum ve Çalışma Yöntemi](#kurulum-ve-çalışma-yöntemi)
- [Klasör Yapısı](#klasör-yapısı)
- [Görsel Kavram Haritaları](#görsel-kavram-haritaları)
- [OpenCV Hızlı Başvuru Tablosu (Cheat Sheet)](#opencv-hızlı-başvuru-tablosu-cheat-sheet)
- [Sık Yapılan Hatalar ve İpuçları](#sık-yapılan-hatalar-ve-ipuçları)
- [Kaynaklar](#kaynaklar)

---

## Eğitim Müfredatı (4 Ders)

Her ders kendi klasöründe; **açıklamalı Jupyter Notebook ders notu**, hazır çalışan **`deneme.py`** dosyası, sınıf içi **kendin dene (🧪)** alıştırmaları ve **4 uygulamalı ödev (📝)** içerir.

| Ders | Başlık | İçerik & Öne Çıkan Kavramlar | Klasör / Notebook |
| :---: | :--- | :--- | :--- |
| **Ders 1** | **NumPy ve Görüntü Temelleri** | Piksel & matris mantığı, `uint8`, 3 kanallı BGR, dilimleme, `.copy()` tuzağı, `cv.add` overflow farkı, boolean maskeleme | [Ders1/](Ders1/) • [Notebook](Ders1/Ders1_NumPy_ve_Goruntu_Temelleri.ipynb) |
| **Ders 2** | **OpenCV Temelleri** | Görüntü/video/webcam okuma, `resize`, şekil & yazı çizme (HUD), `GaussianBlur`, `Canny`, `dilate/erode`, dönüşümler, konturlar | [Ders2/](Ders2/) • [Notebook](Ders2/Ders2_OpenCV_Temeller.ipynb) |
| **Ders 3** | **İleri OpenCV** | Renk uzayları (`HSV`, `LAB`), kanal ayırma (`split/merge`), `medianBlur` & `bilateralFilter`, bitwise & HSV hedef maskeleme (`inRange`), eşikleme (`Otsu`, `Adaptive`), gradyanlar, histogramlar | [Ders3/](Ders3/) • [Notebook](Ders3/Ders3_Ileri_OpenCV.ipynb) |
| **Ders 4** | **Nesne Tespiti, Takip & YOLO** | Haar Cascade yüz tespiti, canlı FPS ölçümü, HSS hedef kilitlenme HUD & sapma vektörü (`dx, dy`), MOG2 hareket takibi, derin öğrenme (**YOLOv8**) girişi | [Ders4/](Ders4/) • [Notebook](Ders4/Ders4_Nesne_Tespiti_ve_Takip.ipynb) |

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

# Gerekli paketleri kur (opencv-python, numpy, matplotlib)
pip install -r requirements.txt
```

> **Opsiyonel (Ders 4 - YOLO örneği için):** `pip install ultralytics`

### 2. Dersler nasıl işlenir?

> **Önemli:** Notebook dosyaları Jupyter içinde çalıştırılmak için değil, **ders notu ve kod deposu** olarak tasarlanmıştır. `cv.imshow()` pencereleri terminalden çalıştırılan `.py` script'lerinde çok daha kararlı çalışır.

1. Çalışacağın dersin klasörüne gir (örneğin `cd Ders2`).
2. O klasördeki `.ipynb` dosyasını aç, sıradaki kod hücresini kopyalayıp **`deneme.py`** içine yapıştır.
3. Terminalde çalıştır:
   ```bash
   python deneme.py
   ```
4. Fotoğraf pencerelerini **herhangi bir tuşla**, video ve webcam pencerelerini **`q`** tuşuyla kapat.
5. Ardışık hücrelerde yalnızca değişen satırlar `# <-- DEĞİŞTİ` ile işaretlidir; her adımda bir önceki sonuçla farkı gözlemle!

---

## Klasör Yapısı

```text
hss-computer-vision-lab/
├── README.md                                    # Ana eğitim rehberi (bu dosya)
├── requirements.txt                             # Python bağımlılıkları
├── .gitignore
├── assets/                                      # Eğitim görselleri ve infografikler
│   ├── lab_banner.jpg
│   ├── banner.jpg
│   ├── bgr_ve_koordinat.jpg
│   ├── pipeline_akis.jpg
│   └── hsv_ve_maskeleme.jpg
├── Resources/                                   # Tüm derslerin paylaştığı ortak veri seti
│   ├── Photos/                                  # cat.jpg, cats.jpg, group 1.jpg, lady.jpg, park.jpg, ...
│   └── Videos/                                  # dog.mp4, kitten.mp4
├── Ders1/                                       # 1. NumPy ve Görüntü Temelleri
│   ├── README.md
│   ├── Ders1_NumPy_ve_Goruntu_Temelleri.ipynb
│   └── deneme.py
├── Ders2/                                       # 2. OpenCV Temelleri
│   ├── README.md
│   ├── Ders2_OpenCV_Temeller.ipynb
│   └── deneme.py
├── Ders3/                                       # 3. İleri OpenCV
│   ├── README.md
│   ├── Ders3_Ileri_OpenCV.ipynb
│   └── deneme.py
└── Ders4/                                       # 4. Nesne Tespiti, Hedef Takibi & YOLO
    ├── README.md
    ├── Ders4_Nesne_Tespiti_ve_Takip.ipynb
    └── deneme.py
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

---

## OpenCV Hızlı Başvuru Tablosu (Cheat Sheet)

| İşlem | Kod | Ders |
| :--- | :--- | :---: |
| Görüntü oku / kaydet | `img = cv.imread('../Resources/Photos/cat.jpg')` / `cv.imwrite('out.jpg', img)` | 1–2 |
| Güvenli toplama (taşmasız) | `cv.add(img, matris)` / `cv.subtract(img, matris)` | 1 |
| Yeniden boyutlandır / kırp | `cv.resize(img, (w, h), interpolation=cv.INTER_AREA)` / `img[y1:y2, x1:x2]` | 2 |
| Şekil & yazı çiz | `cv.rectangle(...)`, `cv.circle(...)`, `cv.arrowedLine(...)`, `cv.putText(...)` | 2, 4 |
| Gri ton & Blur & Canny | `cv.cvtColor(img, cv.COLOR_BGR2GRAY)`, `cv.GaussianBlur(g, (7,7), 0)`, `cv.Canny(b, 50, 150)` | 2 |
| Kontur & Kutu | `contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)` → `cv.boundingRect(c)` | 2, 4 |
| HSV renk maskeleme | `hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)` → `mask = cv.inRange(hsv, alt, ust)` | 3, 4 |
| Morfolojik temizlik | `cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)` / `cv.MORPH_CLOSE` | 3, 4 |
| Eşikleme (Otsu / Adaptif) | `cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)` / `cv.adaptiveThreshold(...)` | 3 |
| Haar Cascade yüz tespiti | `cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_default.xml')` | 4 |
| Hareket maskesi (MOG2) | `bg = cv.createBackgroundSubtractorMOG2()` → `fg_mask = bg.apply(frame)` | 4 |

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
- [Ultralytics YOLO Dokümantasyonu](https://docs.ultralytics.com/)
