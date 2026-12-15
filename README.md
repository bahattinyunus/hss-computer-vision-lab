<p align="center">
  <img src="assets/banner.jpg" alt="Ders 2: OpenCV Temelleri Banner" width="100%" />
</p>

<h1 align="center">Ders 2: OpenCV Temelleri</h1>

<p align="center">
  Python ve OpenCV ile görüntü işleme, video okuma, şekil çizme, geometrik dönüşümler ve kontur tabanlı nesne tespitine uygulamalı başlangıç rehberi.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV 4.x" />
  <img src="https://img.shields.io/badge/NumPy-Matris%20İşlemleri-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Seviye-Başlangıç-10B981?style=for-the-badge" alt="Seviye: Başlangıç" />
</p>

---

## İçindekiler

- [Bu Derste Neler Öğreneceksin?](#bu-derste-neler-öğreneceksin)
- [Kurulum ve Çalışma Yöntemi](#kurulum-ve-çalışma-yöntemi)
- [Klasör Yapısı](#klasör-yapısı)
- [Temel Kavramlar: Koordinat Sistemi ve BGR](#temel-kavramlar-koordinat-sistemi-ve-bgr)
- [Ders Müfredatı](#ders-müfredatı)
- [Görüntü İşleme Akışı (Pipeline)](#görüntü-işleme-akışı-pipeline)
- [OpenCV Hızlı Başvuru Tablosu (Cheat Sheet)](#opencv-hızlı-başvuru-tablosu-cheat-sheet)
- [Sık Yapılan Hatalar ve İpuçları](#sık-yapılan-hatalar-ve-ipuçları)
- [Ödevler](#ödevler)
- [Kaynaklar](#kaynaklar)

---

## Bu Derste Neler Öğreneceksin?

- Görüntüleri, video dosyalarını ve canlı webcam akışını okumayı ve yönetmeyi
- Görüntüleri yeniden boyutlandırmayı (rescale) ve interpolasyon farklarını görmeyi
- Boş tuval veya gerçek görüntü üzerine şekil (dikdörtgen, çember, çizgi) ve yazı çizmeyi
- Temel görüntü işleme fonksiyonlarını: **gri tonlama**, **bulanıklaştırma (Gaussian Blur)**, **kenar bulma (Canny)**, **genişletme (dilate)** ve **aşındırma (erode)**
- Geometrik dönüşümleri: **öteleme (translation)**, **döndürme (rotation)** ve **ayna çevirme (flip)**
- Konturları bularak ilkel bir **nesne tespiti (bounding box)** hattı kurmayı

---

## Kurulum ve Çalışma Yöntemi

### 1. Gerekli kütüphaneleri kur

Tercihen bir sanal ortam (`venv`) oluşturup bağımlılıkları kurabilirsin:

```bash
# (Opsiyonel) Sanal ortam oluştur ve etkinleştir
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Kütüphaneleri kur
pip install -r requirements.txt
```

### 2. Ders nasıl işlenir?

> **Önemli:** `Ders2_OpenCV_Temeller.ipynb` dosyası Jupyter içinde çalıştırılmak için değil, **ders notu ve kod deposu** olarak hazırlanmıştır. OpenCV'nin `cv.imshow()` pencereleri terminalden çalıştırılan `.py` script'lerinde çok daha sorunsuz çalışır.

1. `Ders2_OpenCV_Temeller.ipynb` dosyasını VS Code veya tarayıcıda aç.
2. Sıradaki kod hücresini kopyala ve **`deneme.py`** dosyasının içine yapıştır.
3. Terminalde çalıştır:
   ```bash
   python deneme.py
   ```
4. Açılan pencereleri incele:
   - Fotoğraf pencerelerini kapatmak için **herhangi bir tuşa** bas.
   - Video veya webcam pencerelerini kapatmak için **`q`** tuşuna bas.
5. Ardışık hücrelerde yalnızca değişen satırlar `# <-- DEĞİŞTİ` etiketiyle işaretlenmiştir. Her adımda bir önceki sonuçla farkı gözlemle!

---

## Klasör Yapısı

```text
Ders2/
├── Ders2_OpenCV_Temeller.ipynb   # Tüm ders notları, açıklamalı kod hücreleri ve ödevler
├── deneme.py                     # Kod hücrelerini yapıştırıp çalıştıracağın çalışma dosyası
├── requirements.txt              # Gerekli Python paketleri (opencv-python, numpy)
├── README.md                     # Bu rehber
├── assets/                       # README eğitim görselleri
│   ├── banner.jpg
│   ├── bgr_ve_koordinat.jpg
│   └── pipeline_akis.jpg
└── Resources/                    # Ders boyunca kullanılan örnek veri seti
    ├── Photos/                   # cat.jpg, cats.jpg, cat_large.jpg, lady.jpg, park.jpg, ...
    └── Videos/                   # dog.mp4, kitten.mp4
```

---

## Temel Kavramlar: Koordinat Sistemi ve BGR

OpenCV'ye başlarken en çok kafa karıştıran iki temel kural vardır: **koordinat sırası** ve **renk kanalı sırası**.

<p align="center">
  <img src="assets/bgr_ve_koordinat.jpg" alt="OpenCV Koordinat Sistemi ve BGR Renk Sırası" width="95%" />
</p>

- **Orijin `(0, 0)` sol üst köşededir.** `x` sağa doğru, `y` aşağı doğru artar.
- **NumPy ile erişim `[y, x]`**, **OpenCV fonksiyonlarına parametre verme `(x, y)`** sırasındadır:
  - `img.shape` → `(yükseklik, genişlik, kanal)`
  - `img[y1:y2, x1:x2]` → Kırpma / boyama
  - `cv.resize(img, (genişlik, yükseklik))` → Boyutlandırma
  - `cv.rectangle(img, (x1, y1), (x2, y2), renk, kalınlık)` → Çizim
- **Renk sırası RGB değil BGR'dir:** Mavi `(255, 0, 0)`, Yeşil `(0, 255, 0)`, Kırmızı `(0, 0, 255)`.

---

## Ders Müfredatı

| Bölüm | Konu | Öne Çıkan Fonksiyonlar | Kazanım |
| :---: | :--- | :--- | :--- |
| **1** | **Görüntü ve Video Okuma** | `imread`, `imshow`, `waitKey`, `VideoCapture` | Görüntü matrisini, `None` hatasını, FPS ve webcam akışını kavrama |
| **2** | **Yeniden Boyutlandırma (Rescale)** | `resize`, `INTER_AREA`, `capture.set` | Büyük görsel ve videoları ekrana sığdırma, kamera çözünürlüğü isteme |
| **3** | **Şekil ve Yazı Çizme** | `np.zeros`, `rectangle`, `circle`, `line`, `putText` | Tespit kutuları, nişangâh (HUD) ve ekrana bilgi yazdırma |
| **4** | **Temel Fonksiyonlar** | `cvtColor`, `GaussianBlur`, `Canny`, `dilate`, `erode` | Gri tonlama, gürültü azaltma, kenar bulma, morfolojik işlemler ve kırpma |
| **5** | **Dönüşümler (Transformations)** | `warpAffine`, `getRotationMatrix2D`, `flip` | Öteleme, döndürme, veri kaybı ve ayna çevirme |
| **6** | **Kontur Bulma (Contours)** | `findContours`, `drawContours`, `contourArea`, `boundingRect` | Kenarlardan nesne sınırları çıkarma ve kutu çizme |

---

## Görüntü İşleme Akışı (Pipeline)

Bölüm 4 ve 6'da öğrendiğimiz işlemler tek başlarına değil, bir **işlem hattı (pipeline)** halinde art arda uygulanır. Aşağıdaki akış, `deneme.py` dosyasındaki son örneğin birebir özetidir:

<p align="center">
  <img src="assets/pipeline_akis.jpg" alt="OpenCV Görüntü İşleme Akışı (Pipeline)" width="95%" />
</p>

1. **Orijinal (`cv.imread`)**: Görüntü 3 kanallı BGR matrisi olarak belleğe alınır.
2. **Gri Ton (`cv.cvtColor`)**: Renk bilgisi kaldırılır, işlem yükü 3 kat azalır.
3. **Bulanıklaştırma (`cv.GaussianBlur`)**: İnce doku ve gürültüler yumuşatılır, böylece gereksiz sahte kenarlar elenir.
4. **Kenar & Genişletme (`cv.Canny` + `cv.dilate`)**: Parlaklığın ani değiştiği sınırlar çıkarılır ve kopuk kenar çizgileri birleştirilir.
5. **Kontur & Kutu (`cv.findContours` + `cv.boundingRect`)**: Kapalı sınırlar bulunur, küçük gürültüler alan filtresiyle elenir ve nesnelerin etrafına kutu çizilir.

---

## OpenCV Hızlı Başvuru Tablosu (Cheat Sheet)

| İşlem | Kod | Açıklama |
| :--- | :--- | :--- |
| Görüntü oku | `img = cv.imread('yol.jpg')` | Dosyayı BGR matrisi olarak yükler (yoksa `None` döner) |
| Görüntü göster | `cv.imshow('Başlık', img)` | Görüntüyü yeni pencerede açar |
| Tuş bekle | `cv.waitKey(0)` | `0`: sınırsız bekle; `20`: 20 ms bekle |
| Kaydet | `cv.imwrite('cikti.jpg', img)` | Matrisi diske görüntü olarak yazar |
| Gri tonlama | `cv.cvtColor(img, cv.COLOR_BGR2GRAY)` | 3 kanallı BGR'yi 1 kanallı griye çevirir |
| Bulanıklaştırma | `cv.GaussianBlur(img, (7, 7), 0)` | Çekirdek boyutu her zaman **tek sayı** olmalı |
| Kenar bulma | `cv.Canny(blur, 50, 150)` | Alt ve üst eşik değerleriyle kenar çıkarır |
| Genişletme / Aşındırma | `cv.dilate(img, kernel, iterations=1)` / `cv.erode(...)` | Beyaz bölgeleri büyütür veya küçültür |
| Yeniden boyutlandır | `cv.resize(img, (w, h), interpolation=...)` | Küçültmede `INTER_AREA`, büyütmede `INTER_CUBIC` |
| Kırpma | `img[y1:y2, x1:x2]` | Ayrı fonksiyon yok, NumPy dilimleme yeterli |
| Kutu çiz | `cv.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)` | `thickness=-1` içi dolu çizer |
| Yazı yaz | `cv.putText(img, 'Metin', (x, y), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)` | `(x, y)` yazının sol alt köşesidir |
| Kontur bul | `contours, _ = cv.findContours(canny, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)` | İkili (siyah-beyaz) görüntüde dış sınırları bulur |

---

## Sık Yapılan Hatalar ve İpuçları

- **`error: (-215:Assertion failed) !_src.empty()` hatası:**
  `cv.imread()` verdiğin dosya yolunu bulamadığında hata fırlatmaz, `None` döndürür; hata `cv.imshow()` satırında patlar. Çözüm: Terminalinin `Ders2` klasöründe olduğundan ve dosya yolunun doğru yazıldığından emin ol.
- **Pencere açılıp saliseler içinde kapanıyor:**
  Kodun sonuna `cv.waitKey(0)` eklemeyi unutmuşsundur.
- **`GaussianBlur` hata veriyor:**
  Çekirdek boyutu `(4, 4)` gibi çift sayı olamaz; merkez pikseli olması için `(3, 3)`, `(5, 5)`, `(7, 7)` gibi **tek sayılar** kullan.
- **Kutu / çizim orijinal görüntüyü bozdu:**
  `cv.rectangle`, `cv.circle`, `cv.line` ve `cv.putText` fonksiyonları görüntüyü **yerinde (in-place)** değiştirir. Orijinali korumak istersen `kopya = img.copy()` kullan.
- **Kırmızı yerine mavi çıktı:**
  OpenCV'de renkler `(R, G, B)` değil **`(B, G, R)`** sırasındadır. Kırmızı için `(0, 0, 255)` yaz.

---

## Ödevler

Notebook'un en altında pratiğini pekiştirecek **4 uygulamalı ödev** yer alır:

1. **Video üzerine çizim (HUD):** `dog.mp4` karesinin ortasına nişangâh (`+`) ve sol üstüne frame numarası ekleyip `cikti.mp4` olarak kaydet.
2. **Puzzle:** Bir resmi döngü kullanmadan sadece NumPy dilimleme ile 4 eşit parçaya bölüp çapraz yer değiştir ve kaydet.
3. **Rastgele dönüşüm (Data Augmentation):** Görüntüye rastgele öteleme ve döndürme uygulayıp 5 farklı varyasyon üret.
4. **Hareket bulma:** `dog.mp4`'ten 1 saniye arayla iki kare alıp `cv.absdiff` + `cv.threshold` + morfoloji + kontur ile hareket eden bölgeyi kutu içine al.

---

## Kaynaklar

- [jasmcaus/opencv-course (freeCodeCamp OpenCV Kursu)](https://github.com/jasmcaus/opencv-course) — Ders 2 kodlarının dayandığı temel eğitim serisi
- [OpenCV Resmi Python Dokümantasyonu](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
