"""
Ders 14 - Vision Transformer (ViT) Patch & Self-Attention Görselleştirici (deneme.py)
-------------------------------------------------------------------------------------
Bu script, herhangi bir derin öğrenme kütüphanesi gerektirmeden (%100 saf OpenCV + NumPy)
bir Vision Transformer (ViT) modelinin görüntüyü nasıl işlediğini görselleştirir:

1. Görüntüyü N x N boyutunda karelere (Patch / Yama) böler (16x16, 32x32, 64x64).
2. Her yamayı tek boyutlu bir özellik vektörüne (Token) düzleştirir.
3. Seçilen Sorgu Yaması (Query Token) ile sahnedeki TÜM diğer yamalar arasındaki
   Kosinüs Benzerliğini (Self-Attention skorlarını) hesaplar.
4. Softmax ile normalize edilen dikkat haritasını ısı haritası (colormap) olarak
   orijinal görüntünün üzerine bindirir.

Kontroller:
    Sol Tık : Yeni Sorgu Yaması (Query Token) seç
    1       : Patch boyutu 16x16 (yüksek çözünürlük, yüksek N^2 maliyet)
    2       : Patch boyutu 32x32 (dengeli - varsayılan)
    3       : Patch boyutu 64x64 (kaba çözünürlük, çok düşük maliyet)
    q / ESC : Çıkış

Çalıştırma:
    cd Ders14
    python deneme.py
"""

import time
import cv2 as cv
import numpy as np


# =============================================================================
# 1. AYARLAR VE SABİTLER
# =============================================================================
IMAGE_PATH = "../Resources/Photos/cats.jpg"
TARGET_W, TARGET_H = 512, 384  # 16, 32 ve 64'e tam bölünebilen boyut
TEMPERATURE = 0.08             # Softmax sıcaklığı (düşük = daha keskin odak)


# =============================================================================
# 2. SAF NUMPY İLE ViT PATCH DİLİMLEME VE SELF-ATTENTION HESABI
# =============================================================================
def extract_patches(image_bgr, patch_size):
    """
    (H, W, 3) boyutundaki görüntüyü (grid_h, grid_w, patch_size, patch_size, 3)
    biçiminde yamalara böler ve (N, D) boyutunda token matrisine düzleştirir.
    """
    h, w, c = image_bgr.shape
    grid_h = h // patch_size
    grid_w = w // patch_size

    # Görüntüyü ızgara x yama şeklinde yeniden şekillendir (kopyasız dilimleme)
    patches = image_bgr.reshape(grid_h, patch_size, grid_w, patch_size, c)
    patches = patches.transpose(0, 2, 1, 3, 4)  # (grid_h, grid_w, P, P, 3)

    # Her yamayı 1B token vektörüne düzleştir: (N, P*P*3)
    num_tokens = grid_h * grid_w
    tokens = patches.reshape(num_tokens, -1).astype(np.float32) / 255.0
    return tokens, grid_h, grid_w


def compute_patch_attention(tokens, query_idx, temperature=TEMPERATURE):
    """
    Seçilen query_idx token'ı ile tüm token'lar arasındaki kosinüs benzerliğini
    ve sıcaklık ölçekli (temperature-scaled) softmax dikkat ağırlıklarını hesaplar.
    """
    # Her token vektörünü birim uzunluğa (L2 norm = 1) getir
    norms = np.linalg.norm(tokens, axis=1, keepdims=True) + 1e-8
    norm_tokens = tokens / norms

    # Kosinüs benzerliği: Q · K^T  (Query tek vektör, K tüm token'lar)
    query_vec = norm_tokens[query_idx]
    cos_sim = norm_tokens @ query_vec  # (N,)

    # Sayısal kararlılık için max değerini çıkararak Softmax uygula
    scaled = (cos_sim - np.max(cos_sim)) / temperature
    exp_scores = np.exp(scaled)
    attn_weights = exp_scores / np.sum(exp_scores)

    return cos_sim, attn_weights


def build_visualization(image_bgr, patch_size, query_idx):
    """
    Sol panelde ViT Patch Izgarası + Token Numaraları,
    Sağ panelde ise Self-Attention Isı Haritası bindirmesini oluşturur.
    """
    t0 = time.perf_counter()
    tokens, grid_h, grid_w = extract_patches(image_bgr, patch_size)
    num_tokens = grid_h * grid_w
    query_idx = int(np.clip(query_idx, 0, num_tokens - 1))

    cos_sim, attn_weights = compute_patch_attention(tokens, query_idx)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # --- SOL PANEL: Patch Izgarası ve Token Numaraları ---
    left_panel = image_bgr.copy()
    q_row, q_col = divmod(query_idx, grid_w)

    for r in range(grid_h):
        for c in range(grid_w):
            x1, y1 = c * patch_size, r * patch_size
            x2, y2 = x1 + patch_size, y1 + patch_size
            token_id = r * grid_w + c

            # İnce ızgara çizgisi
            cv.rectangle(left_panel, (x1, y1), (x2, y2), (180, 180, 180), 1)

            # 32x32 ve 64x64 patch'lerde token numarasını okunaklı yaz
            if patch_size >= 32:
                font_scale = 0.32 if patch_size == 32 else 0.45
                cv.putText(
                    left_panel,
                    str(token_id),
                    (x1 + 3, y1 + 13),
                    cv.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (0, 0, 0),
                    2,
                    cv.LINE_AA,
                )
                cv.putText(
                    left_panel,
                    str(token_id),
                    (x1 + 3, y1 + 13),
                    cv.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv.LINE_AA,
                )

    # Seçili Query Patch'i parlak yeşil kutu ile vurgula
    qx1, qy1 = q_col * patch_size, q_row * patch_size
    qx2, qy2 = qx1 + patch_size, qy1 + patch_size
    cv.rectangle(left_panel, (qx1, qy1), (qx2, qy2), (0, 255, 0), 3)

    # --- SAĞ PANEL: Self-Attention Isı Haritası Bindirmesi ---
    # Görselleştirme için kosinüs benzerliğini [0, 255] aralığına normalize et
    # (Softmax dağılımı çok keskin olabildiği için ham benzerlik + softmax karışımı net görünür)
    attn_2d = attn_weights.reshape(grid_h, grid_w)
    attn_norm = (attn_2d - attn_2d.min()) / (attn_2d.max() - attn_2d.min() + 1e-8)

    # 2B dikkat haritasını görüntü boyutuna büyüt (yumuşak geçiş için INTER_CUBIC)
    attn_resized = cv.resize(
        (attn_norm * 255).astype(np.uint8),
        (image_bgr.shape[1], image_bgr.shape[0]),
        interpolation=cv.INTER_CUBIC,
    )
    heatmap_bgr = cv.applyColorMap(attn_resized, cv.COLORMAP_INFERNO)

    # Orijinal görüntü ile ısı haritasını yarı saydam karıştır
    right_panel = cv.addWeighted(image_bgr, 0.45, heatmap_bgr, 0.55, 0)
    cv.rectangle(right_panel, (qx1, qy1), (qx2, qy2), (0, 255, 0), 2)

    # İki paneli yan yana birleştir + üstte bilgi şeridi (HUD) ekle
    combined = np.hstack([left_panel, right_panel])
    hud_h = 64
    canvas = np.zeros((combined.shape[0] + hud_h, combined.shape[1], 3), dtype=np.uint8)
    canvas[:hud_h, :] = (25, 28, 34)
    canvas[hud_h:, :] = combined

    info_line1 = (
        f"ViT Patch: {patch_size}x{patch_size} | Izgara: {grid_w}x{grid_h} | "
        f"Token (N): {num_tokens} | Attention Matrisi (N^2): {num_tokens * num_tokens:,} | "
        f"Sure: {elapsed_ms:.2f} ms"
    )
    info_line2 = (
        f"Secili Query Token: #{query_idx} (Satir {q_row}, Sutun {q_col})  |  "
        "Kontroller: [Sol Tik] Patch Sec  [1] 16x16  [2] 32x32  [3] 64x64  [q] Cikis"
    )

    cv.putText(canvas, info_line1, (14, 24), cv.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1, cv.LINE_AA)
    cv.putText(canvas, info_line2, (14, 49), cv.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv.LINE_AA)

    return canvas, cos_sim, attn_weights, grid_w, hud_h


# =============================================================================
# 3. ANA PROGRAM (ETKİLEŞİMLİ PENCERE)
# =============================================================================
def main():
    img = cv.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(
            f"Görüntü bulunamadı: {IMAGE_PATH}\n"
            "Terminalde 'cd Ders14' klasöründe olduğundan emin ol."
        )

    img = cv.resize(img, (TARGET_W, TARGET_H))

    # Başlangıç durumu: 32x32 patch, görüntünün ortasına yakın bir token
    state = {
        "patch_size": 32,
        "query_idx": (TARGET_H // 32 // 2) * (TARGET_W // 32) + (TARGET_W // 32 // 2),
        "hud_h": 64,
        "dirty": True,
    }

    win_name = "Ders 14 - ViT Patch & Self-Attention Isı Haritasi (Saf NumPy + OpenCV)"
    cv.namedWindow(win_name, cv.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param):
        if event == cv.EVENT_LBUTTONDOWN and y >= state["hud_h"]:
            # Sol veya sağ panelde tıklanan koordinatı görüntü koordinatına eşle
            local_x = x % TARGET_W
            local_y = y - state["hud_h"]
            p = state["patch_size"]
            grid_w = TARGET_W // p
            col = min(local_x // p, grid_w - 1)
            row = min(local_y // p, (TARGET_H // p) - 1)
            state["query_idx"] = row * grid_w + col
            state["dirty"] = True

    cv.setMouseCallback(win_name, on_mouse)

    print("=" * 72)
    print("Ders 14 - Vision Transformer (ViT) Patch & Self-Attention Demosu")
    print("Herhangi bir yamaya (patch) sol tıkla veya 1 / 2 / 3 tuşlarıyla boyutu değiştir.")
    print("=" * 72)

    while True:
        if state["dirty"]:
            canvas, cos_sim, attn_w, grid_w, hud_h = build_visualization(
                img, state["patch_size"], state["query_idx"]
            )
            state["hud_h"] = hud_h
            state["dirty"] = False

            # En yüksek benzerliğe sahip ilk 5 token'ı terminale yazdır
            top5 = np.argsort(cos_sim)[::-1][:5]
            top5_str = ", ".join([f"#{i} ({cos_sim[i]:.2f})" for i in top5])
            print(
                f"[Patch {state['patch_size']}x{state['patch_size']}] "
                f"Query #{state['query_idx']} -> En benzer 5 token: {top5_str}"
            )
            cv.imshow(win_name, canvas)

        key = cv.waitKey(30) & 0xFF
        if key in (ord("q"), 27):  # 'q' veya ESC
            break
        elif key == ord("1"):
            state["patch_size"] = 16
            state["query_idx"] = (TARGET_H // 16 // 2) * (TARGET_W // 16) + (TARGET_W // 16 // 2)
            state["dirty"] = True
        elif key == ord("2"):
            state["patch_size"] = 32
            state["query_idx"] = (TARGET_H // 32 // 2) * (TARGET_W // 32) + (TARGET_W // 32 // 2)
            state["dirty"] = True
        elif key == ord("3"):
            state["patch_size"] = 64
            state["query_idx"] = (TARGET_H // 64 // 2) * (TARGET_W // 64) + (TARGET_W // 64 // 2)
            state["dirty"] = True

    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
