"""
Ders 16 - Çalışma Dosyası (deneme.py)
-------------------------------------
`Ders16_Edge_AI_Quantization_ROS2_MLOps.ipynb` içindeki hücreleri buraya
yapıştırıp `cd Ders16` -> `python deneme.py` ile çalıştırabilirsin.

Mevcut örnek:
  1) FP32 -> INT8 ve INT4 Simetrik Quantization bellek/hata ölçümü + görsel karşılaştırma
  2) Mock ROS 2 / MAVLink hedef sapma (dx, dy -> yaw/pitch) komut yayını
"""

import json
import time
import cv2 as cv
import numpy as np

# 1. FP32 -> INT8 / INT4 Quantization Analizi
rng = np.random.default_rng(7)
weights_fp32 = rng.normal(0.0, 0.5, size=(1000, 1000)).astype(np.float32)

scale8 = np.max(np.abs(weights_fp32)) / 127.0
w_int8 = np.clip(np.round(weights_fp32 / scale8), -127, 127).astype(np.int8)
mae8 = float(np.mean(np.abs(weights_fp32 - w_int8.astype(np.float32) * scale8)))

print(f'[Quantization] FP32: {weights_fp32.nbytes / 1e6:.2f} MB -> INT8: {w_int8.nbytes / 1e6:.2f} MB (4.0x) | MAE: {mae8:.6f}')

# 2. Mock ROS 2 / MAVLink Komut Yayını
print('\n[ROS 2 / MAVLink Mock Publisher] /hss/target_offset yayını:')
for dx, dy in [(110, -45), (50, -20), (10, -3), (2, 1)]:
    msg = {
        'topic': '/hss/target_offset',
        'ts': round(time.time(), 3),
        'dx': dx,
        'dy': dy,
        'yaw_rate': round(dx * 0.08, 2),
        'pitch_rate': round(-dy * 0.08, 2),
        'locked': abs(dx) < 15 and abs(dy) < 15,
    }
    print(' ', json.dumps(msg, ensure_ascii=False))

# 3. Gerçek Görüntü Üzerinde 8-bit vs 4-bit vs 2-bit Quantization Görselleştirmesi
img = cv.imread('../Resources/Photos/park.jpg')
if img is None:
    raise FileNotFoundError("Görüntü bulunamadı! Terminalde 'cd Ders16' klasöründe olduğundan emin ol.")

q4 = (img // 16) * 16   # 4-bit (16 seviye)
q2 = (img // 64) * 64   # 2-bit (4 seviye)

for frame, label in [(img, '8-bit (Orijinal)'), (q4, '4-bit (16 ton)'), (q2, '2-bit (4 ton)')]:
    cv.putText(frame, label, (15, 35), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)

cv.imshow('Quantization Gorsel Etkisi (8-bit | 4-bit | 2-bit)', np.hstack([img, q4, q2]))
cv.waitKey(0)
cv.destroyAllWindows()
