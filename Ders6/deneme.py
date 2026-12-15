"""
Ders 6 - Çalışma Dosyası (deneme.py)
------------------------------------
`Ders6_Tracking_Kalman_ve_PID.ipynb` içindeki hücreleri buraya yapıştırıp
`cd Ders6` ardından `python deneme.py` komutuyla çalıştırabilirsin.

Mevcut örnek (Canlı Simülasyon):
Kalman Filtresi + PID Kontrolör ile Sanal Taret (Gimbal) Hedef Kilitlenme Sistemi
  - [SPACE] : Ölçümü gizle / göster (Kör nokta / Occlusion testi -> Kalman tek başına tahmin eder!)
  - [1/2/3] : PID profilleri (1: Dengeli, 2: Aşırı Kp / Salınım, 3: Yavaş / Yumuşak)
  - [M]     : Otomatik hedef <-> Fare ile manuel hedef kontrolü
  - [Q]     : Çıkış
"""

from collections import deque
import math
import cv2 as cv
import numpy as np


class PIDController:
    """Piksel hatasını (dx veya dy) yumuşak motor/gimbal komutuna çeviren PID kontrolör."""

    def __init__(self, kp=0.18, ki=0.01, kd=0.06, max_integral=200.0, max_output=35.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_integral = max_integral
        self.max_output = max_output
        self.integral = 0.0
        self.prev_error = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, error, dt):
        dt = max(dt, 1e-4)

        # P (Oransal): Anlık hataya doğrudan tepki
        p_term = self.kp * error

        # I (İntegral): Kalıcı küçük hataları sıfırla (anti-windup sınırlandırmalı)
        self.integral += error * dt
        self.integral = float(np.clip(self.integral, -self.max_integral, self.max_integral))
        i_term = self.ki * self.integral

        # D (Türev): Hızlı yaklaşmada frenleme yaparak aşımı (overshoot) azalt
        derivative = (error - self.prev_error) / dt
        d_term = self.kd * derivative
        self.prev_error = error

        output = p_term + i_term + d_term
        return float(np.clip(output, -self.max_output, self.max_output))


def create_kalman_filter(dt=1.0):
    """Durum: [x, y, vx, vy] | Ölçüm: [x, y] için 2B sabit hızlı Kalman Filtresi."""
    kf = cv.KalmanFilter(4, 2)

    # Durum geçiş matrisi (F): yeni_konum = eski_konum + hız * dt
    kf.transitionMatrix = np.array([
        [1, 0, dt, 0],
        [0, 1, 0, dt],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)

    # Ölçüm matrisi (H): sensör sadece (x, y) konumunu ölçebilir
    kf.measurementMatrix = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ], dtype=np.float32)

    # Süreç gürültüsü (Q) ve Ölçüm gürültüsü (R)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 25.0
    kf.errorCovPost = np.eye(4, dtype=np.float32)
    return kf


def main():
    W, H = 900, 600
    dt = 1.0 / 30.0
    rng = np.random.default_rng(42)

    # Kalman filtresi ve başlangıç durumu
    kf = create_kalman_filter(dt=1.0)
    kf.statePost = np.array([[W / 2], [H / 2], [0], [0]], dtype=np.float32)

    # PID profilleri: (Ad, Kp, Ki, Kd)
    profiles = {
        '1': ('Dengeli (Kritik Sonumlu)', 0.16, 0.02, 0.045),
        '2': ('Asiri Kp (Salinim / Overshoot)', 1.35, 0.0, 0.0),
        '3': ('Yavas (Asiri Sonumlu)', 0.04, 0.005, 0.02),
    }
    active_key = '1'
    profile_name, kp, ki, kd = profiles[active_key]

    pid_x = PIDController(kp=kp, ki=ki, kd=kd)
    pid_y = PIDController(kp=kp, ki=ki, kd=kd)

    # Sanal taret (gimbal) nişangâh başlangıç konumu
    turret_x, turret_y = float(W // 2), float(H // 2)

    # Hedef izi (son 40 nokta)
    kalman_trail = deque(maxlen=40)
    turret_trail = deque(maxlen=40)

    # Etkileşim durumları
    occlusion = False
    manual_mouse = False
    mouse_pos = [W // 2, H // 2]

    def on_mouse(event, x, y, flags, param):
        if event == cv.EVENT_MOUSEMOVE:
            mouse_pos[0], mouse_pos[1] = x, y

    win_name = 'Ders 6: Kalman + PID Sanal Taret Simulasyonu'
    cv.namedWindow(win_name)
    cv.setMouseCallback(win_name, on_mouse)

    t = 0.0
    while True:
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        canvas[:] = (20, 22, 26)

        # 1. Gerçek hedef konumu (Lissajous yörüngesi veya fare)
        if manual_mouse:
            true_x, true_y = float(mouse_pos[0]), float(mouse_pos[1])
        else:
            true_x = W / 2 + 270 * math.sin(t * 1.1)
            true_y = H / 2 + 170 * math.sin(t * 2.2)

        # 2. Kalman Tahmin (Predict) adımı
        pred = kf.predict()
        est_x, est_y = float(pred[0, 0]), float(pred[1, 0])

        # 3. Gürültülü sensör ölçümü ve Kalman Güncelleme (Correct) adımı
        meas_x = true_x + float(rng.normal(0, 12.0))
        meas_y = true_y + float(rng.normal(0, 12.0))

        if not occlusion:
            measurement = np.array([[np.float32(meas_x)], [np.float32(meas_y)]])
            corrected = kf.correct(measurement)
            est_x, est_y = float(corrected[0, 0]), float(corrected[1, 0])

        # Ekran sınırlarında tut
        est_x = float(np.clip(est_x, 0, W - 1))
        est_y = float(np.clip(est_y, 0, H - 1))
        kalman_trail.append((int(est_x), int(est_y)))

        # 4. PID Kontrolör: Taret nişangâhından Kalman hedefine piksel hatası
        dx = est_x - turret_x
        dy = est_y - turret_y

        pan_cmd = pid_x.update(dx, dt)
        tilt_cmd = pid_y.update(dy, dt)

        # Sanal taret motorunu güncelle
        turret_x = float(np.clip(turret_x + pan_cmd, 0, W - 1))
        turret_y = float(np.clip(turret_y + tilt_cmd, 0, H - 1))
        turret_trail.append((int(turret_x), int(turret_y)))

        # --- ÇİZİMLER ---
        # Arka plan ızgarası
        for gx in range(0, W, 60):
            cv.line(canvas, (gx, 0), (gx, H), (34, 38, 44), 1)
        for gy in range(0, H, 60):
            cv.line(canvas, (0, gy), (W, gy), (34, 38, 44), 1)

        # Solan Kalman hedef izi (camgöbeği / cyan)
        for i in range(1, len(kalman_trail)):
            oran = i / len(kalman_trail)
            renk = (int(255 * oran), int(220 * oran), int(30 * oran))
            kalinlik = max(1, int(4 * oran))
            cv.line(canvas, kalman_trail[i - 1], kalman_trail[i], renk, kalinlik)

        # Taret izi (sarı)
        for i in range(1, len(turret_trail)):
            oran = i / len(turret_trail)
            renk = (0, int(190 * oran), int(220 * oran))
            cv.line(canvas, turret_trail[i - 1], turret_trail[i], renk, 1)

        # Gerçek hedef (yeşil)
        cv.circle(canvas, (int(true_x), int(true_y)), 10, (60, 220, 90), 2)

        # Gürültülü sensör ölçümü (kırmızı) - kör nokta yoksa göster
        if not occlusion:
            cv.circle(canvas, (int(meas_x), int(meas_y)), 5, (50, 60, 240), -1)

        # Kalman tahmini (camgöbeği / cyan)
        cv.circle(canvas, (int(est_x), int(est_y)), 12, (255, 220, 0), 2)

        # Taret nişangâhı (kilitlenme bölgesindeyse yeşil, değilse sarı)
        locked = abs(dx) < 20 and abs(dy) < 20
        cross_color = (0, 255, 100) if locked else (0, 220, 255)
        tx, ty = int(turret_x), int(turret_y)
        cv.rectangle(canvas, (tx - 22, ty - 22), (tx + 22, ty + 22), cross_color, 2)
        cv.line(canvas, (tx - 32, ty), (tx + 32, ty), cross_color, 1)
        cv.line(canvas, (tx, ty - 32), (tx, ty + 32), cross_color, 1)
        cv.arrowedLine(canvas, (tx, ty), (int(est_x), int(est_y)), (255, 180, 0), 2)

        # HUD Bilgileri
        status_text = 'LOCKED' if locked else 'TRACKING'
        sensor_text = 'KOR NOKTA (KALMAN TAHMINI)' if occlusion else 'SENSOR AKTIF'
        mode_text = 'FARE' if manual_mouse else 'OTOMATIK'

        cv.putText(canvas, f'DURUM: {status_text} | SENSOR: {sensor_text}', (15, 30),
                   cv.FONT_HERSHEY_SIMPLEX, 0.65, cross_color, 2)
        cv.putText(canvas, f'PID [{active_key}]: {profile_name} (Kp={kp}, Ki={ki}, Kd={kd})', (15, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1)
        cv.putText(canvas, f'Hata: dx={dx:+6.1f}, dy={dy:+6.1f} | Komut: pan={pan_cmd:+5.1f}, tilt={tilt_cmd:+5.1f}',
                   (15, 88), cv.FONT_HERSHEY_SIMPLEX, 0.58, (180, 230, 255), 1)
        cv.putText(canvas, f'Yesil: Gercek | Kirmizi: Gurultulu Olcum | Cyan: Kalman | Kare: PID Taret ({mode_text})',
                   (15, H - 38), cv.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1)
        cv.putText(canvas, '[SPACE] Kor Nokta  [1/2/3] PID Profili  [M] Fare/Oto  [Q] Cikis',
                   (15, H - 14), cv.FONT_HERSHEY_SIMPLEX, 0.5, (140, 200, 255), 1)

        cv.imshow(win_name, canvas)
        key = cv.waitKey(30) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key == ord(' '):
            occlusion = not occlusion
        elif key in (ord('m'), ord('M')):
            manual_mouse = not manual_mouse
        elif chr(key) in profiles:
            active_key = chr(key)
            profile_name, kp, ki, kd = profiles[active_key]
            pid_x = PIDController(kp=kp, ki=ki, kd=kd)
            pid_y = PIDController(kp=kp, ki=ki, kd=kd)

        t += dt

    cv.destroyAllWindows()


if __name__ == '__main__':
    main()
