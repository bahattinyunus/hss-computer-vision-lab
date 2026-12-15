"""
Ders 10 - Büyük Capstone Demo (deneme.py)
-----------------------------------------
HSS Akıllı Hedef Takip Sistemi (Entegre Mimari)

Bu dosya, 10 ders boyunca öğrendiğimiz tüm temel kavramları tek bir temiz,
modüler ve gerçek zamanlı mimaride birleştirir:
1. ThreadedVideoStream : Ayrı thread ile gecikmesiz kare okuma (threading + Lock)
2. MOG2 + Kontur       : Hareket tabanlı hedef tespiti ve gürültü temizleme
3. Durum Makinesi (FSM): SEARCHING -> TRACKING -> LOCKED -> LOST geçişleri
4. HUD & Sapma Vektörü : Ekran merkezi nişangâhı, deadzone, dx/dy, FPS ve gecikme (ms)
5. Telemetri Kaydı     : Her karenin verisini `telemetri.jsonl` dosyasına yazma

Çalıştırma:
    cd Ders10
    python deneme.py

Çıkmak için 'q' veya ESC tuşuna basabilirsin.
"""

import json
import threading
import time
from enum import Enum
from pathlib import Path

import cv2 as cv
import numpy as np


# =============================================================================
# 1. DURUM MAKİNESİ DURUMLARI (Finite State Machine)
# =============================================================================
class HedefDurumu(Enum):
    SEARCHING = "SEARCHING"   # Hedef aranıyor
    TRACKING = "TRACKING"     # Hedef bulundu, takip ediliyor
    LOCKED = "LOCKED"         # Hedef merkez kilitlenme bölgesinde (deadzone) kilitli
    LOST = "LOST"             # Hedef geçici olarak kayboldu (tahmin devrede)


# Her durum için HUD rengi (BGR formatında)
DURUM_RENKLERI = {
    HedefDurumu.SEARCHING: (0, 215, 255),   # Sarı
    HedefDurumu.TRACKING: (255, 180, 0),    # Açık Mavi / Cyan
    HedefDurumu.LOCKED: (0, 255, 0),        # Yeşil
    HedefDurumu.LOST: (0, 0, 255),          # Kırmızı
}


# =============================================================================
# 2. MULTI-THREADED VİDEO OKUYUCU (ThreadedVideoStream)
# =============================================================================
class ThreadedVideoStream:
    """
    Kamera veya video dosyasını ayrı bir arka plan iş parçacığında (thread)
    okur. Böylece ana döngü (tespit + çizim) I/O beklemesi yaşamaz.
    """

    def __init__(self, source, video_pacing=True):
        self.cap = cv.VideoCapture(source)
        if not self.cap.isOpened():
            raise FileNotFoundError(
                f"Video kaynağı açılamadı: {source}\n"
                "Terminalde 'cd Ders10' klasöründe olduğundan emin ol."
            )

        self.video_pacing = video_pacing
        fps = self.cap.get(cv.CAP_PROP_FPS)
        self.frame_delay = (1.0 / fps) if (fps and fps > 0) else (1.0 / 30.0)

        self.lock = threading.Lock()
        self.ret, self.frame = self.cap.read()
        self.stopped = False

        # daemon=True: Ana program kapanınca arka plan thread'i de güvenle sonlanır
        self.thread = threading.Thread(target=self._update, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _update(self):
        while not self.stopped:
            t0 = time.perf_counter()
            ret, frame = self.cap.read()

            with self.lock:
                self.ret = ret
                self.frame = frame

            if not ret:
                self.stopped = True
                break

            # Video dosyası okurken gerçek zamanlı hızı korumak için kısa bekleme
            # (Canlı kamerada video_pacing=False yapılır, bekleme olmaz!)
            if self.video_pacing:
                elapsed = time.perf_counter() - t0
                sleep_time = self.frame_delay - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    def read(self):
        with self.lock:
            if not self.ret or self.frame is None:
                return False, None
            return True, self.frame.copy()

    def stop(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


# =============================================================================
# 3. HSS DURUM MAKİNESİ (HSSStateMachine)
# =============================================================================
class HSSStateMachine:
    """
    Hedef tespit sonuçlarına göre SEARCHING -> TRACKING -> LOCKED -> LOST
    geçişlerini yönetir ve geçici kayıplarda son hızla konum tahmini yapar.
    """

    def __init__(self, deadzone_x=90, deadzone_y=70, lock_threshold=15, max_lost_frames=12):
        self.state = HedefDurumu.SEARCHING
        self.deadzone_x = deadzone_x
        self.deadzone_y = deadzone_y
        self.lock_threshold = lock_threshold
        self.max_lost_frames = max_lost_frames

        self.in_zone_frames = 0   # Hedefin deadzone içinde kaldığı ardışık kare sayısı
        self.lost_frames = 0      # Hedefin kayıp olduğu ardışık kare sayısı
        self.last_center = None   # (cx, cy)
        self.velocity = (0.0, 0.0)

    def update(self, bbox, ekran_cx, ekran_cy):
        """
        bbox: (x, y, w, h) veya hedef bulunamadıysa None
        Döndürür: (state, center, dx, dy)
        """
        if bbox is not None:
            x, y, w, h = bbox
            cx, cy = x + w // 2, y + h // 2

            # Basit hız kestirimi (LOST durumunda tahmin için)
            if self.last_center is not None:
                vx = 0.6 * self.velocity[0] + 0.4 * (cx - self.last_center[0])
                vy = 0.6 * self.velocity[1] + 0.4 * (cy - self.last_center[1])
                self.velocity = (vx, vy)

            self.last_center = (cx, cy)
            self.lost_frames = 0

            dx = cx - ekran_cx
            dy = cy - ekran_cy

            # Deadzone (kilitlenme bölgesi) kontrolü
            in_deadzone = (abs(dx) <= self.deadzone_x) and (abs(dy) <= self.deadzone_y)
            if in_deadzone:
                self.in_zone_frames += 1
                if self.in_zone_frames >= self.lock_threshold:
                    self.state = HedefDurumu.LOCKED
                else:
                    self.state = HedefDurumu.TRACKING
            else:
                self.in_zone_frames = 0
                self.state = HedefDurumu.TRACKING

            return self.state, (cx, cy), dx, dy

        # Hedef bu karede tespit edilemedi
        self.in_zone_frames = 0
        if self.state in (HedefDurumu.TRACKING, HedefDurumu.LOCKED, HedefDurumu.LOST):
            self.lost_frames += 1
            if self.lost_frames <= self.max_lost_frames and self.last_center is not None:
                self.state = HedefDurumu.LOST
                # Son bilinen hızla tahmini konum üret (basit öngörü)
                pred_cx = int(self.last_center[0] + self.velocity[0])
                pred_cy = int(self.last_center[1] + self.velocity[1])
                self.last_center = (pred_cx, pred_cy)
                dx = pred_cx - ekran_cx
                dy = pred_cy - ekran_cy
                return self.state, (pred_cx, pred_cy), dx, dy

        # Çok uzun süre kayıp kaldıysa tekrar arama moduna dön
        self.state = HedefDurumu.SEARCHING
        self.last_center = None
        self.velocity = (0.0, 0.0)
        return self.state, None, 0, 0


# =============================================================================
# 4. HAREKET TABANLI HEDEF TESPİTİ (MOG2 + Kontur)
# =============================================================================
def detect_moving_target(frame, bg_subtractor, kernel, min_area=1800):
    """
    MOG2 arka plan çıkarma + morfolojik temizlik + en büyük kontur seçimi.
    """
    fg_mask = bg_subtractor.apply(frame)

    # Gölgeleri (127 gri tonu) temizle, sadece net hareketi (255) bırak
    _, fg_mask = cv.threshold(fg_mask, 200, 255, cv.THRESH_BINARY)

    # Küçük gürültüleri sil (OPEN) ve hedef içindeki boşlukları doldur (CLOSE)
    fg_mask = cv.morphologyEx(fg_mask, cv.MORPH_OPEN, kernel)
    fg_mask = cv.morphologyEx(fg_mask, cv.MORPH_CLOSE, kernel)

    contours, _ = cv.findContours(fg_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    hedef = max(contours, key=cv.contourArea)
    if cv.contourArea(hedef) < min_area:
        return None

    return cv.boundingRect(hedef)


# =============================================================================
# 5. HUD ÇİZİMİ
# =============================================================================
def draw_hud(frame, state, bbox, center, dx, dy, fsm, fps, latency_ms):
    h_img, w_img = frame.shape[:2]
    ekran_cx, ekran_cy = w_img // 2, h_img // 2
    renk = DURUM_RENKLERI[state]

    # Merkez kilitlenme bölgesi (deadzone) dikdörtgeni
    cv.rectangle(
        frame,
        (ekran_cx - fsm.deadzone_x, ekran_cy - fsm.deadzone_y),
        (ekran_cx + fsm.deadzone_x, ekran_cy + fsm.deadzone_y),
        renk,
        1,
    )

    # Ekran merkezi nişangâhı (+)
    cv.line(frame, (ekran_cx - 18, ekran_cy), (ekran_cx + 18, ekran_cy), (255, 255, 0), 2)
    cv.line(frame, (ekran_cx, ekran_cy - 18), (ekran_cx, ekran_cy + 18), (255, 255, 0), 2)

    # Hedef kutusu, merkezi ve sapma vektörü oku
    if bbox is not None:
        x, y, w, h = bbox
        cv.rectangle(frame, (x, y), (x + w, y + h), renk, 2)

    if center is not None:
        cx, cy = center
        cv.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
        cv.arrowedLine(frame, (ekran_cx, ekran_cy), (cx, cy), (0, 255, 255), 2, tipLength=0.15)
        etiket = f"{state.value}" if state != HedefDurumu.LOST else "LOST (TAHMIN)"
        cv.putText(frame, etiket, (cx + 10, max(25, cy - 10)),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2)

    # Üst bilgi şeridi (yarı saydam arka plan)
    overlay = frame.copy()
    cv.rectangle(overlay, (0, 0), (w_img, 72), (15, 15, 15), -1)
    cv.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv.putText(
        frame,
        f"DURUM: {state.value:<9} | dx={dx:+4d}, dy={dy:+4d}",
        (14, 28),
        cv.FONT_HERSHEY_SIMPLEX,
        0.65,
        renk,
        2,
    )
    cv.putText(
        frame,
        f"FPS: {fps:5.1f} | Gecikme: {latency_ms:4.1f} ms | Kilit: {fsm.in_zone_frames}/{fsm.lock_threshold}",
        (14, 56),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        (230, 230, 230),
        1,
    )


# =============================================================================
# 6. ANA DÖNGÜ (CAPSTONE SİSTEMİ)
# =============================================================================
def main():
    video_path = "../Resources/Videos/dog.mp4"
    log_path = Path("telemetri.jsonl")

    stream = ThreadedVideoStream(video_path, video_pacing=True).start()
    bg_subtractor = cv.createBackgroundSubtractorMOG2(
        history=200, varThreshold=40, detectShadows=True
    )
    kernel = np.ones((7, 7), np.uint8)
    fsm = HSSStateMachine(deadzone_x=110, deadzone_y=85, lock_threshold=15, max_lost_frames=12)

    prev_time = time.perf_counter()
    frame_idx = 0
    durum_sayaci = {durum.value: 0 for durum in HedefDurumu}

    print("[HSS] Sistem başlatıldı. Çıkmak için 'q' veya ESC tuşuna bas...")

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            while True:
                t_start = time.perf_counter()

                ok, frame = stream.read()
                if not ok or frame is None:
                    break

                frame_idx += 1
                h_img, w_img = frame.shape[:2]
                ekran_cx, ekran_cy = w_img // 2, h_img // 2

                # 1. Hedef tespiti
                bbox = detect_moving_target(frame, bg_subtractor, kernel, min_area=1800)

                # 2. Durum makinesini güncelle
                state, center, dx, dy = fsm.update(bbox, ekran_cx, ekran_cy)
                durum_sayaci[state.value] += 1

                # 3. FPS ve işlem gecikmesi ölçümü
                now = time.perf_counter()
                dt = max(now - prev_time, 1e-6)
                fps = 1.0 / dt
                prev_time = now
                latency_ms = (now - t_start) * 1000.0

                # 4. HUD çizimi
                draw_hud(frame, state, bbox, center, dx, dy, fsm, fps, latency_ms)

                # 5. Telemetri kaydı (JSON Lines)
                kayit = {
                    "timestamp": round(time.time(), 3),
                    "frame": frame_idx,
                    "state": state.value,
                    "dx": int(dx),
                    "dy": int(dy),
                    "fps": round(fps, 2),
                    "latency_ms": round(latency_ms, 2),
                }
                log_file.write(json.dumps(kayit) + "\n")

                cv.imshow("Ders 10 Capstone - HSS Akilli Hedef Takip Sistemi", frame)
                key = cv.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
    finally:
        stream.stop()
        cv.destroyAllWindows()

    print(f"[HSS] Tamamlandı! Toplam kare: {frame_idx}")
    print(f"[HSS] Durum dağılımı: {durum_sayaci}")
    print(f"[HSS] Telemetri kaydedildi: {log_path.resolve()}")


if __name__ == "__main__":
    main()
