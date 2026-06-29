import cv2
import mediapipe as mp
import math
import time

def calculate_distance(p1, p2):
    """Menghitung jarak Euclidean antara dua titik landmark."""
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

def is_hand_clenched(hand_landmarks):
    """
    Mendeteksi apakah tangan sedang mengepal (menggenggam).
    Menggunakan perbandingan jarak dari ujung jari ke pergelangan tangan (wrist)
    dibandingkan dengan jarak sendi PIP (jari tengah luar) ke pergelangan tangan.
    Metode ini tahan terhadap rotasi tangan (tidak bergantung pada sumbu Y saja).
    """
    wrist = hand_landmarks.landmark[0]
    
    # Landmark indeks untuk ujung jari (tip) dan sendi jari (pip)
    # 8: Telunjuk tip, 6: Telunjuk pip
    # 12: Tengah tip, 10: Tengah pip
    # 16: Manis tip, 14: Manis pip
    # 20: Kelingking tip, 18: Kelingking pip
    finger_pairs = [
        (8, 6),   # Telunjuk
        (12, 10), # Tengah
        (16, 14), # Manis
        (20, 18)  # Kelingking
    ]
    
    folded_fingers = 0
    for tip_idx, pip_idx in finger_pairs:
        tip = hand_landmarks.landmark[tip_idx]
        pip = hand_landmarks.landmark[pip_idx]
        
        d_tip_wrist = calculate_distance(tip, wrist)
        d_pip_wrist = calculate_distance(pip, wrist)
        
        # Jika ujung jari lebih dekat ke pergelangan tangan dibanding sendinya,
        # berarti jari tersebut ditekuk (folded).
        if d_tip_wrist < d_pip_wrist:
            folded_fingers += 1
            
    # Ibu jari (Thumb) - dideteksi secara horizontal terhadap pangkal jari telunjuk
    thumb_tip = hand_landmarks.landmark[4]
    index_mcp = hand_landmarks.landmark[5]
    thumb_ip = hand_landmarks.landmark[3]
    
    d_thumb_wrist = calculate_distance(thumb_tip, wrist)
    d_thumb_ip_wrist = calculate_distance(thumb_ip, wrist)
    
    # Jika ibu jari ditekuk ke dalam
    if d_thumb_wrist < d_thumb_ip_wrist:
        folded_fingers += 1

    # Jika minimal 4 jari terlipat, dianggap mengepal/menggenggam
    return folded_fingers >= 4

def draw_hud(frame, status_text, blur_strength, fps):
    """Menggambar HUD (Heads-Up Display) dengan gaya futuristik dan premium."""
    h, w, _ = frame.shape
    
    # 1. Overlay semi-transparan di bagian atas
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 20), -1)
    
    # 2. Gambar frame border neon jika blur aktif
    if blur_strength > 0.05:
        # Warna border: Cyan/Neon Red berdasarkan kekuatan blur
        border_color = (
            int(50 + 205 * blur_strength),  # R
            int(255 - 155 * blur_strength), # G
            int(255 - 205 * blur_strength)  # B
        )
        thickness = int(2 + 8 * blur_strength)
        cv2.rectangle(frame, (0, 0), (w, h), border_color, thickness)
        
    # Gabungkan overlay dengan transparansi 60%
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # 3. Gambar Status Text
    # Warna status berubah dinamis
    if status_text == "MENGGENGGAM (BLUR ACTIVE)":
        status_color = (50, 50, 255) # Merah neon (BGR)
    else:
        status_color = (255, 255, 50) # Cyan (BGR)
        
    cv2.putText(frame, "STATUS: ", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, status_text, (130, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
    
    # 4. Gambar Progress Bar Blur Strength
    bar_width = 150
    bar_height = 15
    bar_x = w - bar_width - 150
    bar_y = 30
    
    # Background bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (80, 80, 80), -1)
    # Active bar
    active_width = int(bar_width * blur_strength)
    if active_width > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + active_width, bar_y + bar_height), status_color, -1)
    
    cv2.putText(frame, f"BLUR: {int(blur_strength*100)}%", (bar_x - 100, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # 5. Gambar FPS
    cv2.putText(frame, f"FPS: {fps}", (w - 80, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 1)
    
    # 6. Petunjuk di bagian bawah layar
    cv2.rectangle(frame, (0, h - 35), (w, h), (10, 10, 10), -1)
    instruction = "Kepalkan tangan untuk mem-blur layar | Tekan 'ESC' atau 'Q' untuk keluar"
    text_size = cv2.getTextSize(instruction, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    cv2.putText(frame, instruction, ((w - text_size[0]) // 2, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

def main():
    # Inisialisasi Kamera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Tidak dapat mengakses kamera.")
        return

    # Inisialisasi MediaPipe Hands
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    # Variabel untuk animasi blur yang halus
    current_blur_strength = 0.0
    max_blur_ksize = 55 # Semakin besar, semakin blur
    transition_speed = 0.15 # Kecepatan transisi blur (0.0 - 1.0)
    
    # Mengukur FPS
    prev_time = time.time()
    
    print("Memulai Hand Tracking Project...")
    print("Fokus pada jendela OpenCV yang muncul.")
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Gagal mengambil gambar dari kamera.")
            break
            
        # Balik frame secara horizontal agar terasa seperti cermin
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Konversi warna ke RGB karena MediaPipe membutuhkan format RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Deteksi tangan
        results = hands.process(rgb_frame)
        
        # Tentukan apakah ada tangan yang mengepal
        any_fist_detected = False
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Periksa apakah tangan mengepal
                if is_hand_clenched(hand_landmarks):
                    any_fist_detected = True
                
                # Gambar landmark tangan dengan warna kustom (Neon Cyan & Biru)
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=2, circle_radius=3), # Titik
                    mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2) # Garis penghubung
                )
        
        # Animasi Transisi Blur
        target_strength = 1.0 if any_fist_detected else 0.0
        # Lerp (Linear Interpolation) untuk transisi yang mulus
        current_blur_strength += (target_strength - current_blur_strength) * transition_speed
        
        # Terapkan blur jika kekuatan blur di atas threshold minimal
        if current_blur_strength > 0.01:
            # Hitung kernel size (harus bilangan ganjil)
            ksize = int(current_blur_strength * max_blur_ksize)
            if ksize % 2 == 0:
                ksize += 1
            if ksize > 1:
                frame = cv2.GaussianBlur(frame, (ksize, ksize), 0)
                
        # Hitung FPS
        curr_time = time.time()
        fps = int(1 / (curr_time - prev_time))
        prev_time = curr_time
        
        # Gambar UI HUD di atas frame
        status_text = "MENGGENGGAM (BLUR ACTIVE)" if any_fist_detected else "TANGAN TERBUKA"
        draw_hud(frame, status_text, current_blur_strength, fps)
        
        # Tampilkan frame
        cv2.imshow("Hand Tracking - Clench Blur Effect", frame)
        
        # Handler keluar program (ESC atau 'q')
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q') or key == ord('Q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    print("Program selesai.")

if __name__ == "__main__":
    main()
