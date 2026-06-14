import time
from collections import deque
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# --- НАСТРОЙКИ ---
INPUT_DIR = Path("input_data")
OUTPUT_DIR = Path("output_data")
WINDOW_MINUTES = 10
WINDOW_SECONDS = WINDOW_MINUTES * 60
FRAME_STEP = 1

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}

model = YOLO("yolov8n.pt")
TRANSPORT_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

# --- ДИАГОНАЛЬНАЯ ЛИНИЯ (задай координаты под своё видео) ---
# Точки заданы как доли от ширины/высоты кадра (0..1), пересчитаются автоматически
LINE_P1_REL = (0.0, 0.8)   # левая точка линии (x_rel, y_rel)
LINE_P2_REL = (1.0, 0.3)   # правая точка линии (x_rel, y_rel)


def side_of_line(px, py, x1, y1, x2, y2):
    """Возвращает знак: на какой стороне линии находится точка (px, py)."""
    return np.sign((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1))


def process_image(file_path):
    results = model.predict(
        source=str(file_path),
        classes=list(TRANSPORT_CLASSES.keys()),
        conf=0.4,
        imgsz=960,
        verbose=False
    )

    frame = results[0].orig_img.copy()
    boxes = results[0].boxes

    if boxes is not None:
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_name = TRANSPORT_CLASSES[cls_id]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{class_name} {conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{file_path.stem}_result{file_path.suffix}"
    cv2.imwrite(str(out_path), frame)
    print(f"[{file_path.name}] сохранено -> {out_path}")


def process_video_live(file_path):
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        print(f"Не удалось открыть видео: {file_path.name}")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)

    ret, first_frame = cap.read()
    if not ret:
        print(f"Видео пустое: {file_path.name}")
        return

    H, W = first_frame.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Пересчёт относительных координат линии в пиксели
    lx1, ly1 = int(LINE_P1_REL[0] * W), int(LINE_P1_REL[1] * H)
    lx2, ly2 = int(LINE_P2_REL[0] * W), int(LINE_P2_REL[1] * H)

    passed_vehicles_history = deque()
    already_counted_ids = set()
    active_tracks = {}
    track_side_prev = {}

    frame_count = 0
    window_name = f"Live - {file_path.name}"
    print(f"[{file_path.name}] Учет по пересечению диагональной линии ({lx1},{ly1}) -> ({lx2},{ly2})")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_count += 1
        current_time = time.time()

        if frame_count % FRAME_STEP == 0:
            results = model.track(frame, classes=list(TRANSPORT_CLASSES.keys()),
                                   persist=True, verbose=False, imgsz=480)

            active_tracks.clear()

            if results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                clss = results[0].boxes.cls.cpu().numpy().astype(int)

                for box, track_id, cls_id in zip(boxes, ids, clss):
                    class_name = TRANSPORT_CLASSES[cls_id]
                    x1, y1, x2, y2 = map(int, box)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                    active_tracks[track_id] = (x1, y1, x2, y2, class_name)

                    current_side = side_of_line(cx, cy, lx1, ly1, lx2, ly2)
                    prev_side = track_side_prev.get(track_id)

                    if (prev_side is not None and track_id not in already_counted_ids
                            and prev_side != 0 and current_side != 0
                            and prev_side != current_side):
                        already_counted_ids.add(track_id)
                        passed_vehicles_history.append((current_time, class_name))

                    track_side_prev[track_id] = current_side

        # --- ОТРИСОВКА ЛИНИИ ---
        cv2.line(frame, (lx1, ly1), (lx2, ly2), (255, 0, 0), 2)

        for track_id, (x1, y1, x2, y2, class_name) in active_tracks.items():
            color = (0, 255, 0) if track_id in already_counted_ids else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID:{track_id} {class_name}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        while passed_vehicles_history and current_time - passed_vehicles_history[0][0] > WINDOW_SECONDS:
            passed_vehicles_history.popleft()

        window_counts = {name: 0 for name in TRANSPORT_CLASSES.values()}
        for _, class_name in passed_vehicles_history:
            window_counts[class_name] += 1

        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (330, 160), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(frame, f"Unique Vehicles (Last {WINDOW_MINUTES} min):", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        y_offset = 65
        for name, count in window_counts.items():
            text = f"- {name}s: {count}"
            cv2.putText(frame, text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            y_offset += 25

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyWindow(window_name)


def main():
    if not INPUT_DIR.exists():
        print(f"Папка {INPUT_DIR} не найдена.")
        return

    files = [f for f in INPUT_DIR.iterdir() if f.is_file()]
    if not files:
        print(f"В папке {INPUT_DIR} нет файлов.")
        return

    for file_path in files:
        ext = file_path.suffix.lower()
        print(f"\n=== {file_path.name} ===")

        if ext in IMAGE_EXT:
            process_image(file_path)
        elif ext in VIDEO_EXT:
            process_video_live(file_path)
        else:
            print(f"Пропущен (неизвестный формат): {file_path.name}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()