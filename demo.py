import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

# =========================
# 1. CẤU HÌNH
# =========================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "results" / "models"
CLASS_MAPPING_FILE = BASE_DIR / "results" / "reports" / "class_mapping.json"

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
DISPLAY_INTERVAL_MS = 30      # ~33 FPS hiển thị video
DETECT_INTERVAL_SEC = 0.03    # Bám mặt nhanh (~25-30 lần/giây)
INFER_INTERVAL_SEC = 0.15     # AI đoán cảm xúc (~6-7 lần/giây, nhẹ CPU)
DETECT_SCALE = 0.5            # Thu nhỏ 50% khi tìm khuôn mặt để nhanh hơn ~4 lần
BOX_SMOOTH_ALPHA = 0.45       # Làm mượt khung bám mặt (0.3 = rất mượt, 0.7 = bám rất sát)
SMOOTHING_WINDOW = 5

MODEL_FILES = {
    "Custom CNN": "Custom CNN.keras",
    "AlexNet": "AlexNet.keras",
    "VGG16": "VGG16_TL.keras",
    "VGG19": "VGG19_TL.keras",
    "ResNet18": "ResNet18.keras",
    "ResNet34": "ResNet34.keras",
    "ResNet50": "ResNet50_TL.keras",
    "MobileNetV1": "MobileNetV1.keras",
    "MobileNetV2": "MobileNetV2_TL.keras",
    "EfficientNetB0": "EfficientNetB0_TL.keras",
}

DEFAULT_CLASS_NAMES = ["Angry", "Happy", "Neutral", "Surprise"]

# =========================
# 2. ỨNG DỤNG
# =========================

class EmotionWebcamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FER-2013 - Nhận diện biểu cảm khuôn mặt")
        self.root.geometry("1000x680")
        self.root.minsize(850, 560)

        self.class_names = self.load_class_names()

        self.model = None
        self.infer_fn = None
        self.selected_model_name = None

        self.stop_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.face_lock = threading.Lock()
        self.label_lock = threading.Lock()

        self.latest_frame = None
        self.frame_counter = 0

        # Tách riêng vị trí khung mặt và nhãn cảm xúc để khung bám mặt mượt độc lập với AI
        self.latest_faces = []        # [(x1, y1, x2, y2), ...]
        self.smooth_primary_box = None
        self.last_primary_label = ""  # Nhãn của khuôn mặt lớn nhất (từ luồng AI)

        self.camera_thread = None
        self.detect_thread = None
        self.inference_thread = None
        self.camera = None

        self.prob_history = deque(maxlen=SMOOTHING_WINDOW)
        self.is_running = False
        self.is_loading = False

        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(DISPLAY_INTERVAL_MS, self.update_display)

    def load_class_names(self):
        if CLASS_MAPPING_FILE.exists():
            with open(CLASS_MAPPING_FILE, "r", encoding="utf-8") as file:
                mapping = json.load(file)
            names = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
            if [n.lower() for n in names] != [n.lower() for n in DEFAULT_CLASS_NAMES]:
                print(
                    f"[CẢNH BÁO] {CLASS_MAPPING_FILE} đang chứa nhãn {names}, "
                    f"khác với {DEFAULT_CLASS_NAMES}! Kiểm tra lại file cũ."
                )
            print(f"[INFO] Đọc nhãn từ file: {names}")
            return names
        print(f"[INFO] Dùng nhãn mặc định: {DEFAULT_CLASS_NAMES}")
        return list(DEFAULT_CLASS_NAMES)

    def build_ui(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill=tk.BOTH, expand=True)

        title = ttk.Label(main, text="HỆ THỐNG NHẬN DIỆN BIỂU CẢM KHUÔN MẶT", font=("Arial", 17, "bold"))
        title.pack(pady=(0, 12))

        control_frame = ttk.LabelFrame(main, text="Cấu hình mô hình", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(control_frame, text="Chọn mô hình:", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=(0, 8))

        self.model_var = tk.StringVar(value="Custom CNN")
        self.model_combo = ttk.Combobox(
            control_frame,
            textvariable=self.model_var,
            values=list(MODEL_FILES.keys()),
            state="readonly",
            width=22,
        )
        self.model_combo.pack(side=tk.LEFT, padx=5)

        self.start_button = ttk.Button(control_frame, text="Bắt đầu webcam", command=self.start_demo)
        self.start_button.pack(side=tk.LEFT, padx=8)

        self.stop_button = ttk.Button(control_frame, text="Dừng", command=self.stop_demo, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=5)

        self.status_var = tk.StringVar(value="Trạng thái: Chưa khởi động")
        ttk.Label(control_frame, textvariable=self.status_var, foreground="blue").pack(side=tk.RIGHT, padx=8)

        video_frame = ttk.LabelFrame(main, text="Camera", padding=8)
        video_frame.pack(fill=tk.BOTH, expand=True)
        video_frame.pack_propagate(False)

        self.video_label = ttk.Label(
            video_frame,
            text="Nhấn 'Bắt đầu webcam' để khởi động camera",
            anchor=tk.CENTER,
            font=("Arial", 12),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

    def start_demo(self):
        if self.is_running or self.is_loading:
            return

        display_name = self.model_var.get()
        filename = MODEL_FILES[display_name]
        model_path = MODEL_DIR / filename

        if not model_path.exists():
            messagebox.showerror(
                "Không tìm thấy mô hình",
                f"Không tìm thấy file:\n{model_path}\n\nHãy kiểm tra thư mục results/models.",
            )
            return

        self.selected_model_name = display_name
        self.is_loading = True
        self.model_combo.config(state="disabled")
        self.start_button.config(state=tk.DISABLED)
        self.status_var.set(f"Đang tải {display_name}...")

        threading.Thread(target=self.load_model_and_start_camera, args=(model_path,), daemon=True).start()

    def load_model_and_start_camera(self, model_path):
        try:
            loaded_model = tf.keras.models.load_model(model_path, compile=False)

            out_classes = loaded_model.output_shape[-1]
            if out_classes != len(self.class_names):
                raise ValueError(
                    f"Mô hình có {out_classes} lớp đầu ra nhưng danh sách nhãn có {len(self.class_names)} lớp: {self.class_names}"
                )

            height, width, channels = loaded_model.input_shape[1], loaded_model.input_shape[2], loaded_model.input_shape[3]
            spec = tf.TensorSpec(shape=[1, height, width, channels], dtype=tf.float32)

            @tf.function(input_signature=[spec])
            def fast_infer(x):
                return loaded_model(x, training=False)

            # Warmup graph trước khi mở camera
            _ = fast_infer(tf.zeros((1, height, width, channels), dtype=tf.float32)).numpy()

            camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not camera.isOpened():
                camera.release()
                raise RuntimeError("Không mở được webcam.")

            camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self.model = loaded_model
            self.infer_fn = fast_infer
            self.camera = camera
            self.prob_history.clear()
            self.smooth_primary_box = None
            with self.frame_lock:
                self.frame_counter = 0
                self.latest_frame = None
            with self.face_lock:
                self.latest_faces = []
            with self.label_lock:
                self.last_primary_label = ""

            self.stop_event.clear()
            self.is_running = True
            self.is_loading = False

            self.camera_thread = threading.Thread(target=self.camera_loop, daemon=True)
            self.detect_thread = threading.Thread(target=self.detect_loop, daemon=True)
            self.inference_thread = threading.Thread(target=self.inference_loop, daemon=True)

            self.camera_thread.start()
            self.detect_thread.start()
            self.inference_thread.start()

            self.root.after(0, lambda: self.status_var.set(f"Đang chạy: {self.selected_model_name}"))
            self.root.after(0, lambda: self.stop_button.config(state=tk.NORMAL))

        except Exception as error:
            self.root.after(0, lambda msg=str(error): self.show_start_error(msg))

    def show_start_error(self, message):
        self.is_loading = False
        self.is_running = False
        self.model_combo.config(state="readonly")
        self.start_button.config(state=tk.NORMAL)
        self.status_var.set("Trạng thái: Lỗi khởi động")
        messagebox.showerror("Lỗi", message)

    def camera_loop(self):
        while not self.stop_event.is_set():
            cam = self.camera
            if cam is None:
                break
            ok, frame = cam.read()
            if not ok:
                time.sleep(0.01)
                continue
            frame = cv2.flip(frame, 1)
            with self.frame_lock:
                if self.stop_event.is_set():
                    break
                self.latest_frame = frame
                self.frame_counter += 1

    def detect_loop(self):
        """Luồng riêng chỉ để bám khuôn mặt liên tục, không chờ AI."""
        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        last_frame_id = -1

        while not self.stop_event.is_set():
            loop_start = time.time()

            with self.frame_lock:
                if self.latest_frame is None or self.frame_counter == last_frame_id:
                    frame = None
                else:
                    frame = self.latest_frame.copy()
                    last_frame_id = self.frame_counter

            if frame is None:
                time.sleep(0.008)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small_gray = cv2.resize(
                gray, (0, 0), fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA
            )
            min_face = max(25, int(50 * DETECT_SCALE))
            small_faces = face_detector.detectMultiScale(
                small_gray, scaleFactor=1.18, minNeighbors=5, minSize=(min_face, min_face)
            )

            h_frame, w_frame = frame.shape[:2]
            if len(small_faces) == 0:
                self.smooth_primary_box = None
                with self.face_lock:
                    self.latest_faces = []
                with self.label_lock:
                    self.last_primary_label = ""
            else:
                inv_scale = 1.0 / DETECT_SCALE
                boxes = []
                for (x, y, w, h) in small_faces:
                    x1 = max(0, int(x * inv_scale))
                    y1 = max(0, int(y * inv_scale))
                    x2 = min(w_frame, int((x + w) * inv_scale))
                    y2 = min(h_frame, int((y + h) * inv_scale))
                    boxes.append((x1, y1, x2, y2))

                boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

                cur = np.array(boxes[0], dtype=np.float32)
                if self.smooth_primary_box is None:
                    self.smooth_primary_box = cur
                else:
                    if np.linalg.norm(cur[:2] - self.smooth_primary_box[:2]) > 80:
                        self.smooth_primary_box = cur
                    else:
                        self.smooth_primary_box = (
                            BOX_SMOOTH_ALPHA * cur + (1.0 - BOX_SMOOTH_ALPHA) * self.smooth_primary_box
                        )

                boxes[0] = tuple(int(v) for v in self.smooth_primary_box)

                if self.stop_event.is_set():
                    break
                with self.face_lock:
                    self.latest_faces = boxes

            elapsed = time.time() - loop_start
            remain = DETECT_INTERVAL_SEC - elapsed
            if remain > 0:
                time.sleep(remain)

    def preprocess_face(self, face_bgr, width, height, channels):
        if channels == 1:
            face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray_face = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            face = cv2.cvtColor(gray_face, cv2.COLOR_GRAY2RGB)

        src_h, src_w = face.shape[:2]
        interp = cv2.INTER_AREA if (src_w > width or src_h > height) else cv2.INTER_LINEAR
        face = cv2.resize(face, (width, height), interpolation=interp)

        if channels == 1:
            face = np.expand_dims(face, axis=-1)

        return np.expand_dims(face.astype(np.float32), axis=0)

    def inference_loop(self):
        """Luồng riêng chỉ đoán cảm xúc trên vùng mặt mới nhất."""
        while not self.stop_event.is_set():
            model = self.model
            infer_fn = self.infer_fn
            if model is None or infer_fn is None:
                break

            loop_start = time.time()

            with self.frame_lock:
                frame = self.latest_frame.copy() if self.latest_frame is not None else None
            with self.face_lock:
                primary_box = self.latest_faces[0] if self.latest_faces else None

            if frame is None or primary_box is None:
                if primary_box is None:
                    self.prob_history.clear()
                time.sleep(0.02)
                continue

            x1, y1, x2, y2 = primary_box
            face_bgr = frame[y1:y2, x1:x2]
            if face_bgr.size > 0:
                try:
                    height, width, channels = model.input_shape[1], model.input_shape[2], model.input_shape[3]
                    face_tensor = self.preprocess_face(face_bgr, width, height, channels)
                    raw_probs = infer_fn(tf.constant(face_tensor)).numpy()[0]

                    self.prob_history.append(raw_probs)
                    probs = np.mean(self.prob_history, axis=0)

                    class_index = int(np.argmax(probs))
                    confidence = float(probs[class_index])
                    emotion = self.class_names[class_index]
                    text_label = f"{emotion}: {confidence * 100:.1f}%"

                    if self.stop_event.is_set():
                        break
                    with self.label_lock:
                        self.last_primary_label = text_label
                except Exception as error:
                    print("Prediction error:", error)

            elapsed = time.time() - loop_start
            remain = INFER_INTERVAL_SEC - elapsed
            if remain > 0:
                time.sleep(remain)

    def update_display(self):
        if self.is_running:
            with self.frame_lock:
                frame = self.latest_frame.copy() if self.latest_frame is not None else None

            if frame is not None:
                with self.face_lock:
                    faces = list(self.latest_faces)
                with self.label_lock:
                    primary_label = self.last_primary_label

                for idx, (x1, y1, x2, y2) in enumerate(faces):
                    color = (0, 220, 0) if idx == 0 else (200, 180, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    if idx == 0 and primary_label:
                        text_y = max(y1 - 10, 25)
                        cv2.putText(
                            frame, primary_label, (x1, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA
                        )

                label_width = max(self.video_label.winfo_width() - 8, 320)
                label_height = max(self.video_label.winfo_height() - 8, 240)

                h, w = frame.shape[:2]
                scale = min(label_width / w, label_height / h)
                new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_LINEAR)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))

                self.video_label.configure(image=photo, text="")
                self.video_label.image = photo

        self.root.after(DISPLAY_INTERVAL_MS, self.update_display)

    def stop_demo(self):
        if not self.is_running and not self.is_loading:
            return
        self.stop_event.set()
        self.is_running = False
        self.is_loading = False

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        self.model = None
        self.infer_fn = None
        self.prob_history.clear()
        self.smooth_primary_box = None
        with self.frame_lock:
            self.latest_frame = None
        with self.face_lock:
            self.latest_faces = []
        with self.label_lock:
            self.last_primary_label = ""

        self.video_label.configure(image="", text="Webcam đã dừng")
        self.video_label.image = None

        self.model_combo.config(state="readonly")
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.status_var.set("Trạng thái: Đã dừng")

    def on_close(self):
        self.stop_demo()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionWebcamApp(root)
    root.mainloop()