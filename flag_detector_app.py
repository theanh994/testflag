import customtkinter as ctk
import cv2
from ultralytics import YOLO
from PIL import Image
import numpy as np
import os
from customtkinter import CTkImage  # BẮT BUỘC

model = YOLO("best.pt")

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

class SEAFlagApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("NHẬN DIỆN CỜ ĐÔNG NAM Á")
        self.geometry("1100x750")
        self.cap = None
        self.running = False
        self.create_widgets()

    def create_widgets(self):
        ctk.CTkLabel(self, text="NHẬN DIỆN CỜ ĐÔNG NAM Á", font=("Roboto", 28, "bold")).pack(pady=15)
        self.video_frame = ctk.CTkFrame(self, width=840, height=560)
        self.video_frame.pack(pady=10)
        self.video_label = ctk.CTkLabel(self.video_frame, text="Nhấn nút để bắt đầu")
        self.video_label.pack()

        btn_frame = ctk.CTkFrame(self)
        btn_frame.pack(pady=10)
        ctk.CTkButton(btn_frame, text="Chọn Ảnh", command=self.select_photo, width=160, height=45).grid(row=0, column=0, padx=10)
        ctk.CTkButton(btn_frame, text="Chọn Video", command=self.select_video, width=160, height=45).grid(row=0, column=1, padx=10)
        ctk.CTkButton(btn_frame, text="Mở Camera", command=self.start_camera, width=160, height=45).grid(row=0, column=2, padx=10)
        ctk.CTkButton(btn_frame, text="Dừng", command=self.stop_camera, fg_color="red", width=160, height=45).grid(row=0, column=3, padx=10)

    def select_photo(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(filetypes=[("Image", "*.jpg *.png *.jpeg")])
        if path:
            self.process_image(path)

    def select_video(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi")])
        if path:
            self.process_video(path)

    def process_image(self, path):
        img = cv2.imread(path)
        if img is None: return
        img_small = cv2.resize(img, (640, 640))
        results = model(img_small, verbose=False, conf=0.25, imgsz=640)
        result = results[0]
        annotated = result.plot()
        annotated_big = cv2.resize(annotated, (840, 560))
        self.display_image(annotated_big)

    def process_video(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened(): return
        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = int(1000 / fps) if fps > 0 else 30
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame_small = cv2.resize(frame, (640, 640))
            results = model(frame_small, verbose=False, conf=0.25, imgsz=640)
            result = results[0]
            annotated = result.plot()
            annotated_big = cv2.resize(annotated, (840, 560))
            self.display_image(annotated_big)
            if cv2.waitKey(delay) == ord('q'): break
        cap.release()
        self.video_label.configure(text="Video kết thúc")

    def start_camera(self):
        if self.running: return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened(): return
        self.running = True
        self.update_frame()

    def stop_camera(self):
        self.running = False
        if self.cap: self.cap.release()
        self.video_label.configure(image=None, text="Đã dừng")

    def update_frame(self):
        if not self.running: return
        ret, frame = self.cap.read()
        if ret:
            frame_small = cv2.resize(frame, (640, 640))
            results = model(frame_small, verbose=False, conf=0.25, imgsz=640)
            result = results[0]
            annotated = result.plot()
            annotated_big = cv2.resize(annotated, (840, 560))
            self.display_image(annotated_big)
        self.after(10, self.update_frame)

    def display_image(self, cv_img):
        cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(cv_img)
        ctk_image = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(840, 560))
        self.video_label.configure(image=ctk_image, text="")
        self.video_label.image = ctk_image

    def on_closing(self):
        self.stop_camera()
        self.destroy()

app = SEAFlagApp()
app.protocol("WM_DELETE_WINDOW", app.on_closing)
app.mainloop()