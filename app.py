import warnings
warnings.filterwarnings('ignore')
import sys
import cv2
import numpy as np
from pathlib import Path
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from ultralytics import YOLO
import torch
import glob

class LungDetectionSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model_path = self.find_model()
        print(f"模型: {self.model_path}")
        self.model = None
        self.current_image = None
        self.original_image = None
        self.setup_ui()
        self.load_model()

    def find_model(self):
        base = Path(__file__).resolve().parent
        patterns = [
            base / "lung20251210" / "lung" / "final_model" / "*" / "weights" / "best.pt",
            base / "best.pt",
            base / "yolov8n.pt",
        ]
        for p in patterns:
            if "*" in str(p):
                m = glob.glob(str(p))
                if m: return m[0]
            elif p.exists():
                return str(p)
        return str(base / "yolov8n.pt")

    def setup_ui(self):
        self.setWindowTitle("肺部CT检测系统")
        self.setGeometry(100, 50, 1400, 800)
        self.setStyleSheet("QMainWindow{background:#f0f2f5;}")

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        self.img_label = QLabel("拖放CT图像到此处")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(850, 550)
        self.img_label.setStyleSheet("border:2px dashed #4a90e2;border-radius:10px;background:white;font-size:16px;")
        self.img_label.setAcceptDrops(True)
        left_layout.addWidget(self.img_label)
        layout.addWidget(left, 2)

        right = QWidget()
        right_layout = QVBoxLayout(right)

        self.status = QLabel("等待加载模型...")
        self.status.setStyleSheet("padding:10px;background:#e3f2fd;border-radius:8px;")
        right_layout.addWidget(self.status)

        btn1 = QPushButton("选择图像")
        btn1.setStyleSheet("padding:12px;background:#4a90e2;color:white;border-radius:8px;")
        btn1.clicked.connect(self.open_image)
        right_layout.addWidget(btn1)

        self.btn2 = QPushButton("开始检测")
        self.btn2.setStyleSheet("padding:12px;background:#2ecc71;color:white;border-radius:8px;")
        self.btn2.clicked.connect(self.detect)
        self.btn2.setEnabled(False)
        right_layout.addWidget(self.btn2)

        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("置信度:"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(10, 90)
        self.slider.setValue(25)
        self.slider.valueChanged.connect(lambda v: self.conf_label.setText(f"{v/100:.2f}"))
        conf_layout.addWidget(self.slider)
        self.conf_label = QLabel("0.25")
        self.conf_label.setStyleSheet("background:#ff6b6b;color:white;padding:4px 12px;border-radius:4px;")
        conf_layout.addWidget(self.conf_label)
        right_layout.addLayout(conf_layout)

        self.result = QTextEdit()
        self.result.setReadOnly(True)
        self.result.setMaximumHeight(200)
        right_layout.addWidget(self.result)

        btn3 = QPushButton("清除")
        btn3.setStyleSheet("padding:10px;background:#e74c3c;color:white;border-radius:8px;")
        btn3.clicked.connect(self.clear)
        right_layout.addWidget(btn3)

        layout.addWidget(right, 1)
        self.statusBar().showMessage("就绪")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.accept()

    def dropEvent(self, e):
        path = e.mimeData().urls()[0].toLocalFile()
        if Path(path).suffix.lower() in [".png",".jpg",".jpeg",".bmp"]:
            self.load_image(path)

    def load_model(self):
        try:
            self.model = YOLO(self.model_path)
            self.status.setText("模型加载成功")
        except Exception as e:
            self.status.setText(f"加载失败: {e}")

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图像", "", "图像 (*.png *.jpg *.bmp)")
        if path: self.load_image(path)

    def load_image(self, path):
        self.original_image = cv2.imread(path)
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            self.show_image(self.current_image)
            self.btn2.setEnabled(True)
            self.result.clear()
            self.statusBar().showMessage(f"已加载: {Path(path).name}")

    def show_image(self, img):
        h, w = img.shape[:2]
        scale = min(830/w, 530/h)
        resized = cv2.resize(img, (int(w*scale), int(h*scale)))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        h, w, c = rgb.shape
        qimg = QImage(rgb.data, w, h, c*w, QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg))

    def detect(self):
        if self.current_image is None: return
        self.btn2.setEnabled(False)
        conf = self.slider.value() / 100.0
        with torch.no_grad():
            results = self.model(self.current_image, conf=conf, iou=0.45, verbose=False)
        self.process(results)
        self.btn2.setEnabled(True)

    def process(self, results):
        if results and len(results) > 0 and hasattr(results[0], "boxes") and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            diseases = {"nodule":"肺结节", "cancer":"肺癌", "adenocarcinoma":"肺腺癌"}
            found = []
            img = self.original_image.copy()
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1,y1,x2,y2 = map(int, box.xyxy[0].cpu().numpy())
                name = self.model.names[cls_id] if hasattr(self.model, "names") else f"cls_{cls_id}"
                cn = diseases.get(name.lower(), name)
                found.append(cn)
                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(img, f"{cn} {conf:.2f}", (x1,y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            self.current_image = img
            self.show_image(img)
            self.result.setHtml(f"<h3>检测结果</h3><p>发现: {', '.join(set(found))} ({len(boxes)}个)</p>")
            self.statusBar().showMessage(f"检测到 {len(boxes)} 个目标")
        else:
            self.result.setHtml("<h3>检测结果</h3><p>未检测到异常</p>")

    def clear(self):
        if self.original_image is not None:
            self.current_image = self.original_image.copy()
            self.show_image(self.current_image)
        self.result.clear()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.current_image is not None:
            self.show_image(self.current_image)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = LungDetectionSystem()
    win.show()
    sys.exit(app.exec_())
