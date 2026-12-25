import cv2
import numpy as np
from pathlib import Path
from PIL import Image

class DatabaseImages:
    def __init__(self):
        self._max_images = 2000
        self.path = "D:\\Работа\\Компьютерное зрение\\VOCtrainval_11-May-2012\\VOCdevkit\\VOC2012\\JPEGImages"
        print("Path to dataset files:", self.path)


        folder = Path(self.path)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

        images = []
        for p in folder.glob("*.jpg"):
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)  # numpy array, BGR
            if img is not None:  # imread возвращает None при ошибке
                images.append((p.name, img))

        print(f"Загружено: {len(images)}")
        self.arr = images

    def get_images(self):
        return self.arr