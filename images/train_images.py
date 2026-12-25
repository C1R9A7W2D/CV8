import kagglehub
import cv2
import numpy as np
from pathlib import Path
from PIL import Image

class TrainImages:
    def __init__(self):
        # Download latest version
        self.path = kagglehub.dataset_download("ultralytics/coco128") + "\\coco128" + "\\images" + "\\train2017"
        print("Path to dataset files:", self.path)


        folder = Path(self.path)
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

        images = []
        for p in folder.glob("*.jpg"):
            img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)  # numpy array, BGR
            if img is not None:  # imread возвращает None при ошибке
                images.append(img)

        print(f"Загружено: {len(images)}")
        self.arr = images

    def get_images(self):
        return self.arr