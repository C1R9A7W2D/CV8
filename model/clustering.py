import pickle
import numpy as np
import cv2
from sklearn.cluster import KMeans, MiniBatchKMeans

from images.train_images import TrainImages


class SIFTKMeans:
    def __init__(self, n_clusters=512, use_minibatch=False, random_state=42):
        if not 512 <= n_clusters <= 2048:
            raise ValueError(
                f"n_clusters должно быть в диапазоне 512–2048, получено {n_clusters}"
            )
        self.n_clusters = n_clusters
        self.use_minibatch = use_minibatch
        self.random_state = random_state
        self.model = None

    @staticmethod
    def extract_descriptors(images):
        sift = cv2.SIFT_create()
        parts = []
        for i, img in enumerate(images):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kp, des = sift.detectAndCompute(gray, None)
            if des is not None and len(des) > 0:
                parts.append(des)
                print(f"Кадр {i}: {len(kp)} ключевых точек")
            else:
                print(f"Кадр {i}: ключевых точек нет")
        if not parts:
            raise RuntimeError("Не удалось извлечь ни одного дескриптора")
        return np.vstack(parts).astype(np.float32)


    def _train(self, descriptors):
        if descriptors.shape[0] < self.n_clusters:
            raise RuntimeError(
                f"Дескрипторов ({descriptors.shape[0]}) меньше, чем кластеров "
                f"({self.n_clusters})"
            )
        if self.use_minibatch:
            self.model = MiniBatchKMeans(
                n_clusters=self.n_clusters,
                batch_size=10000,
                n_init=10,
                random_state=self.random_state,
            )
        else:
            self.model = KMeans(
                n_clusters=self.n_clusters,
                n_init=10,
                random_state=self.random_state,
            )
        print(f"Обучение K-Means на {descriptors.shape[0]} дескрипторах "
              f"({self.n_clusters} кластеров)...")
        self.model.fit(descriptors)
        return self

    def fit(self, images):
        return self._train(self.extract_descriptors(images))

    def fit_from_descriptors(self, des_list):
        parts = [d for d in des_list if d is not None and len(d) > 0]
        if not parts:
            raise RuntimeError("Список дескрипторов пуст")
        return self._train(np.vstack(parts).astype(np.float32))


    def predict(self, descriptors):
        if self.model is None:
            raise RuntimeError("Модель не обучена")
        return self.model.predict(descriptors.astype(np.float32))

    def predict_per_image(self, des_list):
        if self.model is None:
            raise RuntimeError("Модель не обучена")
        result = []
        for des in des_list:
            if des is None or len(des) == 0:
                result.append(np.array([], dtype=np.int32))
            else:
                result.append(self.predict(des))
        return result


    def save(self, path):
        if self.model is None:
            raise RuntimeError("Модель не обучена — нечего сохранять")
        payload = {
            "n_clusters": self.n_clusters,
            "use_minibatch": self.use_minibatch,
            "random_state": self.random_state,
            "model": self.model,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Модель сохранена: {path}")

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        obj = cls(
            n_clusters=payload["n_clusters"],
            use_minibatch=payload["use_minibatch"],
            random_state=payload["random_state"],
        )
        obj.model = payload["model"]
        return obj



if __name__ == "__main__":
    images = TrainImages().get_images()
    print(f"Изображений: {len(images)}")

    # 512 кластеров — быстрый базовый вариант; для качества можно 1024–2048
    model = SIFTKMeans(n_clusters=512)
    model.fit(images)
    print(f"Инерция модели: {model.model.inertia_:.2f}")

    model.save("sift_kmeans_512.pkl")

    # Проверка загрузки
    loaded = SIFTKMeans.load("model/sift_kmeans_512.pkl")
    print(f"Загружена модель с {loaded.n_clusters} кластерами")