import pickle
import numpy as np
import cv2

from model.clustering import SIFTKMeans


class BagOfVisualWords:
    def __init__(self, cluster_model: SIFTKMeans, norm: str = "l2"):
        if cluster_model.model is None:
            raise RuntimeError("Модель кластеризации не обучена")
        if norm not in ("l1", "l2", None):
            raise ValueError("norm должен быть 'l1', 'l2' или None")

        self.cluster_model = cluster_model
        self.n_words = cluster_model.n_clusters
        self.norm = norm
        self._sift = cv2.SIFT_create()

    def _descriptors(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, des = self._sift.detectAndCompute(gray, None)
        return des

    def _histogram(self, des):
        hist = np.zeros(self.n_words, dtype=np.float32)
        if des is not None and len(des) > 0:
            clusters = self.cluster_model.predict(des)
            hist = np.bincount(
                clusters, minlength=self.n_words
            ).astype(np.float32)
        return self._normalize(hist)

    def _normalize(self, hist):
        if self.norm == "l1":
            s = hist.sum()
            return hist / s if s > 0 else hist
        if self.norm == "l2":
            n = np.linalg.norm(hist)
            return hist / n if n > 0 else hist
        return hist

    def encode_image(self, img):
        return self._histogram(self._descriptors(img))

    def encode_from_descriptors(self, des):
        return self._histogram(des)

    def encode_images(self, images):
        return np.vstack([self.encode_image(img) for img in images])

    def encode_from_descriptors_list(self, des_list):
        return np.vstack([self.encode_from_descriptors(d) for d in des_list])


    def save(self, path):
        payload = {
            "kmeans": self.cluster_model.model,
            "n_clusters": self.cluster_model.n_clusters,
            "norm": self.norm,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"BoW-энкодер сохранён: {path}")

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        cm = SIFTKMeans(n_clusters=payload["n_clusters"])
        cm.model = payload["kmeans"]
        return cls(cm, payload["norm"])


class ImageSearchIndex:
    def __init__(self, encoder: BagOfVisualWords):
        self.encoder = encoder
        self.vectors = None  # (N, n_words)
        self.labels = None   # список имён/идентификаторов

    def build(self, images, labels=None):
        self.vectors = self.encoder.encode_images(images)
        if labels is None:
            labels = [f"image_{i}" for i in range(len(images))]
        self.labels = list(labels)
        return self

    def build_from_descriptors(self, des_list, labels=None):
        self.vectors = self.encoder.encode_from_descriptors_list(des_list)
        if labels is None:
            labels = [f"image_{i}" for i in range(len(des_list))]
        self.labels = list(labels)
        return self

    def search_by_vector(self, query, top_k=5):
        if self.vectors is None:
            raise RuntimeError("Индекс не построен")
        v_norms = np.linalg.norm(self.vectors, axis=1) + 1e-12
        q_norm = np.linalg.norm(query) + 1e-12
        sims = (self.vectors @ query) / (v_norms * q_norm)
        order = np.argsort(-sims)[:top_k]
        return [(self.labels[i], float(sims[i])) for i in order]

    def search(self, query_img, top_k=5):
        return self.search_by_vector(
            self.encoder.encode_image(query_img), top_k=top_k
        )

    def save(self, path):
        if self.vectors is None:
            raise RuntimeError("Индекс не построен — нечего сохранять")
        with open(path, "wb") as f:
            pickle.dump({"vectors": self.vectors, "labels": self.labels}, f)
        print(f"Индекс сохранён: {path}")

    @classmethod
    def load(cls, encoder: BagOfVisualWords, path):
        with open(path, "rb") as f:
            payload = pickle.load(f)
        idx = cls(encoder)
        idx.vectors = payload["vectors"]
        idx.labels = payload["labels"]
        return idx



if __name__ == "__main__":
    from images.train_images import TrainImages

    images = TrainImages().get_images()
    cluster_model = SIFTKMeans.load("../model/sift_kmeans_512.pkl")
    bow = BagOfVisualWords(cluster_model, norm="l2")

    vectors = bow.encode_images(images)
    print(f"Матрица векторов: {vectors.shape}, dtype={vectors.dtype}")
    print(f"L2-норма вектора кадра 0: {np.linalg.norm(vectors[0]):.4f}")

    index = ImageSearchIndex(bow).build(images)
    results = index.search(images[0], top_k=5)
    print("Топ-5 похожих на кадр 0:")
    for label, score in results:
        print(f"  {label}: {score:.4f}")