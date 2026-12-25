import pickle
from pathlib import Path

import cv2
import numpy as np
import faiss

from search.indexing import ImageDatabase


class FaissSearchIndex:
    def __init__(self, encoder, base_dir=None):
        self.encoder = encoder
        self.base_dir = Path(base_dir) if base_dir else None
        self.index = None
        self.id_map = None      # позиция в faiss → id из базы
        self.path_map = None    # позиция в faiss → путь из базы
        self._dim = None


    @staticmethod
    def _normalize_rows(mat):
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def build_from_database(self, db: ImageDatabase, nlist=None):
        if len(db) == 0:
            raise RuntimeError("База пуста")

        vectors = db.vectors_matrix().astype(np.float32)
        self._dim = vectors.shape[1]

        vectors = self._normalize_rows(vectors)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)

        if nlist is not None and len(vectors) > 10_000:
            quantizer = faiss.IndexFlatIP(self._dim)
            index = faiss.IndexIVFFlat(
                quantizer, self._dim, nlist, faiss.METRIC_INNER_PRODUCT
            )
            index.train(vectors)
            index.nprobe = 10
            index.add(vectors)
        else:
            index = faiss.IndexFlatIP(self._dim)
            index.add(vectors)

        self.index = index
        self.id_map = db.ids()
        self.path_map = db.paths()
        return self


    def search_by_vector(self, query_vec, top_k=5):
        if self.index is None:
            raise RuntimeError("Индекс не построен")

        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        q = np.ascontiguousarray(q, dtype=np.float32)

        scores, idxs = self.index.search(q, top_k)
        results = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0:  # faiss вернёт -1, если в индексе меньше top_k элементов
                continue
            results.append({
                "id": self.id_map[i],
                "image_path": self.path_map[i],
                "score": float(score),
            })
        return results

    def search(self, query_img, top_k=5, load_images=True):
        qvec = self.encoder.encode_image(query_img)
        results = self.search_by_vector(qvec, top_k)
        if load_images:
            for r in results:
                r["image"] = self._load_image(r["image_path"])
        return results

    def _load_image(self, path):
        p = Path(path)
        if self.base_dir is not None and not p.is_absolute():
            p = self.base_dir / p
        img = cv2.imread(str(p))
        if img is None:
            print(f"WARNING: не удалось загрузить {p}")
        return img


    def save(self, path):
        if self.index is None:
            raise RuntimeError("Индекс не построен")
        faiss.write_index(self.index, f"{path}.faiss")
        with open(f"{path}.meta.pkl", "wb") as f:
            pickle.dump({
                "id_map": self.id_map,
                "path_map": self.path_map,
                "dim": self._dim,
                "base_dir": str(self.base_dir) if self.base_dir else None,
            }, f)
        print(f"Faiss-индекс сохранён: {path}.faiss")

    @classmethod
    def load(cls, encoder, path, base_dir=None):
        idx = faiss.read_index(f"{path}.faiss")
        with open(f"{path}.meta.pkl", "rb") as f:
            meta = pickle.load(f)
        obj = cls(encoder, base_dir=base_dir or meta["base_dir"])
        obj.index = idx
        obj.id_map = meta["id_map"]
        obj.path_map = meta["path_map"]
        obj._dim = meta["dim"]
        return obj



def show_search_results(results, max_cols=5):
    import matplotlib.pyplot as plt

    n = len(results)
    if n == 0:
        print("Ничего не найдено")
        return

    cols = min(n, max_cols)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.atleast_2d(axes)

    for i, r in enumerate(results):
        ax = axes[i // cols, i % cols]
        img = r.get("image")
        if img is not None:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"id={r['id']}\nscore={r['score']:.3f}")
        ax.axis("off")

    for i in range(n, rows * cols):
        axes[i // cols, i % cols].axis("off")

    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    from clustering import SIFTKMeans
    from bow import BagOfVisualWords
    from images.database_images import DatabaseImages

    cluster_model = SIFTKMeans.load("sift_kmeans_512.pkl")
    encoder = BagOfVisualWords(cluster_model, norm="l2")

    db = ImageDatabase.load_csv("image_database.csv")
    print(f"База: {len(db)} записей")

    index = FaissSearchIndex(encoder, base_dir=None)
    index.build_from_database(db)
    index.save("image_search_index")

    pairs = list(DatabaseImages().get_images())
    if pairs:
        query_name, query_img = pairs[0]
        results = index.search(query_img, top_k=5)
        print(f"Запрос: {query_name}")
        for r in results:
            print(f"  id={r['id']} score={r['score']:.4f} path={r['image_path']}")
        show_search_results(results)