import json
from pathlib import Path

import numpy as np
import pandas as pd

from model.clustering import SIFTKMeans
from search.bow import BagOfVisualWords



def _encode_vector(vec):
    return json.dumps(np.asarray(vec, dtype=np.float32).tolist())


def _decode_vector(s):
    return np.asarray(json.loads(s), dtype=np.float32)



def _safe_get(obj, attrs):
    for attr in attrs:
        if hasattr(obj, attr):
            v = getattr(obj, attr)
            v = v() if callable(v) else v
            if v is not None:
                return v
    return None


class ImageDatabase:
    COLUMNS = ["id", "image_path", "vector"]

    def __init__(self, df=None):
        self.df = df if df is not None else pd.DataFrame(columns=self.COLUMNS)

    # ---------- построение ----------
    def build(self, images, image_paths, encoder: BagOfVisualWords,
              image_ids=None):
        """Векторизовать список изображений и собрать DataFrame."""
        vectors = encoder.encode_images(images)
        return self._assemble(vectors, image_paths, image_ids)

    def build_from_descriptors(self, des_list, image_paths,
                               encoder: BagOfVisualWords, image_ids=None):
        vectors = encoder.encode_from_descriptors_list(des_list)
        return self._assemble(vectors, image_paths, image_ids)

    def build_from_database_images(self, encoder: BagOfVisualWords,
                                   db_images=None,
                                   cache_path="cache/db_descriptors.pkl",
                                   nfeatures=500, n_jobs=None):
        from search.fast_extract import get_or_extract_descriptors

        if db_images is None:
            from images.database_images import DatabaseImages
            db_images = DatabaseImages()

        pairs = db_images.get_images()

        if not pairs:
            raise RuntimeError("DatabaseImages не вернул ни одного изображения")

        filenames, images = [], []
        for i, (name, img) in enumerate(pairs):
            filenames.append(name)
            images.append(img)

        des_list = get_or_extract_descriptors(
            images, cache_path=cache_path,
            nfeatures=nfeatures, n_jobs=n_jobs,
        )
        return self.build_from_descriptors(des_list, filenames, encoder)

    def _assemble(self, vectors, image_paths, image_ids=None):
        n = len(vectors)
        if image_ids is None:
            image_ids = list(range(n))
        if len(image_paths) != n:
            raise ValueError(f"Путей {len(image_paths)}, векторов {n}")
        if len(image_ids) != n:
            raise ValueError(f"ID {len(image_ids)}, векторов {n}")

        rows = [
            {
                "id": iid,
                "image_path": path,
                "vector": _encode_vector(vec),
            }
            for iid, path, vec in zip(image_ids, image_paths, vectors)
        ]
        self.df = pd.DataFrame(rows, columns=self.COLUMNS)
        return self


    def save_csv(self, path):
        self.df.to_csv(path, index=False)
        print(f"База сохранена: {path} ({len(self.df)} записей)")

    @classmethod
    def load_csv(cls, path):
        df = pd.read_csv(path)
        missing = [c for c in cls.COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"В CSV отсутствуют колонки: {missing}")
        return cls(df[cls.COLUMNS].copy())


    def vectors_matrix(self):
        if len(self.df) == 0:
            return np.empty((0, 0), dtype=np.float32)
        return np.vstack([_decode_vector(s) for s in self.df["vector"]])

    def ids(self):
        return self.df["id"].tolist()

    def paths(self):
        return self.df["image_path"].tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        return {
            "id": r["id"],
            "image_path": r["image_path"],
            "vector": _decode_vector(r["vector"]),
        }

    def append(self, images, image_paths, encoder: BagOfVisualWords,
               image_ids=None):
        new_db = ImageDatabase().build(images, image_paths, encoder, image_ids)
        self.df = pd.concat([self.df, new_db.df], ignore_index=True)
        return self

    def summary(self):
        return (f"ImageDatabase: {len(self)} записей, "
                f"колонки={list(self.df.columns)}")


class BoWSearchIndex:
    def __init__(self, database: ImageDatabase, encoder: BagOfVisualWords):
        self.db = database
        self.encoder = encoder
        self._vectors = None
        self._norms = None

    def _ensure(self):
        if self._vectors is None:
            self._vectors = self.db.vectors_matrix()
            self._norms = np.linalg.norm(self._vectors, axis=1) + 1e-12

    def search_by_vector(self, query, top_k=5):
        self._ensure()
        qn = np.linalg.norm(query) + 1e-12
        sims = (self._vectors @ query) / (self._norms * qn)
        order = np.argsort(-sims)[:top_k]
        return [
            {
                "id": self.db.df.iloc[i]["id"],
                "image_path": self.db.df.iloc[i]["image_path"],
                "score": float(sims[i]),
            }
            for i in order
        ]

    def search(self, query_img, top_k=5):
        return self.search_by_vector(
            self.encoder.encode_image(query_img), top_k
        )



if __name__ == "__main__":
    from images.database_images import DatabaseImages

    cluster_model = SIFTKMeans.load("../model/sift_kmeans_512.pkl")
    encoder = BagOfVisualWords(cluster_model, norm="l2")

    db = ImageDatabase().build_from_database_images(encoder)
    db.save_csv("image_database.csv")
    print(db.summary())

    db2 = ImageDatabase.load_csv("image_database.csv")
    V = db2.vectors_matrix()
    print(f"Загружено: {len(db2)} записей, матрица {V.shape}")
    pairs = list(DatabaseImages().get_images())
    if pairs:
        first_name, first_img = pairs[0]
        index = BoWSearchIndex(db2, encoder)
        for r in index.search(first_img, top_k=5):
            print(f"  id={r['id']} score={r['score']:.4f} "
                  f"path={r['image_path']}")