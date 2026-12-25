from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pickle


def _sift_one_image(img, nfeatures):
    cv2.setNumThreads(1)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    _, des = sift.detectAndCompute(gray, None)
    return des


def _sift_one_path(args):
    path, nfeatures = args
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return _sift_one_image(img, nfeatures)


def extract_descriptors_parallel_memory(images, n_jobs=None, nfeatures=500):
    import os
    n_jobs = n_jobs or os.cpu_count()
    print(f"Потоков: {n_jobs}")

    cv2.setNumThreads(1)
    tasks = [(img, nfeatures) for img in images]

    with ThreadPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(lambda t: _sift_one_image(*t), tasks))


def extract_descriptors_parallel_paths(paths, n_jobs=None, nfeatures=500):
    import os
    n_jobs = n_jobs or os.cpu_count()
    tasks = [(p, nfeatures) for p in paths]

    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(_sift_one_path, tasks))


def get_or_extract_descriptors(images, cache_path,
                                n_jobs=None, nfeatures=500):
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"Загрузка кэша дескрипторов: {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    print(f"Извлечение SIFT для {len(images)} изображений "
          f"(nfeatures={nfeatures})...")
    des_list = extract_descriptors_parallel_memory(
        images, n_jobs=n_jobs, nfeatures=nfeatures
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(des_list, f)
    print(f"Кэш сохранён: {cache_path}")
    return des_list