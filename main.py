import cv2
import matplotlib.pyplot as plt

from images.train_images import TrainImages
from model.clustering import SIFTKMeans
from search.bow import *
from search.fast_extract import get_or_extract_descriptors
from search.indexing import *
from search.search import *

MAX_DISPLAY_W = 1400

def show_image(img, title='', max_w=MAX_DISPLAY_W):
    """Показать изображение, уменьшив для отображения."""
    h, w = img.shape[:2]
    s = min(1.0, max_w / w)
    disp = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    plt.figure(figsize=(14, 14 * disp.shape[0] / disp.shape[1] + 0.5))
    plt.imshow(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
    plt.title(title); plt.axis('off'); plt.tight_layout(); plt.show()

if __name__ == '__main__':
    sift = cv2.SIFT_create()
    kp_list, des_list = [], []
    images = TrainImages().get_images()

    des_list = get_or_extract_descriptors(
        images, cache_path='cache/train_descriptors.pkl',
        nfeatures=500, n_jobs=8,
    )


    n_clusters = 2048
    # cluster_model = SIFTKMeans(n_clusters=n_clusters)
    # cluster_model.fit_from_descriptors(des_list)
    # cluster_model.save(f'model/sift_kmeans_{n_clusters}.pkl')

    cluster_model = SIFTKMeans.load(f'model/sift_kmeans_{n_clusters}.pkl')

    assignments = cluster_model.predict_per_image(des_list)
    print(f'Кадр 0: {len(assignments[0])} дескрипторов распределены по кластерам')



    encoder = BagOfVisualWords(cluster_model, norm='l2')
    vectors = encoder.encode_from_descriptors_list(des_list)
    print(f'BoW-векторы: {vectors.shape}')

    index = ImageSearchIndex(encoder).build_from_descriptors(des_list)
    for label, score in index.search(images[0], top_k=5):
        print(f'{label}: {score:.4f}')



    # db = ImageDatabase().build_from_database_images(encoder)
    # db.save_csv('image_database.csv')
    db = ImageDatabase().load_csv('image_database.csv')

    # index = BoWSearchIndex(db, encoder)
    # query = ...  # BGR-картинка
    # for hit in index.search(query, top_k=5):
    #     print(hit['id'], hit['image_path'], hit['score'])



    index = FaissSearchIndex(encoder, base_dir='data/database')
    index.build_from_database(db, nlist=100)
    index.save('image_search_index')

    # Поиск по запросу
    query = ...  # BGR-картинка
    results = index.search(query, top_k=5)
    for r in results:
        print(r['id'], r['image_path'], f"{r['score']:.4f}")
    show_search_results(results)