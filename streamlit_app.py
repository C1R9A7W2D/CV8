"""
Запуск:
    streamlit run streamlit_app.py
"""

from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from model.clustering import SIFTKMeans
from search.bow import BagOfVisualWords
from search.search import FaissSearchIndex

MODEL_PATH = "model/"
DEFAULT_CLUSTER_MODEL = "sift_kmeans_2048.pkl"
DEFAULT_INDEX_PATH = "image_search_index"


@st.cache_resource
def load_pipeline(cluster_model_path: str, index_path: str):
    cluster_model = SIFTKMeans.load(cluster_model_path)
    encoder = BagOfVisualWords(cluster_model, norm="l2")
    index = FaissSearchIndex.load(encoder, index_path, base_dir="../VOCtrainval_11-May-2012/VOCdevkit/VOC2012/JPEGImages")
    return encoder, index


def decode_uploaded(uploaded_file) -> np.ndarray:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_results_grid(results, n_cols: int = 4, show_meta: bool = True):
    cols = st.columns(n_cols)
    for i, r in enumerate(results):
        with cols[i % n_cols]:
            img = r.get("image")
            if img is not None:
                st.image(bgr_to_rgb(img), use_container_width=True)
            else:
                st.warning("⚠️ файл не найден")
            st.markdown(f"**{r['score'] * 100:.1f}%** сходства")
            if show_meta:
                st.caption(f"id: `{r['id']}`")
                st.caption(f"📁 `{Path(str(r['image_path'])).name}`")


def main():
    st.set_page_config(
        page_title="Поиск похожих изображений",
        page_icon="🔍",
        layout="wide",
    )
    st.title("🔍 Поиск похожих изображений")
    st.caption("Bag of Visual Words (SIFT + KMeans) + Faiss")


    with st.sidebar:
        st.header("⚙️ Настройки")
        cluster_model_path = st.text_input(
            "Файл модели KMeans", MODEL_PATH + DEFAULT_CLUSTER_MODEL
        )
        index_path = st.text_input(
            "Faiss-индекс (префикс без расширения)", DEFAULT_INDEX_PATH
        )
        top_k = st.slider("Сколько похожих вернуть", 1, 50, 10)
        show_meta = st.checkbox("Показывать id и имя файла", value=True)


    try:
        encoder, index = load_pipeline(cluster_model_path, index_path)
    except FileNotFoundError as e:
        st.error(
            f"Не найдены файлы модели/индекса: `{e}`.\n\n"
            "Сначала запустите обучение (`main.py`) и индексацию (`indexing.py`)."
        )
        st.stop()
    except Exception as e:
        st.error(f"Ошибка загрузки пайплайна: `{e}`")
        st.info(
            "Проверьте, что установлены зависимости: "
            "`pip install streamlit faiss-cpu`"
        )
        st.stop()


    c1, c2, c3 = st.columns(3)
    c1.metric("Записей в базе", index.index.ntotal)
    c2.metric("Размерность вектора", index.index.d)
    c3.metric("Тип индекса", type(index.index).__name__)

    st.divider()


    st.subheader("📤 Загрузите изображение для поиска")
    uploaded = st.file_uploader(
        "Перетащите файл сюда или выберите вручную",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        help="Поддерживаются JPG, PNG, BMP, TIFF, WebP",
    )

    if uploaded is None:
        st.info("👆 Загрузите изображение, чтобы начать поиск")
        return

    query_img = decode_uploaded(uploaded)
    if query_img is None:
        st.error("Не удалось декодировать изображение")
        return


    qcol1, qcol2 = st.columns([1, 2])
    with qcol1:
        st.image(
            bgr_to_rgb(query_img),
            use_container_width=True,
            caption=uploaded.name,
        )
    with qcol2:
        h, w = query_img.shape[:2]
        st.write(f"**Файл:** `{uploaded.name}`")
        st.write(f"**Размер:** {w} × {h} px")
        st.write(f"**Искать:** {top_k} похожих")
        search_clicked = st.button(
            "🔍 Найти похожие", type="primary", use_container_width=True
        )

    if not search_clicked:
        return


    with st.spinner("Поиск по базе..."):
        results = index.search(query_img, top_k=top_k, load_images=True)

    if not results:
        st.warning("Ничего похожего не найдено")
        return

    st.divider()
    st.subheader(f"🎯 Топ-{len(results)} похожих")
    show_results_grid(results, n_cols=4, show_meta=show_meta)


if __name__ == "__main__":
    main()