from pathlib import Path
from datetime import datetime, timezone
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "tarim.db"
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2.keras"

st.set_page_config(page_title="Domates Yaprak Analizi", page_icon="🍅")
st.title("🍅 Domates Yaprak Hastalığı Analizi")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def read_sql(query, params=()):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn, params=params)

def save_prediction(filename, disease_id, confidence, model_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            """INSERT INTO predictions
               (image_id, source_file, model_id, predicted_disease_id,
                confidence, predicted_at)
               VALUES (NULL, ?, ?, ?, ?, ?)""",
            (
                filename,
                model_id,
                disease_id,
                confidence,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()

if not DB_PATH.exists():
    st.error(f"Veritabanı bulunamadı: {DB_PATH}")
    st.stop()

if not MODEL_PATH.exists():
    st.error(f"Model dosyası bulunamadı: {MODEL_PATH}")
    st.stop()

diseases = read_sql(
    "SELECT id, class_name, name_tr, severity, treatment "
    "FROM diseases ORDER BY id"
)
model_row = read_sql(
    "SELECT id FROM models WHERE name = 'MobileNetV2' ORDER BY id DESC LIMIT 1"
)

if diseases.empty or model_row.empty:
    st.error("Veritabanında hastalık sınıfları veya MobileNetV2 kaydı bulunamadı.")
    st.stop()

model = load_model()
model_id = int(model_row.iloc[0]["id"])

page = st.sidebar.radio("Sayfa", ["Tahmin", "Geçmiş", "Raporlar"])

if page == "Tahmin":
    st.subheader("Yaprak görseli yükle")
    uploaded = st.file_uploader(
        "JPG veya PNG seç",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Yüklenen görsel", width=400)

        if st.button("Hastalığı tahmin et", type="primary"):
            resized = image.resize((224, 224))
            image_array = np.asarray(resized, dtype=np.float32)
            probabilities = model.predict(image_array[None, ...], verbose=0)[0]

            if len(probabilities) != len(diseases):
                st.error("Model sınıf sayısı veritabanındaki sınıflarla uyuşmuyor.")
                st.stop()

            predicted_index = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_index])
            result = diseases.iloc[predicted_index]

            save_prediction(
                uploaded.name,
                int(result["id"]),
                confidence,
                model_id
            )

            st.success(
                f"Tahmin: **{result['name_tr']}** "
                f"(güven: **{confidence:.1%}**)"
            )
            st.write("Ciddiyet:", result["severity"])
            st.write("Genel öneri:", result["treatment"])
            st.caption(
                "Bu çıktı karar desteği içindir; uygulama öncesinde "
                "ziraat mühendisine danışın."
            )

elif page == "Geçmiş":
    st.subheader("Son tahminler")
    history = read_sql("""
        SELECT p.predicted_at AS tarih,
               p.source_file AS dosya,
               d.name_tr AS tahmin,
               p.confidence AS guven,
               m.name AS model
        FROM predictions p
        JOIN diseases d ON d.id = p.predicted_disease_id
        LEFT JOIN models m ON m.id = p.model_id
        ORDER BY p.id DESC
        LIMIT 100
    """)

    if history.empty:
        st.info("Henüz kaydedilmiş tahmin yok.")
    else:
        history["guven"] = (history["guven"] * 100).round(1).astype(str) + "%"
        st.dataframe(history, use_container_width=True, hide_index=True)

elif page == "Raporlar":
    st.subheader("Tahmin raporu")

    totals = read_sql("""
        SELECT COUNT(*) AS toplam_tahmin,
               AVG(confidence) AS ortalama_guven
        FROM predictions
    """)
    total = int(totals.iloc[0]["toplam_tahmin"])
    avg_confidence = totals.iloc[0]["ortalama_guven"]

    col1, col2 = st.columns(2)
    col1.metric("Kaydedilen tahmin", total)
    col2.metric(
        "Ortalama güven",
        "—" if pd.isna(avg_confidence) else f"{avg_confidence:.1%}"
    )

    counts = read_sql("""
        SELECT d.name_tr, COUNT(*) AS adet
        FROM predictions p
        JOIN diseases d ON d.id = p.predicted_disease_id
        GROUP BY d.name_tr
        ORDER BY adet DESC
    """)

    if counts.empty:
        st.info("Grafik oluşturmak için önce birkaç tahmin kaydet.")
    else:
        st.write("Tahminlerin sınıflara göre dağılımı")
        st.bar_chart(counts.set_index("name_tr")["adet"])

    st.write("Model karşılaştırması")
    comparison = read_sql("""
        SELECT name AS model, accuracy AS test_accuracy,
               f1_score AS macro_f1, train_seconds
        FROM models
        WHERE name IN ('Basit CNN v3', 'MobileNetV2', 'ResNet50V2')
        ORDER BY id
    """)
    st.dataframe(comparison, use_container_width=True, hide_index=True)

st.sidebar.caption(
    "Not: Eğitim verisindeki örnek konumlar ve tarihler simüle edilmiştir."
)
