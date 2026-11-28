import os

import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Prediksi Tumor Payudara", page_icon="🩺", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.joblib")


# ----------------------------------------------------------------- Data
@st.cache_data
def load_data():
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    df["target"] = 1 - df["target"]  # 1 = ganas, 0 = jinak
    features = [c for c in df.columns if c.startswith("mean ")]
    return df[features], df["target"], features


X, y, FEATURES = load_data()


# ----------------------------------------------------------------- Model
@st.cache_resource
def load_model():
    """Muat model.joblib. Jika gagal (mis. beda versi library), latih ulang otomatis."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=100, max_depth=5, min_samples_split=5,
                min_samples_leaf=2, random_state=42)),
        ])
        model.fit(X, y)
        return model


model = load_model()

# Hasil eksperimen (dari train.py): evaluasi pada test set setelah tuning
HASIL = pd.DataFrame(
    {
        "accuracy": [0.9298, 0.9298, 0.9737],
        "precision": [0.8864, 0.9250, 0.9756],
        "recall": [0.9286, 0.8810, 0.9524],
        "f1": [0.9070, 0.9024, 0.9639],
        "roc_auc": [0.9845, 0.9845, 0.9891],
    },
    index=["Logistic Regression", "Random Forest", "SVM (RBF)"],
)
CV = pd.DataFrame(
    {
        "F1 CV sebelum tuning": [0.9184, 0.9244, 0.9194],
        "F1 CV sesudah tuning": [0.9192, 0.9287, 0.9249],
        "Parameter terbaik": [
            "C=100, penalty=l2",
            "n_estimators=100, max_depth=5, min_samples_split=5, min_samples_leaf=2",
            "C=100, gamma=0.01",
        ],
    },
    index=["Logistic Regression", "Random Forest", "SVM (RBF)"],
)

# ----------------------------------------------------------------- UI
st.title("🩺 Prediksi Tumor Payudara: Jinak atau Ganas")
st.caption("Mini Project Machine Learning · Dataset: Breast Cancer Wisconsin (Diagnostic) · Model: Random Forest")
st.warning("Aplikasi ini hanya untuk pembelajaran dan **bukan** alat diagnosis medis.")

tab_pred, tab_model, tab_about = st.tabs(["🔮 Prediksi", "📊 Performa Model", "ℹ️ Tentang"])

with tab_pred:
    st.subheader("Masukkan nilai fitur hasil pengukuran sel")
    st.write("Geser slider atau ketik nilainya. Nilai awal adalah rata-rata dataset.")

    values = {}
    cols = st.columns(2)
    for i, feat in enumerate(FEATURES):
        lo, hi, mean = float(X[feat].min()), float(X[feat].max()), float(X[feat].mean())
        pad = (hi - lo) * 0.1
        with cols[i % 2]:
            values[feat] = st.slider(
                feat.replace("mean ", "").capitalize() + " (rata-rata)",
                min_value=max(0.0, lo - pad),
                max_value=hi + pad,
                value=mean,
                format="%.4f" if hi < 1 else "%.2f",
                key=feat,
            )

    if st.button("Prediksi", type="primary", width="stretch"):
        X_new = pd.DataFrame([values])[FEATURES]
        pred = int(model.predict(X_new)[0])
        p_ganas = float(model.predict_proba(X_new)[0][1])

        st.divider()
        if pred == 1:
            st.error(f"### Prediksi: GANAS (malignant)  ·  probabilitas {p_ganas:.1%}")
        else:
            st.success(f"### Prediksi: JINAK (benign)  ·  probabilitas {1 - p_ganas:.1%}")

        c1, c2 = st.columns(2)
        c1.metric("Probabilitas Jinak", f"{1 - p_ganas:.1%}")
        c2.metric("Probabilitas Ganas", f"{p_ganas:.1%}")
        st.progress(p_ganas, text="Probabilitas ganas")

with tab_model:
    st.subheader("Perbandingan Model (setelah tuning, pada test set)")
    st.dataframe(HASIL.style.format("{:.4f}").highlight_max(axis=0, color="#cfe8cf"), width="stretch")
    st.bar_chart(HASIL)

    st.subheader("Dampak Hyperparameter Tuning (GridSearchCV, 5-fold)")
    st.dataframe(CV, width="stretch")

    st.subheader("Feature Importance (model Random Forest)")
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()
        st.bar_chart(imp, horizontal=True)

with tab_about:
    st.markdown(
        """
**Dataset.** Breast Cancer Wisconsin (Diagnostic): 569 sampel, memakai 10 fitur *mean*.

**Metode.** `StandardScaler` dan model dibungkus dalam `Pipeline`. Tiga model dibandingkan
(Logistic Regression, Random Forest, SVM RBF). Tuning memakai `GridSearchCV` dengan
`StratifiedKFold` 5-fold. Model terbaik dipilih berdasarkan F1 cross-validation, lalu
dievaluasi pada test set 20%.

**Catatan.** Kelas positif adalah *ganas*, sehingga *recall* penting agar kasus ganas
tidak terlewat.
"""
    )
