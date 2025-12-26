from __future__ import annotations

import io
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline

from preprocessing import (
    PreparedData,
    make_readiness_category,
    prepare_classification_data,
    decode_labels,
)
from utils import evaluate_classification, results_to_dataframe

import model_knn
import model_svm
import model_tree
import model_rf
import model_mlp


MODEL_BUILDERS = {
    "KNN": model_knn.build_model,
    "SVM": model_svm.build_model,
    "Decision Tree": model_tree.build_model,
    "Random Forest": model_rf.build_model,
    "Deep Learning (MLP)": model_mlp.build_model,
}


def _read_csv(uploaded_file) -> pd.DataFrame:
    raw = uploaded_file.read()
    return pd.read_csv(io.BytesIO(raw))


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    return fig


def infer_feature_widgets(df: pd.DataFrame, feature_cols: List[str]) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for col in feature_cols:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            col_min = float(np.nanmin(arr)) if np.isfinite(np.nanmin(arr)) else 0.0
            col_max = float(np.nanmax(arr)) if np.isfinite(np.nanmax(arr)) else 1.0
            if col_min == col_max:
                col_min, col_max = col_min - 1.0, col_max + 1.0
            default = float(np.nanmedian(arr)) if np.isfinite(np.nanmedian(arr)) else 0.0
            step = (col_max - col_min) / 200.0 if (col_max - col_min) > 0 else 1.0
            values[col] = st.number_input(col, value=default, min_value=col_min, max_value=col_max, step=step)
        else:
            options = sorted([x for x in s.dropna().astype(str).unique().tolist()])
            if not options:
                options = [""]
            values[col] = st.selectbox(col, options=options, index=0)
    return values


def render_data_summary(df: pd.DataFrame) -> None:
    st.subheader("Ringkasan Data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{df.shape[0]}")
    c2.metric("Jumlah kolom", f"{df.shape[1]}")
    c3.metric("Missing values (total)", f"{int(df.isna().sum().sum())}")

    with st.expander("Lihat 10 baris pertama"):
        st.dataframe(df.head(10), use_container_width=True)

    with st.expander("Tipe data & missing per kolom"):
        info = pd.DataFrame(
            {
                "dtype": df.dtypes.astype(str),
                "missing": df.isna().sum(),
                "unique": df.nunique(dropna=True),
            }
        )
        st.dataframe(info, use_container_width=True)

    with st.expander("Statistik deskriptif (numerik)"):
        st.dataframe(df.describe(include=[np.number]).T, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Aplikasi Klasifikasi - Perbandingan Model", layout="wide")
    st.title("Aplikasi Klasifikasi: Perbandingan Model ML (CSV)")

    st.caption(
        "Fitur: upload dataset CSV, ringkasan data, pilih target & model, training, evaluasi "
        "(Accuracy/Precision/Recall/F1), confusion matrix, dan prediksi data baru."
    )

    with st.sidebar:
        st.header("Pengaturan")
        uploaded = st.file_uploader("Upload dataset (.csv)", type=["csv"])
        st.divider()
        test_size = st.slider("Test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
        random_state = st.number_input("Random state", min_value=0, max_value=10_000, value=42, step=1)
        st.divider()
        st.subheader("Target / Label")

    if uploaded is None:
        st.info("Upload file CSV untuk mulai.")
        st.code("streamlit run app.py", language="bash")
        return

    df = _read_csv(uploaded)
    render_data_summary(df)

    AUTO_TARGET_KEY = "AUTO: Readiness_Category (binning AI_Readiness_Score)"
    target_options = [AUTO_TARGET_KEY] + df.columns.tolist()

    with st.sidebar:
        target_choice = st.selectbox("Pilih kolom target (label)", target_options, index=0)

        bins = 3
        if target_choice == AUTO_TARGET_KEY:
            st.caption("Target otomatis: membuat kelas dari AI_Readiness_Score (quantile).")
            bins = st.slider("Jumlah kelas (bin)", 2, 5, 3, 1)

        numeric_binning = False
        if target_choice != AUTO_TARGET_KEY and pd.api.types.is_numeric_dtype(df[target_choice]):
            st.caption("Kolom target numerik terdeteksi. Untuk klasifikasi, Anda bisa melakukan binning.")
            numeric_binning = st.toggle("Binning target numerik menjadi kelas", value=True)
            if numeric_binning:
                bins = st.slider("Jumlah kelas (bin)", 2, 5, 3, 1)

        st.divider()
        st.subheader("Pilih model (minimal 3)")
        selected_models = st.multiselect(
            "Model",
            list(MODEL_BUILDERS.keys()),
            default=["KNN", "SVM", "Decision Tree"],
        )

        st.divider()
        st.subheader("Hyperparameter (opsional)")
        knn_k = st.slider("KNN: k", 1, 25, 5)
        svm_kernel = st.selectbox("SVM: kernel", ["rbf", "linear", "poly", "sigmoid"], index=0)
        svm_c = st.number_input("SVM: C", min_value=0.01, max_value=100.0, value=1.0, step=0.1)
        tree_max_depth = st.slider("Decision Tree: max_depth", 1, 30, 10)
        rf_estimators = st.slider("Random Forest: n_estimators", 50, 600, 300, step=50)
        mlp_hidden1 = st.slider("MLP: hidden layer 1", 8, 256, 64, step=8)
        mlp_hidden2 = st.slider("MLP: hidden layer 2", 0, 256, 32, step=8)
        mlp_max_iter = st.slider("MLP: max_iter", 200, 1500, 1000, step=100)

    if len(selected_models) < 3:
        st.warning("Pilih minimal 3 model agar sesuai requirement tugas.")
        return

    df_work = df.copy()
    if target_choice == AUTO_TARGET_KEY:
        if "AI_Readiness_Score" not in df_work.columns:
            st.error("Kolom AI_Readiness_Score tidak ditemukan. Pilih target lain.")
            return
        df_work = make_readiness_category(df_work, score_col="AI_Readiness_Score", n_bins=bins)
        target_col = "Readiness_Category"
        if "AI_Readiness_Score" in df_work.columns:
            df_work = df_work.drop(columns=["AI_Readiness_Score"])
    else:
        target_col = target_choice
        if numeric_binning:
            df_work = make_readiness_category(df_work, score_col=target_col, n_bins=bins, out_col=f"{target_col}_binned")
            target_col = f"{target_col}_binned"

    st.subheader("Training & Evaluasi")
    train_btn = st.button("Train & Evaluate")

    if "trained" not in st.session_state:
        st.session_state["trained"] = False

    if train_btn:
        prepared: PreparedData = prepare_classification_data(
            df_work,
            target_col=target_col,
            test_size=float(test_size),
            random_state=int(random_state),
        )

        st.session_state["prepared"] = prepared
        st.session_state["pipelines"] = {}
        st.session_state["results"] = {}
        st.session_state["trained"] = True

        params_by_model = {
            "KNN": {"n_neighbors": int(knn_k)},
            "SVM": {"kernel": svm_kernel, "C": float(svm_c)},
            "Decision Tree": {"max_depth": int(tree_max_depth)},
            "Random Forest": {"n_estimators": int(rf_estimators)},
            "Deep Learning (MLP)": {
                "hidden_layer_sizes": (int(mlp_hidden1),) if int(mlp_hidden2) == 0 else (int(mlp_hidden1), int(mlp_hidden2)),
                "max_iter": int(mlp_max_iter),
            },
        }

        progress = st.progress(0.0, text="Training model...")
        for i, mname in enumerate(selected_models, start=1):
            est = MODEL_BUILDERS[mname](**params_by_model[mname])

            pipe = Pipeline(
                steps=[
                    ("preprocess", prepared.preprocessor),
                    ("model", est),
                ]
            )
            pipe.fit(prepared.X_train, prepared.y_train)
            y_pred = pipe.predict(prepared.X_test)

            metrics, cm = evaluate_classification(prepared.y_test, y_pred)
            st.session_state["pipelines"][mname] = pipe
            st.session_state["results"][mname] = {"metrics": metrics, "confusion_matrix": cm}

            progress.progress(i / len(selected_models), text=f"Selesai: {mname}")

        progress.empty()
        st.success("Training dan evaluasi selesai.")

    if st.session_state.get("trained", False):
        prepared: PreparedData = st.session_state["prepared"]
        results: Dict[str, Any] = st.session_state["results"]

        df_results = results_to_dataframe(results)
        st.dataframe(df_results, use_container_width=True)

        st.subheader("Confusion Matrix")
        class_names = decode_labels(prepared.label_encoder, np.arange(len(prepared.label_encoder.classes_)))

        cols = st.columns(2)
        idx = 0
        for mname, res in results.items():
            fig = plot_confusion_matrix(res["confusion_matrix"], class_names=class_names, title=mname)
            cols[idx % 2].pyplot(fig, clear_figure=True)
            idx += 1

        csv_bytes = df_results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download ringkasan metrik (CSV)",
            data=csv_bytes,
            file_name="model_metrics.csv",
            mime="text/csv",
        )

        st.subheader("Prediksi Data Baru")
        pred_model = st.selectbox("Pilih model untuk prediksi", list(results.keys()), index=0)

        with st.form("pred_form"):
            st.write("Masukkan nilai fitur berikut:")
            inputs = infer_feature_widgets(df_work, prepared.feature_cols)
            submitted = st.form_submit_button("Prediksi")

        if submitted:
            x_new = pd.DataFrame([inputs], columns=prepared.feature_cols)
            pipe: Pipeline = st.session_state["pipelines"][pred_model]
            y_hat = pipe.predict(x_new)[0]
            y_hat_disp = decode_labels(prepared.label_encoder, np.array([y_hat]))[0]
            st.success(f"Hasil prediksi ({pred_model}): **{y_hat_disp}**")


if __name__ == "__main__":
    main()
