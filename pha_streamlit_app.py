from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

# 1. Common page configuration & title for PHA, Diameter, and Clustering
st.set_page_config(
    page_title="Asteroid PHA, Diameter & Clustering",
    page_icon="☄️",
    layout="wide",
)

st.title("☄️ Asteroid PHA Hazard, Diameter & Clustering Suite")
st.markdown(
    "Configure parameters for each task below to inspect **PHA hazard classification**, "
    "**diameter prediction**, **SHAP explanations**, and **cluster assignment**."
)

PHA_MODEL_PATH = "model_smote_rf.pkl"
DIAM_MODEL_PATH = "model_diameter_rf.pkl"
CLUSTER_MODEL_PATH = "cluster_model.pkl"

DEFAULT_PHA_FEATURES = [
    "q", "neo", "class_APO", "class_MBA", "e", "H", "a", "n", "per", "ad", "rms"
]

# Preprocessed / standardized defaults (Sample 1 from y_test == 1)
FEATURE_DEFAULTS = {
    "q": -2.682141597080289,
    "neo": 1,
    "class_MBA": 0,
    "class_APO": 0,
    "e": -0.3908743634621318,
    "H": 2.4007931608787767,
    "n": 2.895054301575318,
    "a": -3.071921494734734,
    "per": -4.089632196879776,
    "ad": -2.577315030953779,
    "rms": 0.7496905955209988,
    "i": 0.0,
    "om": 0.0,
    "w": 0.0,
    "ma": 0.0,
    "moid": -0.5,
    "pha": 0,
    "class_ATE": 0,
    "class_AMO": 0,
}

PHA_SAMPLES = {
    "PHA Sample 1 (idx 65, class_APO=0)": {
        "q": -2.682141597080289,
        "neo": 1,
        "class_MBA": 0,
        "class_APO": 0,
        "e": -0.3908743634621318,
        "H": 2.4007931608787767,
        "n": 2.895054301575318,
        "a": -3.071921494734734,
        "per": -4.089632196879776,
        "ad": -2.577315030953779,
        "rms": 0.7496905955209988,
    },
    "PHA Sample 2 (idx 166, class_APO=1)": {
        "q": -2.3407648056592287,
        "neo": 1,
        "class_MBA": 0,
        "class_APO": 1,
        "e": 2.677101328391704,
        "H": 1.7323648281582542,
        "n": -0.3935922998072407,
        "a": 0.2783603931507376,
        "per": 0.1635778719721962,
        "ad": 2.549382753303272,
        "rms": -0.8560474534531797,
    },
    "PHA Sample 3 (idx 533, class_APO=1)": {
        "q": -2.631352493497265,
        "neo": 1,
        "class_MBA": 0,
        "class_APO": 1,
        "e": 2.677101328391704,
        "H": 1.2310435786178628,
        "n": 2.895054301575318,
        "a": -3.071921494734734,
        "per": -2.479420312880435,
        "ad": -2.336711769181232,
        "rms": -0.7109257285868646,
    },
    "PHA Sample 4 (idx 1220, class_APO=1)": {
        "q": -2.6594289843056247,
        "neo": 1,
        "class_MBA": 0,
        "class_APO": 1,
        "e": 2.677101328391704,
        "H": 1.8437695502783409,
        "n": -0.2490767108532059,
        "a": 0.1155453517291131,
        "per": 0.0700290583934765,
        "ad": 2.549382753303272,
        "rms": -2.195227722815396,
    },
}


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_data
def load_optional_sample(csv_path: str, cols: tuple, n_rows: int = 1500):
    p = Path(csv_path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    available = [c for c in cols if c in df.columns]
    if len(available) != len(cols):
        return None
    sample = df[available].dropna()
    if len(sample) > n_rows:
        sample = sample.sample(n=n_rows, random_state=42)
    return sample.reset_index(drop=True)


def get_expected_features(model, fallback):
    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return list(fallback)


def extract_tree_estimator(model):
    if hasattr(model, "named_steps"):
        for key in ("rf", "classifier", "regressor", "model"):
            if key in model.named_steps:
                return model.named_steps[key]
        return list(model.named_steps.values())[-1]
    return model


def extract_cluster_estimator(model):
    if hasattr(model, "named_steps"):
        for key in ("kmeans", "cluster", "model"):
            if key in model.named_steps:
                return model.named_steps[key]
        return list(model.named_steps.values())[-1]
    return model


def render_feature_inputs(
    features: list[str],
    prefix: str,
    cols_per_row: int = 4,
    overrides: dict | None = None,
) -> dict:
    """Render unrestricted numeric/binary inputs for an arbitrary list of feature names."""
    values = {}
    for start in range(0, len(features), cols_per_row):
        row_feats = features[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for idx, feat in enumerate(row_feats):
            base_val = (
                overrides[feat]
                if (overrides is not None and feat in overrides)
                else FEATURE_DEFAULTS.get(feat, 0.0)
            )
            with cols[idx]:
                if feat in {"neo", "class_APO", "class_MBA", "class_ATE", "class_AMO"}:
                    int_val = 1 if int(round(float(base_val))) == 1 else 0
                    choice = st.selectbox(
                        f"{feat}",
                        options=[0, 1],
                        index=1 if int_val == 1 else 0,
                        key=f"{prefix}_{feat}",
                    )
                    values[feat] = int(choice)
                else:
                    values[feat] = st.number_input(
                        f"{feat}",
                        value=float(base_val),
                        step=0.01,
                        format="%.6f",
                        key=f"{prefix}_{feat}",
                    )
    return values


def build_shap_waterfall_fig(model, input_df: pd.DataFrame, title: str, class_idx: int = 1):
    """Build a compact SHAP waterfall figure for a single-row DataFrame."""
    estimator = extract_tree_estimator(model)

    X_shap = input_df.copy()
    if hasattr(model, "named_steps") and len(model.named_steps) > 1:
        for step_name, step in list(model.named_steps.items())[:-1]:
            if step_name in {"smote", "prep"} or step == "passthrough":
                continue
            if hasattr(step, "transform"):
                transformed = step.transform(X_shap)
                if hasattr(transformed, "toarray"):
                    transformed = transformed.toarray()
                out_cols = getattr(step, "get_feature_names_out", lambda: X_shap.columns)()
                X_shap = pd.DataFrame(transformed, columns=out_cols)

    explainer = shap.TreeExplainer(estimator)
    shap_exp = explainer(X_shap)

    vals = shap_exp.values
    bases = shap_exp.base_values
    row_data = X_shap.iloc[0]

    if isinstance(vals, list):
        row_vals = np.asarray(vals[class_idx])[0]
        row_base = (
            np.asarray(bases[class_idx])[0]
            if np.ndim(bases) > 0
            else float(bases)
        )
    elif vals.ndim == 3:
        row_vals = vals[0, :, class_idx]
        row_base = (
            bases[0, class_idx]
            if np.ndim(bases) == 2
            else (bases[class_idx] if np.ndim(bases) == 1 else float(bases))
        )
    else:
        row_vals = vals[0]
        row_base = bases[0] if np.ndim(bases) > 0 else float(bases)

    exp_1d = shap.Explanation(
        values=row_vals,
        base_values=float(row_base),
        data=row_data.values,
        feature_names=list(X_shap.columns),
    )

    fig, ax = plt.subplots(figsize=(5.2, 2.8), dpi=110)
    plt.sca(ax)
    shap.plots.waterfall(exp_1d, max_display=6, show=False)
    ax.set_title(title, fontsize=9.5, pad=6)
    ax.tick_params(axis="both", labelsize=8)
    plt.tight_layout()
    return fig


def plot_cluster_assignment(
    cluster_model, input_df: pd.DataFrame, cluster_id: int, bg_df: pd.DataFrame | None
):
    """Visualize where the input point lands relative to clusters and centroids."""
    fig, ax = plt.subplots(figsize=(7.5, 4.0))

    x_col = "a" if "a" in input_df.columns else input_df.columns[0]
    y_col = "H" if "H" in input_df.columns else input_df.columns[min(1, len(input_df.columns) - 1)]

    if bg_df is not None and not bg_df.empty and x_col in bg_df.columns and y_col in bg_df.columns:
        bg_labels = cluster_model.predict(bg_df[input_df.columns])
        sc = ax.scatter(
            bg_df[x_col],
            bg_df[y_col],
            c=bg_labels,
            cmap="tab10",
            alpha=0.3,
            s=18,
            label="Sampled Asteroids",
        )
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Cluster")

    cluster_est = extract_cluster_estimator(cluster_model)
    if hasattr(cluster_est, "cluster_centers_"):
        centers = cluster_est.cluster_centers_
        if hasattr(cluster_model, "named_steps") and len(cluster_model.named_steps) > 1:
            for _, step in list(cluster_model.named_steps.items())[:-1]:
                if hasattr(step, "inverse_transform"):
                    centers = step.inverse_transform(centers)
        centers_df = pd.DataFrame(centers, columns=input_df.columns)
        if x_col in centers_df.columns and y_col in centers_df.columns:
            ax.scatter(
                centers_df[x_col],
                centers_df[y_col],
                marker="X",
                s=150,
                color="black",
                edgecolor="white",
                linewidth=1.0,
                label="Cluster Centroids",
            )

    ax.scatter(
        [input_df[x_col].iloc[0]],
        [input_df[y_col].iloc[0]],
        marker="*",
        s=340,
        color="#FF2B2B",
        edgecolor="black",
        linewidth=1.2,
        zorder=5,
        label=f"Input Asteroid (Cluster {cluster_id})",
    )

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f"Cluster Visualization ({x_col} vs {y_col}) — Assigned: Cluster {cluster_id}")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    return fig


# ==============================================================================
# SECTION 1: PHA PREDICTION
# ==============================================================================
st.divider()
st.subheader("PHA Prediction")

if Path(PHA_MODEL_PATH).exists():
    pha_model = load_model(PHA_MODEL_PATH)
    pha_features = get_expected_features(pha_model, DEFAULT_PHA_FEATURES)

    selected_preset = st.selectbox(
        "Load PHA Sample Preset (optional)",
        options=["Custom / Current"] + list(PHA_SAMPLES.keys()),
        key="pha_preset_select",
    )
    preset_vals = PHA_SAMPLES.get(selected_preset)

    if preset_vals:
        for k, v in preset_vals.items():
            st.session_state[f"pha_{k}"] = int(v) if k in {"neo", "class_APO", "class_MBA"} else float(v)

    with st.form("pha_prediction_form"):
        pha_inputs = render_feature_inputs(pha_features, prefix="pha", cols_per_row=4)
        pha_submit = st.form_submit_button("Predict PHA Hazard", type="primary")

    if pha_submit:
        pha_df = pd.DataFrame([pha_inputs])[pha_features]
        pha_pred = int(pha_model.predict(pha_df)[0])
        pha_prob = float(pha_model.predict_proba(pha_df)[0][1]) * 100.0

        if pha_pred == 1:
            st.error(
                f"🚨 **PHA Prediction: Potentially Hazardous Asteroid (PHA)** — "
                f"Probability: **{pha_prob:.2f}%**"
            )
        else:
            st.success(
                f"✅ **PHA Prediction: Non-PHA (Not Potentially Hazardous)** — "
                f"PHA Probability: **{pha_prob:.2f}%**"
            )

        st.markdown("#### SHAP Explanation (PHA Prediction)")
        try:
            fig_pha_shap = build_shap_waterfall_fig(
                pha_model,
                pha_df,
                title="SHAP Waterfall — PHA Hazard Class (1)",
                class_idx=1,
            )
            shap_col_pha, _ = st.columns([1, 1.4])
            with shap_col_pha:
                st.pyplot(fig_pha_shap, use_container_width=False)
            plt.close(fig_pha_shap)
        except Exception as err:
            st.warning(f"Could not generate PHA SHAP plot: {err}")
else:
    st.warning(f"PHA model file `{PHA_MODEL_PATH}` not found in the current directory.")


# ==============================================================================
# SECTION 2: DIAMETER PREDICTION
# ==============================================================================
st.divider()
st.subheader("Diameter Prediction")

if Path(DIAM_MODEL_PATH).exists():
    diam_model = load_model(DIAM_MODEL_PATH)
    diam_features = get_expected_features(diam_model, DEFAULT_PHA_FEATURES)

    with st.form("diameter_prediction_form"):
        diam_inputs = render_feature_inputs(diam_features, prefix="diam", cols_per_row=4)
        diam_submit = st.form_submit_button("Predict Diameter", type="primary")

    if diam_submit:
        diam_df = pd.DataFrame([diam_inputs])[diam_features]
        pred_diameter = float(diam_model.predict(diam_df)[0])

        st.metric(label="Predicted Asteroid Diameter", value=f"{pred_diameter:.3f} km")

        st.markdown("#### SHAP Explanation (Diameter Prediction)")
        try:
            fig_diam_shap = build_shap_waterfall_fig(
                diam_model,
                diam_df,
                title="SHAP Waterfall — Predicted Diameter",
            )
            shap_col_diam, _ = st.columns([1, 1.4])
            with shap_col_diam:
                st.pyplot(fig_diam_shap, use_container_width=False)
            plt.close(fig_diam_shap)
        except Exception as err:
            st.warning(f"Could not generate Diameter SHAP plot: {err}")
else:
    st.warning(f"Diameter model file `{DIAM_MODEL_PATH}` not found in the current directory.")


# ==============================================================================
# SECTION 3: CLUSTERING
# ==============================================================================
st.divider()
st.subheader("Clustering")

if Path(CLUSTER_MODEL_PATH).exists():
    cluster_model = load_model(CLUSTER_MODEL_PATH)
    cluster_features = get_expected_features(cluster_model, DEFAULT_PHA_FEATURES)

    with st.form("clustering_form"):
        cluster_inputs = render_feature_inputs(cluster_features, prefix="clust", cols_per_row=4)
        cluster_submit = st.form_submit_button("Predict Cluster", type="primary")

    if cluster_submit:
        cluster_df = pd.DataFrame([cluster_inputs])[cluster_features]
        cluster_id = int(cluster_model.predict(cluster_df)[0])

        st.info(f"🪐 **Clustering Result:** Input falls into **Cluster {cluster_id}**")

        st.markdown("#### Cluster Assignment Visualization")
        bg_sample = load_optional_sample("test_preprocessed.csv", tuple(cluster_features))
        if bg_sample is None:
            bg_sample = load_optional_sample("test_preprocessed_da.csv", tuple(cluster_features))

        fig_cluster = plot_cluster_assignment(cluster_model, cluster_df, cluster_id, bg_sample)
        st.pyplot(fig_cluster)
        plt.close(fig_cluster)
else:
    st.warning(f"Clustering model file `{CLUSTER_MODEL_PATH}` not found in the current directory.")