import io
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "churn_model.pkl")


# 2. BLUE DASHBOARD THEME
st.markdown(
    """
    <style>
    :root {
        --navy: #07152d;
        --navy-2: #0b2042;
        --panel: #0c1d3b;
        --panel-2: #10284e;
        --line: rgba(116, 169, 235, .20);
        --blue: #1687f8;
        --cyan: #55b8ff;
        --muted: #a8bddb;
        --white: #f5f8ff;
        --green: #20d48a;
    }

    .stApp {
        background:
            radial-gradient(circle at 78% 0%, rgba(18, 94, 180, .22), transparent 34%),
            linear-gradient(135deg, #061329 0%, #07172f 52%, #061226 100%);
        color: var(--white);
    }

    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a1b38 0%, #07142b 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #eaf2ff; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: rgba(16, 40, 78, .72);
        border: 1px dashed rgba(110, 180, 255, .42);
        border-radius: 12px;
        padding: 8px;
    }

    h1, h2, h3 { color: #f7faff !important; letter-spacing: -.02em; }
    p, label, span, small { color: #d9e6fb; }
    [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
    [data-testid="stMarkdownContainer"] a { color: var(--cyan); }

    .hero-title {
        font-size: clamp(2rem, 4vw, 3.35rem);
        line-height: 1.08;
        font-weight: 800;
        color: #f6f9ff;
        margin: 4px 0 10px 0;
    }
    .hero-title .accent { color: #39a2ff; }
    .hero-subtitle {
        color: #b7cbea;
        font-size: 1.05rem;
        margin-bottom: 22px;
    }
    .eyebrow {
        display: inline-block;
        color: #cfe4ff;
        border: 1px solid rgba(93, 164, 255, .36);
        background: rgba(22, 75, 139, .18);
        border-radius: 999px;
        padding: 7px 13px;
        font-size: .78rem;
        letter-spacing: .04em;
        margin-bottom: 14px;
    }
    .brand-mark {
        padding: 12px 8px 20px 8px;
        text-align: center;
        border-bottom: 1px solid var(--line);
        margin-bottom: 18px;
    }
    .brand-icon { font-size: 2.6rem; line-height: 1.2; }
    .brand-name { font-size: 1.17rem; font-weight: 800; line-height: 1.3; }
    .brand-name .accent { color: #42a5ff; }
    .brand-tagline { font-size: .86rem; color: #a9c4e8; font-style: italic; margin-top: 12px; }

    .panel {
        background: linear-gradient(145deg, rgba(12, 31, 62, .96), rgba(8, 24, 49, .96));
        border: 1px solid rgba(92, 153, 226, .25);
        border-radius: 18px;
        padding: 19px 20px;
        box-shadow: 0 14px 40px rgba(0, 0, 0, .16);
    }
    .panel-heading { font-size: 1.12rem; font-weight: 750; margin-bottom: 13px; color: #f5f9ff; }
    .section-note { color: #a9c2e3; font-size: .9rem; margin: -4px 0 14px 0; }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(15, 40, 79, .96), rgba(9, 28, 57, .96));
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 15px 16px;
    }
    [data-testid="stMetricLabel"] { color: #8fcaff !important; }
    [data-testid="stMetricValue"] { color: #f7faff !important; }

    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        width: 100%;
        border: 0;
        border-radius: 10px;
        min-height: 44px;
        color: white;
        font-weight: 750;
        background: linear-gradient(90deg, #0877e9, #168dfb);
        box-shadow: 0 7px 18px rgba(0, 106, 230, .20);
        transition: .18s ease-in-out;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
        border: 0;
        color: white;
        background: linear-gradient(90deg, #168dfb, #36a7ff);
        transform: translateY(-1px);
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {
        background: rgba(5, 19, 41, .82) !important;
        border-color: rgba(111, 166, 231, .34) !important;
        border-radius: 9px !important;
    }
    div[data-baseweb="select"] *, div[data-baseweb="input"] * { color: #f0f6ff !important; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
    hr { border-color: rgba(111, 166, 231, .20) !important; }

    .result-header {
        padding: 14px 16px;
        margin: -1px -1px 18px -1px;
        border-radius: 13px;
        background: linear-gradient(90deg, rgba(18, 148, 111, .30), rgba(13, 91, 91, .18));
        border: 1px solid rgba(32, 212, 138, .24);
        font-size: 1.13rem;
        font-weight: 800;
    }
    .gauge-wrap { display:flex; justify-content:center; padding: 12px 0 20px 0; }
    .gauge {
        width: 178px; height: 178px; border-radius: 50%;
        display:flex; align-items:center; justify-content:center;
        background: conic-gradient(#20d48a 0deg var(--risk-angle), #173b56 var(--risk-angle) 360deg);
        box-shadow: 0 0 28px rgba(32, 212, 138, .12);
        position: relative;
    }
    .gauge:before {
        content:""; position:absolute; inset:12px; border-radius:50%;
        background: #091b36; border: 1px solid rgba(99, 173, 229, .18);
    }
    .gauge-inner { position:relative; z-index:1; text-align:center; }
    .gauge-value { font-size:2.35rem; line-height:1.05; font-weight:850; color:#fff; }
    .gauge-label { color:#bcd0eb; font-size:.9rem; font-weight:650; margin-top:5px; }
    .result-message {
        border-radius: 12px; padding: 13px 14px; text-align:center;
        background: rgba(16, 105, 88, .24); border: 1px solid rgba(32, 212, 138, .30);
        color: #e5fff4; font-weight: 700;
    }
    .result-message.high {
        background: rgba(148, 55, 73, .22); border-color: rgba(255, 100, 125, .32);
        color: #ffe8ed;
    }
    .interpretation {
        border-radius: 12px; padding: 13px 14px; margin-top: 14px;
        background: rgba(19, 66, 120, .22); border: 1px solid rgba(70, 153, 244, .28);
        color: #c8ddfa; font-size: .9rem;
    }
    .muted { color: #a9c2e3; }
    .footer { text-align:center; color:#819bbd; font-size:.8rem; padding: 18px 0 4px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)


# 3. MODEL + DATASET LOADING
@st.cache_resource
def load_model(model_path: str):
    saved = joblib.load(model_path)
    if not isinstance(saved, dict) or "model" not in saved or "features" not in saved:
        raise ValueError(
            "The model file must contain a dictionary with 'model' and 'features'."
        )
    return saved["model"], list(saved["features"])


@st.cache_data
def load_dataset(file_bytes: bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


try:
    model, features = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load churn_model.pkl: {exc}")
    st.info("Place churn_model.pkl in the same folder as app.py.")
    st.stop()


# ============================================================
# 4. FRIENDLY LABELS FOR COMMON TELCO ENCODINGS
#    If an unseen encoding is encountered, the app safely shows
#    the actual numeric values from the uploaded dataset.
# ============================================================
def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


TELCO_LABELS = {
    "gender": {0: "Female", 1: "Male"},
    "seniorcitizen": {0: "No", 1: "Yes"},
    "partner": {0: "No", 1: "Yes"},
    "dependents": {0: "No", 1: "Yes"},
    "phoneservice": {0: "No", 1: "Yes"},
    # In the cleaned training dataset, unavailable-service categories
    # were merged into "No", so these fields are binary Yes/No inputs.
    "multiplelines": {0: "No", 1: "Yes"},
    "onlinesecurity": {0: "No", 1: "Yes"},
    "onlinebackup": {0: "No", 1: "Yes"},
    "deviceprotection": {0: "No", 1: "Yes"},
    "techsupport": {0: "No", 1: "Yes"},
    "streamingtv": {0: "No", 1: "Yes"},
    "streamingmovies": {0: "No", 1: "Yes"},
    "contract": {0: "Month-to-month", 1: "One year", 2: "Two year"},
    "paperlessbilling": {0: "No", 1: "Yes"},
    "paymentmethod": {
        0: "Bank transfer (automatic)",
        1: "Credit card (automatic)",
        2: "Electronic check",
        3: "Mailed check",
    },
}


def as_int_if_whole(value):
    try:
        numeric = float(value)
        if numeric.is_integer():
            return int(numeric)
    except (TypeError, ValueError):
        pass
    return value


def friendly_value(feature: str, value) -> str:
    key = normalize_name(feature)
    normalized_value = as_int_if_whole(value)
    mapping = TELCO_LABELS.get(key, {})
    if normalized_value in mapping:
        return mapping[normalized_value]

    # One-hot columns conventionally use 0 = No and 1 = Yes.
    if "_" in str(feature) and normalized_value in (0, 1):
        return "No" if normalized_value == 0 else "Yes"

    return str(normalized_value)


def pretty_feature_name(feature: str) -> str:
    name = str(feature).replace("__", "_").replace("_", " ").strip()
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return name.title()


def is_continuous_feature(feature: str, series: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(series):
        return False
    name = normalize_name(feature)
    continuous_names = {
        "tenure", "monthlycharges", "totalcharges", "monthlycharge",
        "totalcharge", "age", "customerservicecalls"
    }
    return name in continuous_names or series.nunique(dropna=True) > 8


# 5. SIDEBAR + CSV UPLOADER
with st.sidebar:
    st.markdown(
        """
        <div class="brand-mark">
            <div class="brand-icon">◉</div>
            <div class="brand-name">Customer<br>Churn <span class="accent">Prediction</span></div>
            <div class="brand-tagline">Predict Today ..<br>Retain Tomorrow</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### 📂 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Choose your processed CSV file",
        type=["csv"],
        help="Upload the cleaned and encoded dataset used for this project.",
        label_visibility="collapsed",
    )
    st.caption("Upload the processed Telco CSV to activate the dashboard.")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Home", "Model Performance", "Dataset Explorer", "About", "Project Info"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("#### PROJECT INFO")
    st.caption("Machine Learning Project")
    st.caption("Logistic Regression")
    st.caption("Telco Customer Churn")


# 6. LANDING STATE UNTIL DATA IS UPLOADED
if uploaded_file is None:
    st.markdown('<div class="eyebrow">🎓 MACHINE LEARNING PROJECT</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-title">Customer Churn <span class="accent">Prediction</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-subtitle">Use customer information to predict whether they will leave the company.</div>',
        unsafe_allow_html=True,
    )
    st.warning("Upload Telco_data_after.csv from the sidebar to open the dashboard.")
    left, right = st.columns(2)
    with left:
        st.markdown('<div class="panel"><div class="panel-heading">👤 Customer Information</div><p class="muted">Enter customer details and receive a churn-risk prediction based on the trained machine-learning model.</p></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="panel-heading">✅ Prediction Result</div><p class="muted">Your churn probability and interpretation will appear here after a prediction.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="footer">Customer Churn Prediction &nbsp; | &nbsp; Powered by Machine Learning</div>', unsafe_allow_html=True)
    st.stop()


try:
    df = load_dataset(uploaded_file.getvalue())
except Exception as exc:
    st.error(f"Could not read the uploaded CSV file: {exc}")
    st.stop()

required_columns = features + ["Churn"]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    st.error("The uploaded dataset does not match the trained model.")
    st.write("Missing required columns:", missing_columns)
    st.info("Upload the processed Telco_data_after.csv file that matches churn_model.pkl.")
    st.stop()

non_numeric = [column for column in features if not pd.api.types.is_numeric_dtype(df[column])]
if non_numeric:
    st.error("These model input columns are not numeric in the uploaded dataset:")
    st.write(non_numeric)
    st.info("The model expects the same encoded numeric features used during training.")
    st.stop()

if df[features].isna().any().any():
    missing_counts = df[features].isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    st.error("The uploaded dataset contains missing values in model features.")
    st.dataframe(missing_counts.rename("Missing values").to_frame(), width="stretch")
    st.info("Please upload the cleaned dataset with missing feature values handled.")
    st.stop()

churn_values = set(df["Churn"].dropna().astype(str).unique())
if not churn_values.issubset({"0", "1", "0.0", "1.0"}):
    st.error("The Churn target column must be encoded as 0 and 1.")
    st.stop()


# 7. COMMON HEADER
def page_header(title: str, subtitle: str):
    st.markdown('<div class="eyebrow">🎓 MACHINE LEARNING PROJECT</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def get_feature_input(feature: str, series: pd.Series, position: int):
    """Create a user-friendly widget while returning the model's numeric value."""
    cleaned = series.dropna()
    if cleaned.empty:
        st.warning(f"No available values for {pretty_feature_name(feature)}.")
        return 0

    unique_values = sorted(cleaned.unique().tolist())
    label = pretty_feature_name(feature)
    key = f"customer_{position}_{normalize_name(feature)}"

    if is_continuous_feature(feature, cleaned):
        minimum = float(cleaned.min())
        maximum = float(cleaned.max())
        default = float(cleaned.median())
        if minimum == maximum:
            return minimum
        if pd.api.types.is_integer_dtype(cleaned) or all(float(v).is_integer() for v in unique_values):
            return st.number_input(
                label,
                min_value=int(minimum),
                max_value=int(maximum),
                value=int(round(default)),
                step=1,
                key=key,
            )
        return st.number_input(
            label,
            min_value=minimum,
            max_value=maximum,
            value=default,
            key=key,
        )

    # Categorical or low-cardinality encoded fields.
    options = unique_values
    mapping = TELCO_LABELS.get(normalize_name(feature), {})
    display_labels = [friendly_value(feature, option) for option in options]
    selected = st.selectbox(
        label,
        options=options,
        format_func=lambda value: friendly_value(feature, value),
        key=key,
    )
    return selected


def run_prediction(input_values: dict):
    input_df = pd.DataFrame([[input_values[column] for column in features]], columns=features)
    # Keep the column order and numeric types exactly as saved in the model feature list.
    for column in features:
        input_df[column] = pd.to_numeric(input_df[column], errors="raise")

    predicted_class = model.predict(input_df)[0]
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not support probability predictions.")

    probabilities = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    positive_index = next(
        (i for i, value in enumerate(classes) if str(value).strip().lower() in {"1", "1.0", "yes", "true"}),
        1 if len(classes) == 2 else None,
    )
    if positive_index is None:
        raise ValueError("Could not identify the churn class (1) in the saved model.")

    risk = float(probabilities[positive_index]) * 100
    is_churn = str(predicted_class).strip().lower() in {"1", "1.0", "yes", "true"}
    return is_churn, risk


def render_prediction_result(result):
    if result is None:
        st.markdown('<div class="result-header">◉ &nbsp; Prediction Result</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="gauge-wrap"><div class="gauge" style="--risk-angle: 0deg;">'
            '<div class="gauge-inner"><div class="gauge-value">--</div><div class="gauge-label">Churn Risk</div></div></div></div>',
            unsafe_allow_html=True,
        )
        st.info("Complete the customer information and press Predict to see the result.")
        st.markdown('<div class="interpretation">💡 <b>Interpretation</b><br>Your prediction explanation will appear here.</div>', unsafe_allow_html=True)
        return

    is_churn, risk = result
    angle = max(0.0, min(100.0, risk)) * 3.6
    st.markdown('<div class="result-header">✅ &nbsp; Prediction Result</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="gauge-wrap"><div class="gauge" style="--risk-angle: {angle:.2f}deg;">'
        f'<div class="gauge-inner"><div class="gauge-value">{risk:.1f}%</div>'
        '<div class="gauge-label">Churn Risk</div></div></div></div>',
        unsafe_allow_html=True,
    )

    if is_churn:
        st.markdown('<div class="result-message high">⚠️ The customer is likely to leave the company.</div>', unsafe_allow_html=True)
        explanation = f"The model predicts churn for this customer, with an estimated churn probability of {risk:.1f}%."
    else:
        st.markdown('<div class="result-message">✅ The customer is likely to stay with the company.</div>', unsafe_allow_html=True)
        explanation = f"The model predicts that this customer will stay, with an estimated churn probability of {risk:.1f}%."

    st.markdown(
        f'<div class="interpretation">💡 <b>Interpretation</b><br>{explanation}</div>',
        unsafe_allow_html=True,
    )
    st.caption("The probability is a model estimate, not a guarantee of customer behavior.")


# 8. HOME / CUSTOMER PREDICTION PAGE
if page == "Home":
    page_header(
        'Customer Churn <span class="accent">Prediction</span>',
        "Use customer information to predict whether they will leave the company.",
    )

    info_col, result_col = st.columns([1.08, 0.92], gap="large")

    with info_col:
        with st.container(border=True):
            st.markdown('<div class="panel-heading">👤 &nbsp; Customer Information</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-note">Enter the customer details below, then run the prediction.</div>', unsafe_allow_html=True)
            input_values = {}
            with st.form("home_prediction_form"):
                field_columns = st.columns(2, gap="medium")
                for index, feature in enumerate(features):
                    # PaperlessBilling stays in the model input, but is hidden
                    # from the customer form as requested. Use the mode from
                    # the uploaded dataset so the model still receives all features.
                    if normalize_name(feature) == "paperlessbilling":
                        mode_values = df[feature].dropna().mode()
                        input_values[feature] = mode_values.iloc[0] if not mode_values.empty else 0
                        continue

                    with field_columns[index % 2]:
                        input_values[feature] = get_feature_input(feature, df[feature], index)
                st.markdown(" ")
                submitted = st.form_submit_button("⌕   Predict", width="stretch")

            if submitted:
                try:
                    st.session_state["latest_prediction"] = run_prediction(input_values)
                    st.session_state["latest_prediction_error"] = None
                except Exception as exc:
                    st.session_state["latest_prediction"] = None
                    st.session_state["latest_prediction_error"] = str(exc)

    with result_col:
        with st.container(border=True):
            render_prediction_result(st.session_state.get("latest_prediction"))
            if st.session_state.get("latest_prediction_error"):
                st.error(f"Prediction error: {st.session_state['latest_prediction_error']}")

    st.markdown('<div class="footer">♥ &nbsp; Customer Churn Prediction &nbsp; | &nbsp; Powered by Machine Learning</div>', unsafe_allow_html=True)


# 9. MODEL PERFORMANCE PAGE
elif page == "Model Performance":
    page_header("Model Performance", "Review the evaluation results of the trained machine-learning models.")

    performance = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
            "Accuracy": [80.55, 79.42, 80.41],
            "Precision": [65.72, 63.125, 66.7808],
            "Recall": [55.88, 54.01, 52.14],
            "F1 Score": [60.40, 58.21, 58.56],
        }
    )

    metric_cols = st.columns(3)
    metric_cols[0].metric("Best Accuracy", "80.55%")
    metric_cols[1].metric("Best F1 Score", "60.40%")
    metric_cols[2].metric("Selected Model", "Logistic Regression")

    st.markdown("### Model Comparison")
    display_performance = performance.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        display_performance[col] = display_performance[col].map(lambda x: "Not recorded" if pd.isna(x) else f"{x:.2f}%")
    st.dataframe(display_performance, width="stretch", hide_index=True)

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown("### Accuracy Comparison")
        st.bar_chart(performance.set_index("Model")[["Accuracy"]], y_label="Score (%)")
    with chart_right:
        st.markdown("### F1 Score Comparison")
        st.bar_chart(performance.set_index("Model")[["F1 Score"]], y_label="Score (%)")

    st.success("Logistic Regression was selected as the final model because it achieved the highest F1 Score among the compared models.")
    st.caption("Decision Tree and Random Forest Precision values are calculated from their reported Recall and F1 Score using the F1 relationship, because Precision was not printed directly for the tuned models in the notebook.")


# 10. DATASET EXPLORER PAGE
elif page == "Dataset Explorer":
    page_header("Dataset Explorer", "Search, filter and inspect the uploaded customer dataset.")

    total = len(df)
    churn_count = int((pd.to_numeric(df["Churn"], errors="coerce") == 1).sum())
    retained_count = int((pd.to_numeric(df["Churn"], errors="coerce") == 0).sum())
    churn_rate = (churn_count / total * 100) if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total:,}")
    c2.metric("Churned", f"{churn_count:,}")
    c3.metric("Retained", f"{retained_count:,}")
    c4.metric("Churn Rate", f"{churn_rate:.2f}%")

    f1, f2 = st.columns([1.25, 1])
    with f1:
        search_text = st.text_input("Search records", placeholder="Type a value to search...")
    with f2:
        status_filter = st.selectbox("Customer status", ["All customers", "Churned", "Retained"])

    filtered = df.copy()
    if status_filter == "Churned":
        filtered = filtered[pd.to_numeric(filtered["Churn"], errors="coerce") == 1]
    elif status_filter == "Retained":
        filtered = filtered[pd.to_numeric(filtered["Churn"], errors="coerce") == 0]
    if search_text.strip():
        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(re.escape(search_text.strip()), case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} records")
    st.dataframe(filtered, width="stretch", height=430)
    st.download_button(
        "⬇ Download filtered dataset",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_customer_churn.csv",
        mime="text/csv",
        width="stretch",
    )


# 11. ABOUT + PROJECT INFO
elif page == "About":
    page_header("About the Project", "A machine-learning application for understanding customer churn.")
    st.markdown(
        """
        <div class="panel">
            <div class="panel-heading">📘 What is Customer Churn?</div>
            Customer churn describes customers who stop using a company's service. This dashboard uses customer information
            and a trained classification model to estimate the probability that a customer will leave.
            <br><br>
            <div class="panel-heading">🎯 Project Goal</div>
            Turn the trained model into an interactive interface where users can explore customer data and test predictions.
        </div>
        """,
        unsafe_allow_html=True,
    )

elif page == "Project Info":
    page_header("Project Information", "Tools and components used to build the Customer Churn Prediction application.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="panel"><div class="panel-heading">🧠 Machine Learning</div><p>Final model: Logistic Regression</p><p>Task: Binary classification</p><p>Target: Churn (0 = Retained, 1 = Churned)</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><div class="panel-heading">🛠️ Technology Stack</div><p>Python</p><p>pandas & NumPy</p><p>scikit-learn</p><p>Streamlit</p><p>Joblib</p></div>', unsafe_allow_html=True)
    st.markdown("### Uploaded dataset status")
    st.success(f"{uploaded_file.name} loaded successfully — {len(df):,} rows and {len(df.columns)} columns.")
    st.caption(f"The model expects {len(features)} encoded input features.")



# 12. FOOTER

st.markdown('<div class="footer">Customer Churn Prediction &nbsp; | &nbsp; Powered by Machine Learning</div>', unsafe_allow_html=True)
