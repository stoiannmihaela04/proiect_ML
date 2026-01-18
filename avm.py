# ======================= IMPORTS =======================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy.stats import pearsonr
import warnings

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)

warnings.filterwarnings("ignore")

# ======================= PAGE CONFIG =======================
st.set_page_config(page_title="EDA + ML Streamlit", layout="wide")

# ======================= SIDEBAR =======================
with st.sidebar:
    st.title("Navigation")
    page = st.radio("Menu", [
        "Load & Filter Data",
        "Dataset Overview",
        "Numeric Analysis",
        "Categorical Analysis",
        "Correlation & Outliers",
        "ML Training & Evaluation"
    ])

# ======================= LOAD DATA =======================
if page == "Load & Filter Data":
    st.title("Load & Filter Data")
    file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

    if file:
        df = pd.read_csv(file) if file.name.endswith("csv") else pd.read_excel(file)
        st.session_state.df = df
        st.success("Dataset loaded")
        st.dataframe(df.head(), use_container_width=True)

# ======================= ML MODULE =======================
if page == "ML Training & Evaluation" and "df" in st.session_state:
    df = st.session_state.df.copy()
    st.title("ML Training & Evaluation")

    # ---------- 1. PROBLEM SETUP ----------
    st.header("1. Problem Setup")
    target = st.selectbox("Select target column", df.columns)

    X = df.drop(columns=[target])
    y = df[target]

    if y.dtype == "object" or y.nunique() <= 10:
        problem_type = "classification"
    else:
        problem_type = "regression"

    st.info(f"Detected problem type: **{problem_type.upper()}**")

    # ---------- FEATURES ----------
    features = st.multiselect("Select features", X.columns.tolist(), default=X.columns.tolist())
    X = X[features]

    # ---------- 2. PREPROCESSING ----------
    st.header("2. Preprocessing")

    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    impute_strategy = st.selectbox("Numeric imputation", ["mean", "median", "most_frequent"])
    scaler_option = st.selectbox("Scaling", ["None", "StandardScaler", "MinMaxScaler"])

    scaler = "passthrough"
    if scaler_option == "StandardScaler":
        scaler = StandardScaler()
    elif scaler_option == "MinMaxScaler":
        scaler = MinMaxScaler()

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy=impute_strategy)),
        ("scaler", scaler)
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols)
    ])

    # ---------- FEATURE SELECTION ----------
    use_fs = st.checkbox("Use SelectKBest")
    if use_fs:
        k = st.slider("Number of features (k)", 2, min(20, len(features)), 5)
        score_func = f_classif if problem_type == "classification" else f_regression
        fs = SelectKBest(score_func=score_func, k=k)

    # ---------- 3. TRAIN / TEST SPLIT ----------
    st.header("3. Train/Test Split")
    test_size = st.slider("Test size", 0.1, 0.4, 0.2)
    random_state = st.number_input("Random state", 0, 9999, 42)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # ---------- 4. MODELS ----------
    st.header("4. Models")
    models = {}

    if problem_type == "classification":
        if st.checkbox("Logistic Regression"):
            models["Logistic Regression"] = LogisticRegression(max_iter=1000)

        if st.checkbox("Random Forest Classifier"):
            n = st.slider("RF n_estimators", 50, 300, 100)
            models["Random Forest"] = RandomForestClassifier(
                n_estimators=n, random_state=random_state
            )

        if st.checkbox("SVM (SVC)"):
            c = st.slider("SVM C", 0.1, 10.0, 1.0)
            models["SVM"] = SVC(C=c, probability=True)

    else:
        if st.checkbox("Linear Regression"):
            models["Linear Regression"] = LinearRegression()

        if st.checkbox("Random Forest Regressor"):
            n = st.slider("RF n_estimators", 50, 300, 100)
            models["Random Forest"] = RandomForestRegressor(
                n_estimators=n, random_state=random_state
            )

        if st.checkbox("SVR"):
            c = st.slider("SVR C", 0.1, 10.0, 1.0)
            models["SVR"] = SVR(C=c)

    # ---------- 5. TRAIN & EVALUATION ----------
    if st.button("Train Models"):
        results = []

        for name, model in models.items():
            steps = [("preprocessing", preprocessor)]

            if use_fs:
                steps.append(("feature_selection", fs))

            steps.append(("model", model))

            pipeline = Pipeline(steps)
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)

            if problem_type == "classification":
                acc = accuracy_score(y_test, preds)
                prec = precision_score(y_test, preds, average="weighted", zero_division=0)
                rec = recall_score(y_test, preds, average="weighted", zero_division=0)
                f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

                results.append({
                    "Model": name,
                    "Accuracy": round(acc, 3),
                    "Precision": round(prec, 3),
                    "Recall": round(rec, 3),
                    "F1": round(f1, 3)
                })

            else:
                mae = mean_absolute_error(y_test, preds)
                mse = mean_squared_error(y_test, preds)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_test, preds)

                results.append({
                    "Model": name,
                    "MAE": round(mae, 3),
                    "RMSE": round(rmse, 3),
                    "R2": round(r2, 3)
                })

        results_df = pd.DataFrame(results)
        st.subheader("Model Comparison")
        st.dataframe(results_df, use_container_width=True)

        metric = "R2" if problem_type == "regression" else "F1"
        best_model = results_df.sort_values(metric, ascending=False).iloc[0]

        st.success(f"🏆 Best model: **{best_model['Model']}** ({metric} = {best_model[metric]})")
