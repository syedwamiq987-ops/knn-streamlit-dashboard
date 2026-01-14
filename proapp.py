# ================= IMPORT LIBRARIES =================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score


# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="📊 KNN Interactive ML Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 KNN Interactive Preprocessing & Modeling Dashboard")
st.markdown("""
This dashboard allows you to **upload a dataset**, perform **automatic preprocessing**,  
and **compare KNN performance with and without scaling**.
""")


# ================= SIDEBAR =================
st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "📁 Upload CSV or Excel File",
    type=["csv", "xlsx", "xls"]
)

if not uploaded_file:
    st.info("👈 Upload a dataset to get started.")
    st.stop()


# ================= DATA LOADING =================
@st.cache_data
def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    return pd.read_excel(file)


df = load_data(uploaded_file)


# ================= DATA OVERVIEW =================
st.subheader("🔍 Dataset Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Missing Values", df.isnull().sum().sum())

with st.expander("Preview Dataset"):
    st.dataframe(df.head(10))
    st.write("Data Types")
    st.write(df.dtypes)


# ================= TARGET SELECTION =================
st.sidebar.subheader("🎯 Target & Model")

target_column = st.sidebar.selectbox(
    "Select Target Column",
    df.columns
)

# Auto-suggest model type
if df[target_column].nunique() <= 10:
    suggested_type = "Classification"
else:
    suggested_type = "Regression"

model_type = st.sidebar.radio(
    "Model Type",
    ["Classification", "Regression"],
    index=0 if suggested_type == "Classification" else 1
)

k_value = st.sidebar.slider("Number of Neighbors (K)", 1, 30, 5)
distance_metric = st.sidebar.selectbox(
    "Distance Metric",
    ["minkowski", "euclidean", "manhattan"]
)
weights = st.sidebar.radio("Neighbor Weights", ["uniform", "distance"])


# ================= RAW DATA ANALYSIS =================
with st.expander("📌 Raw Data Analysis", expanded=True):

    st.subheader("Missing Values Heatmap")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(df.isnull(), cbar=False, cmap="viridis", ax=ax)
    st.pyplot(fig)

    num_cols = df.select_dtypes(include=np.number).columns
    if len(num_cols) > 0:
        st.subheader("Numerical Feature Distributions")
        df[num_cols].hist(figsize=(10, 6), bins=20)
        st.pyplot(plt)


# ================= PREPROCESSING =================
with st.expander("🛠️ Data Preprocessing", expanded=True):

    df_clean = df.copy()

    # Handle categorical columns
    cat_cols = df_clean.select_dtypes(include="object").columns
    encoder = LabelEncoder()

    for col in cat_cols:
        df_clean[col] = df_clean[col].astype(str).str.lower().str.strip()
        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        df_clean[col] = encoder.fit_transform(df_clean[col])

    # Handle numerical columns
    for col in df_clean.select_dtypes(include=np.number).columns:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

    X = df_clean.drop(target_column, axis=1)
    y = df_clean[target_column]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Scaling (correct way: train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    st.success("✅ Preprocessing completed successfully")


# ================= MODELING =================
with st.expander("⚖️ KNN Modeling & Evaluation", expanded=True):

    if model_type == "Classification":
        model_raw = KNeighborsClassifier(
            n_neighbors=k_value, metric=distance_metric, weights=weights
        )
        model_scaled = KNeighborsClassifier(
            n_neighbors=k_value, metric=distance_metric, weights=weights
        )
    else:
        model_raw = KNeighborsRegressor(
            n_neighbors=k_value, metric=distance_metric, weights=weights
        )
        model_scaled = KNeighborsRegressor(
            n_neighbors=k_value, metric=distance_metric, weights=weights
        )

    model_raw.fit(X_train, y_train)
    model_scaled.fit(X_train_scaled, y_train)

    y_pred_raw = model_raw.predict(X_test)
    y_pred_scaled = model_scaled.predict(X_test_scaled)

    col1, col2 = st.columns(2)

    if model_type == "Classification":
        col1.metric("Accuracy (No Scaling)", accuracy_score(y_test, y_pred_raw))
        col2.metric("Accuracy (Scaled)", accuracy_score(y_test, y_pred_scaled))

        st.subheader("Confusion Matrix (Scaled)")
        cm = confusion_matrix(y_test, y_pred_scaled)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        st.pyplot(fig)

    else:
        col1.metric("R² (No Scaling)", r2_score(y_test, y_pred_raw))
        col2.metric("R² (Scaled)", r2_score(y_test, y_pred_scaled))


# ================= K OPTIMIZATION =================
with st.expander("📈 Optimal K Analysis", expanded=True):

    scores = []
    k_range = range(1, 31)

    for k in k_range:
        if model_type == "Classification":
            knn = KNeighborsClassifier(n_neighbors=k)
            score = cross_val_score(knn, X_train_scaled, y_train, cv=5).mean()
        else:
            knn = KNeighborsRegressor(n_neighbors=k)
            score = cross_val_score(knn, X_train_scaled, y_train, cv=5, scoring="r2").mean()
        scores.append(score)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(x=list(k_range), y=scores, marker="o", ax=ax)
    ax.set_xlabel("K")
    ax.set_ylabel("Cross-Validated Score")
    ax.set_title("K vs Model Performance")
    st.pyplot(fig)


# ================= FEATURE INSIGHTS =================
with st.expander("💡 Feature Insights", expanded=True):

    var_df = pd.DataFrame({
        "Feature": X.columns,
        "Variance": X.var()
    }).sort_values(by="Variance", ascending=False)

    st.dataframe(var_df)

    st.info(
        "📌 Features with higher variance have more influence on distance-based models like KNN. "
        "Scaling ensures fairness."
    )


# ================= SUMMARY =================
with st.expander("📝 Final Summary", expanded=True):
    st.markdown("""
    ### ✔️ Key Takeaways
    - Proper **preprocessing is essential** for KNN
    - **Scaling dramatically improves performance**
    - Cross-validation helps choose the **best K**
    - This dashboard is suitable for **real ML workflows**
    """)

    st.success("🎉 Professional KNN Dashboard Ready!")
