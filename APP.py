import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(page_title="Home Loan Prediction", page_icon="🏠", layout="wide")

st.title("🏠 Home Loan Prediction System")
st.write("Enter your details below to check your home loan approval prediction.")
st.divider()

@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/madihaaarif/Home-Loan-prediction/cd10d4db40531445c69b403cd453c37000d4a472/Loan_Home_pred.csv"
    df = pd.read_csv(url)
    df["Dependents"] = df["Dependents"].replace("3+", "4")
    df["Dependents"] = pd.to_numeric(df["Dependents"].astype(str).str.strip(), errors="coerce")
    return df

@st.cache_resource
def train_models(df):
    # Adjust target extraction depending on whether 'target' exists in your CSV
    if "target" in df.columns:
        X = df.drop(columns=[c for c in ["Loan_ID", "Loan_Status", "target"] if c in df.columns])
        y = df["target"]
    else:
        df = df.dropna(subset=["Loan_Status"])
        X = df.drop(columns=[c for c in ["Loan_ID", "Loan_Status"] if c in df.columns])
        y = df["Loan_Status"].map({"Y": 1, "N": 0})

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])

    specs = {
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }

    trained = {}
    metrics_rows = []
    for name, estimator in specs.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        trained[name] = pipe
        metrics_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds), 4),
            "Recall": round(recall_score(y_test, preds), 4),
            "F1 Score": round(f1_score(y_test, preds), 4),
        })

    return trained, pd.DataFrame(metrics_rows), X

df = load_data()
trained_models, metrics_df, X_features = train_models(df)

st.subheader("1. Model Comparison (Test Set)")
st.dataframe(metrics_df, use_container_width=True)

st.subheader("2. Predict Loan Status for a Customer")
selected_model = st.selectbox("Choose Algorithm", list(trained_models.keys()))

col1, col2, col3 = st.columns(3)
with col1:
    dependents = st.slider("Dependents", 0, 4, 0)
    applicant_income = st.number_input("Applicant Income ($)", min_value=0.0, max_value=100000.0, value=5000.0)
    coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0.0, max_value=100000.0, value=0.0)
    loan_amount = st.number_input("Loan Amount (in thousands $)", min_value=0.0, max_value=700.0, value=120.0)

with col2:
    loan_amount_term = st.number_input("Loan Amount Term (Months)", min_value=1.0, max_value=480.0, value=360.0)
    gender = st.selectbox("Gender", sorted(df["Gender"].dropna().unique()))
    education = st.selectbox("Education", sorted(df["Education"].dropna().unique()))
    if "PaymentMethod" in df.columns:
        payment = st.selectbox("Payment Method", sorted(df["PaymentMethod"].dropna().unique()))

with col3:
    married = st.selectbox("Married", ["Yes", "No"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    property_area = st.selectbox("Property Area", sorted(df["Property_Area"].dropna().unique()))
    credit_history = st.selectbox("Credit History (1 = Good, 0 = Bad)", [1, 0])

st.divider()

input_row = X_features.iloc[[0]].copy()
input_row["Gender"] = gender
input_row["Married"] = married
input_row["Dependents"] = dependents
input_row["Education"] = education
input_row["Self_Employed"] = self_employed
input_row["ApplicantIncome"] = applicant_income
input_row["CoapplicantIncome"] = coapplicant_income
input_row["LoanAmount"] = loan_amount
input_row["Loan_Amount_Term"] = loan_amount_term
input_row["Credit_History"] = credit_history
input_row["Property_Area"] = property_area

if "PaymentMethod" in input_row.columns:
    input_row["PaymentMethod"] = payment

if st.button("Predict Loan Status"):
    model = trained_models[selected_model]
    pred = model.predict(input_row)[0]
    label = "Yes (Congratulations! Loan Approved.)" if pred == 1 else "No (Sorry! Loan Rejected.)"
    st.success(f"**Prediction ({selected_model}):** {label}")
    if hasattr(model.named_steps["clf"], "predict_proba"):
        prob = model.predict_proba(input_row)[0][1]
        st.info(f"Estimated Loan Approval Probability: **{prob:.1%}**")