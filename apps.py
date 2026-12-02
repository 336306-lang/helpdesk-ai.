from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# -----------------------------
# App configuration
# -----------------------------
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("HelpDesk AI")

st.write(
    "HelpDesk AI is a beginner-friendly AI application that automatically "
    "classifies fictional support requests into Technology, Billing, "
    "or Account Access."
)


# -----------------------------
# Load the existing dataset
# -----------------------------
DATA_FILE = Path(__file__).parent / "tickets.csv"

if not DATA_FILE.exists():
    st.error(
        "The tickets.csv file was not found. "
        "Place tickets.csv in the same folder as app.py."
    )
    st.stop()

try:
    csv_contents = DATA_FILE.read_text(encoding="utf-8")
    df = pd.read_csv(DATA_FILE)
except Exception:
    st.error(
        "We couldn't read tickets.csv. Please check that the file "
        "is a valid CSV file."
    )
    st.stop()


# -----------------------------
# Validate the dataset
# -----------------------------
expected_categories = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

required_columns = {"request", "category"}

if not required_columns.issubset(df.columns):
    st.error(
        "Invalid dataset: tickets.csv must contain the columns "
        "'request' and 'category'."
    )
    st.stop()

if df[["request", "category"]].isna().any().any():
    st.error(
        "Invalid dataset: requests and categories cannot be missing."
    )
    st.stop()

if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):
    st.error(
        "Invalid dataset: requests and categories cannot be blank."
    )
    st.stop()

category_counts = df["category"].value_counts().to_dict()

if len(df) != 90 or category_counts != expected_categories:
    st.error(
        "Invalid dataset: we need exactly 90 requests, with "
        "30 Technology, 30 Billing, and 30 Account Access requests."
    )
    st.stop()


# -----------------------------
# Train and evaluate the model
# -----------------------------
@st.cache_resource
def train_and_evaluate(csv_contents):
    data = pd.read_csv(
        pd.io.common.StringIO(csv_contents)
    )

    X = data["request"]
    y = data["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_and_evaluate(csv_contents)


# -----------------------------
# Dataset information
# -----------------------------
st.subheader("Dataset Overview")

st.write("Your fictional training dataset contains 90 requests.")

st.table(
    pd.DataFrame({
        "Category": list(expected_categories.keys()),
        "Requests": list(expected_categories.values())
    })
)

st.subheader("Model Evaluation")

col1, col2 = st.columns(2)

with col1:
    st.metric("Test Accuracy", f"{accuracy:.1%}")

with col2:
    st.metric("Test Examples", test_examples)

st.caption(
    "Accuracy measures how many fictional test examples the model "
    "classified correctly. It does not measure confidence in an "
    "individual prediction."
)


# -----------------------------
# Request classification
# -----------------------------
st.subheader("Classify a Support Request")

request_text = st.text_area(
    "Enter a support request:",
    height=180,
    placeholder="Example: My computer keeps freezing when I open programs."
)

if st.button("Classify Request", type="primary", use_container_width=True):

    if not request_text.strip():
        st.warning("Please enter a support request before classifying.")

    else:
        prediction = model.predict([request_text.strip()])[0]

        st.subheader("Predicted Category")

        st.success(prediction)


# -----------------------------
# Examples
# -----------------------------
st.subheader("Example Requests")

st.markdown("""
- **Technology:** My laptop keeps crashing when I open applications.
- **Billing:** I was charged twice for the same subscription.
- **Account Access:** I forgot my password and cannot sign in.
""")


# -----------------------------
# How it works
# -----------------------------
st.subheader("How It Works")

st.markdown("""
1. **Training data:** The app loads the 90 fictional support requests
   from `tickets.csv`.

2. **Data splitting:** The dataset is divided into 80% training data
   and 20% testing data. Stratification keeps the categories balanced.

3. **TF-IDF:** The model converts text into numerical features based
   on the words used in the requests.

4. **Machine learning:** Logistic Regression learns patterns from the
   training requests and their categories.

5. **Prediction:** When you enter a new request, the trained model
   predicts Technology, Billing, or Account Access.

6. **Evaluation:** Test accuracy measures performance on fictional
   test data that was not used during training.
""")


# -----------------------------
# Classroom disclaimer
# -----------------------------
st.info(
    "Classroom prototype trained on fictional examples. Predictions may be "
    "incorrect. Unrelated requests may still receive a category."
)