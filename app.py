import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Stroke Disease Prediction",
    layout="wide"
)

st.title("Stroke Disease Prediction System")

st.warning("Educational prototype only. Not for clinical diagnosis.")

# Load models
models = {
    "Logistic Regression": joblib.load("logistic_model.pkl"),
    "SVM": joblib.load("svm_model.pkl"),
    "Naive Bayes": joblib.load("naivebyes_model.pkl"),
    "Decision Tree": joblib.load("decisiontree_model.pkl")
}

features = joblib.load("feature.pkl")
results = pd.read_csv("results.csv")

# Sidebar
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Model Comparison", "Prediction"]
)

if page == "Home":

    st.header("Project Overview")

    st.write("Stroke disease classification using machine learning.")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Models", 4)
    c2.metric("Total Features", len(features))
    c3.metric("Highest ROC AUC", 
              round(results["ROC AUC"].max(), 4))

elif page == "Model Comparison":

    st.header("Algorithm Comparison")

    st.dataframe(results)

elif page == "Prediction":

    st.header("Model Prediction")

    selected_model = st.selectbox(
        "Select Algorithm",
        list(models.keys())
    )

    model = models[selected_model]

    st.info("Enter preprocessed feature values only.")

    input_data = {}

    with st.form("prediction_form"):

        cols = st.columns(3)

        for i, feature in enumerate(features):

            with cols[i % 3]:

                input_data[feature] = st.number_input(
                    feature,
                    value=0.0
                )

        submitted = st.form_submit_button("Predict")

    if submitted:

        patient = pd.DataFrame(
            [input_data],
            columns=features
        )

        prediction = model.predict(patient)[0]

        st.write("Selected Model:", selected_model)

        st.write("Predicted Class:", prediction)