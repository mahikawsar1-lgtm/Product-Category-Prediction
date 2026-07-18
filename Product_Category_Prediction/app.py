import streamlit as st
import joblib

# Load saved files
model = joblib.load("product_model.pkl")
tfidf = joblib.load("tfidf.pkl")
encoder = joblib.load("encoder.pkl")

# Page Title
st.set_page_config(page_title="Product Category Prediction")

st.title("🛍️ Product Category Prediction")
st.write("Enter a product description and predict its category.")

# User Input
product = st.text_area("Product Description")

# Prediction
if st.button("Predict Category"):

    if product.strip() == "":
        st.warning("Please enter a product description.")
    else:
        vector = tfidf.transform([product])

        prediction = model.predict(vector)

        category = encoder.inverse_transform(prediction)

        st.success(f"Predicted Category: **{category[0]}**")