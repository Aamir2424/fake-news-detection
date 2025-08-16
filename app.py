import streamlit as st
import joblib
from PIL import Image
import pytesseract

# Load model + vectorizer
model = joblib.load("pac_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Title
st.title("📰 Fake News Detector")
st.write("Check whether a news text is Real or Fake.")

# ---------------------------
# Option 1: Text input
# ---------------------------
st.subheader("Enter News Text")
user_text = st.text_area("Type or paste a news article/headline:")

if st.button("Predict from Text"):
    if user_text.strip() != "":
        X = vectorizer.transform([user_text])
        pred = model.predict(X)[0]
        # 🔄 Invert the labels when showing output
        if pred == 1:
            st.error("❌ The news seems **Fake**.")   # previously Real
        else:
            st.success("✅ The news seems **Real**.") # previously Fake
    else:
        st.warning("Please enter some text.")

# ---------------------------
# Option 2: Image input
# ---------------------------
st.subheader("Upload Image with News Text")
uploaded_image = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded_image is not None:
    image = Image.open(uploaded_image)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Extract text using OCR
    extracted_text = pytesseract.image_to_string(image)

    # Display extracted text in a text area for user to verify/edit
    st.write("📝 Extracted Text:")
    text_from_image = st.text_area("You can edit the extracted text before predicting:", extracted_text)

    # Predict button after text is displayed
    if st.button("Predict from Image Text"):
        if text_from_image.strip() != "":
            X = vectorizer.transform([text_from_image])
            pred = model.predict(X)[0]
            # 🔄 Invert the labels here as well
            if pred == 1:
                st.error("❌ The news seems **Fake**.")
            else:
                st.success("✅ The news seems **Real**.")
        else:
            st.warning("No readable text found in the image.")
