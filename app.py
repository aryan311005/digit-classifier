import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="Handwritten Digit Classifier", page_icon="🔢", layout="centered")
st.title("🔢 Handwritten Digit Classifier")
st.markdown("**Upload a digit and watch AI predict it!**")
st.markdown("---")

@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model('mnist_cnn_model.h5')
        return model
    except FileNotFoundError:
        st.error("❌ Model file not found!")
        return None

model = load_model()

if model is not None:
    uploaded_file = st.file_uploader("Upload an image of a digit:", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        original_image = Image.open(uploaded_file)
        st.image(original_image.resize((200, 200)), caption="Your image")
        
        image_gray = original_image.convert('L').resize((28, 28))
        image_array = np.array(image_gray, dtype=np.float32) / 255.0
        image_array = 1 - image_array
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Your Digit")
            st.image(image_gray)
        
        with col2:
            st.subheader("Prediction")
            
            img_reshaped = image_array.reshape(1, 28, 28, 1).astype(np.float32)
            prediction = model.predict(img_reshaped, verbose=0)[0]
            predicted_digit = np.argmax(prediction)
            confidence = prediction[predicted_digit] * 100
            
            st.metric("Predicted Digit", predicted_digit)
            st.metric("Confidence", f"{confidence:.2f}%")
            
            fig, ax = plt.subplots()
            digits = list(range(10))
            scores = [prediction[i] * 100 for i in range(10)]
            colors = ['#1f77b4' if i == predicted_digit else '#d3d3d3' for i in digits]
            ax.bar(digits, scores, color=colors)
            ax.set_xlabel('Digit')
            ax.set_ylabel('Confidence (%)')
            ax.set_title('Confidence Scores')
            ax.set_ylim(0, 105)
            st.pyplot(fig)
    else:
        st.info("👆 Upload an image to get started!")

st.markdown("---")
st.markdown("""
### 📚 About This Model
- **Dataset**: MNIST (60,000 training images)
- **Architecture**: CNN with 3 convolutional layers
- **Test Accuracy**: 99.56%
""")