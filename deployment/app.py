import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import io
import os
from src.utilities import get_grad_cam_heatmap, save_and_display_gradcam # Assuming utilities.py is copied or accessible

# Configuration
MODEL_PATH = 'models/plant_disease_resnet50.h5'
CLASS_NAMES_PATH = 'models/class_names.txt'
IMAGE_SIZE = (224, 224)
LAST_CONV_LAYER_NAME = 'conv5_block3_out' # Default for Keras ResNet50

@st.cache_resource
def load_resources():
    """Loads the model and class names once for efficiency."""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH, 'r') as f:
            class_names = [line.strip() for line in f]
        return model, class_names
    except Exception as e:
        st.error(f"Error loading model or classes: {e}. Check {MODEL_PATH} and {CLASS_NAMES_PATH}.")
        return None, None

model, class_names = load_resources()

def preprocess_image(image):
    """Resizes and normalizes the input image for the model."""
    img_resized = image.resize(IMAGE_SIZE)
    img_array = np.array(img_resized)
    img_normalized = img_array / 255.0
    return np.expand_dims(img_normalized, axis=0), img_array # Returns (1, 224, 224, 3)

st.set_page_config(page_title="Plant Disease Detector", layout="wide")
st.title("🌱 AI Plant Disease Detection System")
st.write("Upload a leaf image to instantly diagnose the disease using a fine-tuned ResNet50 model.")

if model and class_names:
    uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Save uploaded image temporarily for Grad-CAM
        temp_img_path = "temp_uploaded_leaf.jpg"
        image = Image.open(uploaded_file).convert('RGB')
        image.save(temp_img_path)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Uploaded Image")
            st.image(image, caption='Original Leaf Image', use_column_width=True)

        if st.button('Diagnose and Explain'):
            img_input, original_img_array = preprocess_image(image)

            # 1. Prediction
            with st.spinner('Analyzing the leaf...'):
                predictions = model.predict(img_input)[0]
                predicted_class_index = np.argmax(predictions)
                confidence = predictions[predicted_class_index]
                predicted_disease = class_names[predicted_class_index]
            
            # 2. Grad-CAM Visualization
            heatmap = get_grad_cam_heatmap(img_input, model, LAST_CONV_LAYER_NAME, predicted_class_index)
            grad_cam_img = save_and_display_gradcam(temp_img_path, heatmap)

            with col2:
                st.subheader("Diagnosis Result")
                st.success(f"**Predicted Disease:** {predicted_disease}")
                st.info(f"**Confidence:** {confidence*100:.2f}%")
                
                st.subheader("Model Explanation (Grad-CAM)")
                st.image(grad_cam_img, caption="Heatmap showing the region of interest for the prediction.", use_column_width=True)
                st.caption("The warmer (red/yellow) regions contributed most to the model's decision.")

        # Clean up temporary file
        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)