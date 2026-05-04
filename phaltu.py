import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import os
from PIL import Image

# --- Model Loading ---
@st.cache_resource
def load_model():
    # Ensure this path is correct for your local machine
    model_path = r"C:/Users/Aayush Rathore/Desktop/project/Plant disease dection/CNN_plantdiseases_model.keras"
    return tf.keras.models.load_model(model_path)

# --- Image Preprocessing for Prediction ---
def preprocess_image(image_path):
    H, W, C = 224, 224, 3
    img = cv2.imread(image_path)
    img = cv2.resize(img, (H, W))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0  # Rescaling
    return img.reshape(1, H, W, C)

# --- Prediction Logic ---
def model_predict(image_path, model):
    img = preprocess_image(image_path)
    predictions = model.predict(img)
    top_index = np.argmax(predictions[0])  # Best prediction index
    confidence = predictions[0][top_index]
    return top_index, confidence

# --- Severity Analysis & Visualization ---
def calculate_infected_area_and_highlight(image_path):
    img_bgr = cv2.imread(image_path)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    
    # Range for "infected" color (Brown/Yellowish spots typical of disease)
    lower_brown = np.array([10, 50, 50])   
    upper_brown = np.array([35, 255, 255]) 
    
    mask = cv2.inRange(hsv, lower_brown, upper_brown)
    highlighted_img_bgr = img_bgr.copy()
    
    # Highlight infected areas in Magenta [BGR: 255, 0, 255]
    highlighted_img_bgr[mask > 0] = [255, 0, 255]
    highlighted_img_rgb = cv2.cvtColor(highlighted_img_bgr, cv2.COLOR_BGR2RGB)
    
    infected_pixels = np.count_nonzero(mask)
    total_pixels = mask.size
    percentage = (infected_pixels / total_pixels) * 100
    
    return percentage, highlighted_img_rgb

# --- Configuration ---
CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
    'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 
    'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

DISEASE_LINKS = {name: f"https://www.google.com/search?q={name.replace('___', '+').replace('_', '+')}+treatment" for name in CLASS_NAMES}

# --- Sidebar UI ---
st.sidebar.title("🌱 Plant Care AI")
app_mode = st.sidebar.radio("📋 Navigation", ["🏠 Home", "🔍 Disease Recognition"])

# --- Styling ---
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(to right, #1e4d2b, #4a7c59);
    color: white;
}
.main-title { font-size: 40px; font-weight: bold; text-align: center; color: white; }
</style>
""", unsafe_allow_html=True)

# --- Home Page ---
if app_mode == "🏠 Home":
    st.markdown("<h1 class='main-title'>🌿 Plant Disease Detection System</h1>", unsafe_allow_html=True)
    st.image("https://miro.medium.com/max/2524/1*u5W3EjhWr1-zUFxTB4mWaQ.png", use_column_width=True)
    st.write("### Instructions\n1. Go to the **Disease Recognition** page.\n2. Upload a high-quality photo of a leaf.\n3. The AI will identify the disease and calculate the infection severity.")

# --- Recognition Page ---
elif app_mode == "🔍 Disease Recognition":
    st.header("🔍 Leaf Analysis & Severity Check")
    test_image = st.file_uploader("📁 Upload Leaf Image:", type=["jpg", "jpeg", "png"])
    
    if test_image:
        st.image(test_image, caption="Uploaded Image", use_column_width=True)
        save_path = os.path.join(os.getcwd(), test_image.name)
        with open(save_path, "wb") as f:
            f.write(test_image.getbuffer())

        if st.button("🚀 Run Diagnosis"):
            model = load_model()
            with st.spinner("Processing image..."):
                # 1. Identification
                top_index, confidence = model_predict(save_path, model)
                detected_disease = CLASS_NAMES[top_index]
                disease_url = DISEASE_LINKS[detected_disease]

                # 2. Severity Calculation
                percent_infected, highlighted_img = calculate_infected_area_and_highlight(save_path)

            # --- Results Display ---
            st.success(f"Detected Condition: **{detected_disease}**")
            st.markdown(f"🔗 [Click here for {detected_disease} Treatment Guide]({disease_url})")
            
            st.write("---")
            st.subheader("🍂 Infection Severity Analysis")
            
            # --- CUSTOM SEVERITY LOGIC ---
            if percent_infected < 20:
                severity_level = "LOW"
                severity_color = "#90EE90"  # Light Green
                st.info("**Recommendation:** Minimal infection. Routine monitoring is sufficient.")
            elif 20 <= percent_infected <= 60:
                severity_level = "MEDIUM"
                severity_color = "#FFD700"  # Gold
                st.warning("**Recommendation:** Significant infection. Consider localized treatment immediately.")
            else:
                severity_level = "HIGH"
                severity_color = "#FF4500"  # OrangeRed
                st.error("**Recommendation:** Critical! The disease has spread across most of the leaf.")

            # Severity UI Elements
            st.progress(min(int(percent_infected), 100)) 
            st.write(f"Affected Surface Area: **{percent_infected:.2f}%**")
            st.markdown(f"Status: <span style='color:{severity_color}; font-weight:bold; font-size:24px;'>{severity_level}</span>", unsafe_allow_html=True)
            
            # Visualization
            st.image(highlighted_img, caption="Infected Areas Identified (Magenta)", use_column_width=True)
            
            with st.expander("Technical AI Details"):
                st.write(f"Identification Confidence: {confidence:.2%}")
                st.write(f"Model Architecture: MobileNetV2 Backbone")

            # Cleanup
            if os.path.exists(save_path):
                os.remove(save_path)