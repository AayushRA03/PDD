# 🌱 Plant Disease Detection & Severity Analysis

An AI-powered web application that detects plant diseases from leaf images and analyzes the severity of infection using Deep Learning and Computer Vision.

---

## 🚀 Features

- 🔍 **Disease Detection** using CNN (MobileNetV2 backbone)
- 📊 **Infection Severity Analysis** (Low / Medium / High)
- 🎯 **Confidence Score** for predictions
- 🖼️ **Highlighted Infected Regions** using image processing
- 🌐 **Treatment Suggestions** via automated search links
- 💻 Interactive UI built with Streamlit

---

## 🧠 Model Details

- Architecture: MobileNetV2-based CNN
- Input Size: 224 x 224 x 3
- Classes: 39 plant disease categories
- Framework: TensorFlow / Keras

---

## 🛠️ Tech Stack

- Python
- TensorFlow
- Streamlit
- OpenCV
- NumPy
- PIL (Pillow)

---

## 📂 Project Structure


plant-disease-detection/
│
├── phaltu.py # Streamlit app
├── PDD.ipynb # Model training notebook
├── CNN_plantdiseases_model.keras # Trained model
├── requirements.txt
└── README.md


---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/plant-disease-detection.git
cd plant-disease-detection
2️⃣ Install dependencies
pip install -r requirements.txt
3️⃣ Run the application
streamlit run phaltu.py
📸 How It Works
Upload a leaf image
Model predicts the disease
System calculates infection severity
Highlights affected areas
Provides treatment reference
📊 Severity Classification
Infection %	Level	Recommendation
< 20%	Low	Monitor plant
20% - 60%	Medium	Apply treatment
> 60%	High	Immediate action required
⚠️ Important Notes
Ensure the model file (.keras) is in the project directory
Large model files may need to be hosted externally (Google Drive)
Update model path in code if needed
🔮 Future Improvements
🌦️ Integrate weather data for better predictions
📱 Deploy on mobile/web cloud platforms
🧪 Add real-time camera detection
🌍 Multi-language support

👨‍💻 Author

Aayush Rathore
AI & ML Enthusiast | Data Science | Deep Learning
