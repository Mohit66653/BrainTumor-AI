# from flask import Flask, render_template, request
# from tensorflow.keras.models import load_model
# from tensorflow.keras.preprocessing.image import load_img, img_to_array
# from werkzeug.utils import secure_filename
# from datetime import datetime
# import numpy as np
# import os

# app = Flask(__name__)

# UPLOAD_FOLDER = "static/uploads"
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# model = load_model("brain_tumor_model.h5", compile=False)

# CLASS_NAMES = [
#     "glioma",
#     "meningioma",
#     "notumor",
#     "pituitary"
# ]

# tumor_info = {
#     "glioma": {
#         "name": "Glioma Tumor",
#         "description": "Gliomas originate from glial cells in the brain and may affect brain functionality.",
#         "recommendation": "Consult a neurologist and review MRI findings with a radiologist."
#     },
#     "meningioma": {
#         "name": "Meningioma Tumor",
#         "description": "Meningiomas develop in the protective membranes surrounding the brain.",
#         "recommendation": "Clinical evaluation and specialist consultation are recommended."
#     },
#     "pituitary": {
#         "name": "Pituitary Tumor",
#         "description": "Pituitary tumors occur in the pituitary gland and may affect hormone production.",
#         "recommendation": "Consult an endocrinologist or neurologist for further evaluation."
#     },
#     "notumor": {
#         "name": "No Tumor Detected",
#         "description": "No tumor characteristics were detected among the classes recognized by the model.",
#         "recommendation": "Continue routine medical consultation if symptoms persist."
#     }
# }

# def predict_tumor(image_path):
#     img = load_img(image_path, target_size=(128, 128))
#     img = img_to_array(img)
#     img = img / 255.0
#     img = np.expand_dims(img, axis=0)

#     prediction = model.predict(img, verbose=0)

#     predicted_index = np.argmax(prediction)
#     confidence = float(np.max(prediction))
#     predicted_class = CLASS_NAMES[predicted_index]

#     return predicted_class, confidence

# @app.route("/")
# def home():
#     return render_template("index.html")

# @app.route("/predict", methods=["POST"])
# def predict():
#     if "image" not in request.files:
#         return render_template(
#             "index.html",
#             error="Please upload an MRI image."
#         )

#     file = request.files["image"]

#     if file.filename == "":
#         return render_template(
#             "index.html",
#             error="Please select an image."
#         )

#     filename = secure_filename(file.filename)
#     filepath = os.path.join(UPLOAD_FOLDER, filename)

#     file.save(filepath)

#     predicted_class, confidence = predict_tumor(filepath)

#     info = tumor_info[predicted_class]

#     if confidence >= 0.90:
#         risk = "High Confidence"
#     elif confidence >= 0.70:
#         risk = "Moderate Confidence"
#     else:
#         risk = "Low Confidence"

#     report_id = "BT-" + datetime.now().strftime("%Y%m%d%H%M%S")

#     return render_template(
#         "index.html",
#         image_path=filepath,
#         result=info["name"],
#         confidence=round(confidence * 100, 2),
#         description=info["description"],
#         recommendation=info["recommendation"],
#         risk=risk,
#         report_id=report_id,
#         date=datetime.now().strftime("%d-%m-%Y %H:%M:%S")
#     )

# if __name__ == "__main__":
#     app.run(debug=True)





import streamlit as st
import numpy as np
import os
from datetime import datetime
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# ==========================================
# 1. PAGE SETUP & DESIGN
# ==========================================
st.set_page_config(
    page_title="BrainTumor AI - Detection System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling overrides
st.markdown("""
<style>
    .report-title { font-size: 24px; font-weight: 600; color: #0d9488; margin-bottom: 20px; }
    .stProgress > div > div > div > div { background-image: linear-gradient(to right, #2563eb, #0d9488); }
    .disclaimer-box { background-color: rgba(245, 158, 11, 0.08); border-left: 4px solid #f59e0b; padding: 15px; border-radius: 6px; margin-top: 20px; }
    .mono-txt { font-family: monospace; font-size: 15px; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. CACHED MODEL INITIALIZATION
# ==========================================
@st.cache_resource
def init_model():
    """Loads the model once and caches it to optimize app performance."""
    if os.path.exists("brain_tumor_model.h5"):
        return load_model("brain_tumor_model.h5", compile=False)
    else:
        st.error("Model file 'brain_tumor_model.h5' not found in the root directory. Please verify its location.")
        return None

model = init_model()

# Global Parameters matching your Flask architecture
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

tumor_info = {
    "glioma": {
        "name": "Glioma Tumor",
        "description": "Gliomas originate from glial cells in the brain and may affect brain functionality.",
        "recommendation": "Consult a neurologist and review MRI findings with a radiologist."
    },
    "meningioma": {
        "name": "Meningioma Tumor",
        "description": "Meningiomas develop in the protective membranes surrounding the brain.",
        "recommendation": "Clinical evaluation and specialist consultation are recommended."
    },
    "pituitary": {
        "name": "Pituitary Tumor",
        "description": "Pituitary tumors occur in the pituitary gland and may affect hormone production.",
        "recommendation": "Consult an endocrinologist or neurologist for further evaluation."
    },
    "notumor": {
        "name": "No Tumor Detected",
        "description": "No tumor characteristics were detected among the classes recognized by the model.",
        "recommendation": "Continue routine medical consultation if symptoms persist."
    }
}

# ==========================================
# 3. PREPROCESSING & INFERENCE PIPELINE
# ==========================================
def predict_tumor(pil_image):
    """Processes a PIL image and executes inference with the loaded model."""
    # Resize to match your model's 128x128 expectations
    img = pil_image.resize((128, 128))
    img = img_to_array(img)
    
    # Handle PNG transparency profiles if they exist (Convert RGBA to RGB)
    if img.shape[2] == 4:
        img = img[:, :, :3]
        
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction))
    predicted_class = CLASS_NAMES[predicted_index]

    return predicted_class, confidence

# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================
with st.sidebar:
    st.title("🧠 BrainTumor AI")
    st.markdown("---")
    app_mode = st.radio(
        "Navigate App",
        ["Portal Dashboard", "Supported Variants", "Model Infrastructure", "Performance Metrics"]
    )
    st.markdown("---")
    st.caption("© 2026 BrainTumor AI Core Systems. Clinical Analytics Research Portal.")

# ==========================================
# 5. CORE INTERFACE MAPPINGS
# ==========================================
if app_mode == "Portal Dashboard":
    st.title("AI-Powered Brain Tumor Detection System")
    st.subheader("Deep Learning Based Brain Tumor Classification Using MRI Scans")
    st.markdown("---")
    
    col1, col2 = st.columns([1, 1.2], gap="large")
    
    with col1:
        st.header("1. MRI Analysis Portal")
        st.write("Upload a crisp sagittal or axial MRI view.")
        
        uploaded_file = st.file_uploader(
            "Select MRI Image...", 
            type=["jpg", "jpeg", "png"],
            help="Accepted formats: JPG, JPEG, PNG"
        )
        
        if uploaded_file is not None:
            # Open directly via PIL to avoid saving files locally to disk
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Patient MRI Target", use_container_width=True)
            analyze_btn = st.button("Analyze Scan Parameters", type="primary", use_container_width=True)
        else:
            st.info("Awaiting MRI scan upload to initialize detection engine.")
            analyze_btn = False

    with col2:
        st.header("2. Analysis Output")
        
        if uploaded_file and analyze_btn:
            if model is None:
                st.error("Execution halted. Model weights are missing.")
            else:
                with st.spinner("Executing VGG16 Softmax Inference Pipeline..."):
                    predicted_class, confidence = predict_tumor(image)
                    
                st.success("Analysis Complete")
                
                info = tumor_info[predicted_class]
                
                # Dynamic Confidence Categorization
                if confidence >= 0.90:
                    risk = "High Confidence"
                elif confidence >= 0.70:
                    risk = "Moderate Confidence"
                else:
                    risk = "Low Confidence"
                
                report_id = "BT-" + datetime.now().strftime("%Y%m%d%H%M%S")
                current_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
                
                # Results Render Panel
                st.markdown(f"### Classification Result: **{info['name']}**")
                
                st.write(f"**Confidence Level:** {round(confidence * 100, 2)}%")
                st.progress(confidence)
                
                metric_col1, metric_col2 = st.columns(2)
                with metric_col1:
                    st.markdown(f"**Risk Assignment:** `{risk}`")
                    st.markdown(f"**Report ID Reference:** `{report_id}`")
                with metric_col2:
                    st.markdown(f"**System Timestamp:**")
                    st.caption(f"{current_time}")
                    
                # Diagnostic Printable Format Block
                st.markdown("---")
                st.markdown('<div class="report-title">Clinical Patient MRI Analysis Report</div>', unsafe_allow_html=True)
                
                st.markdown(f"**Tumor Type Identified:** {info['name']}")
                st.markdown(f"**Confidence Vector:** {round(confidence * 100, 2)}% Precision Matrix")
                st.markdown(f"**Clinical Description:** \n{info['description']}")
                st.markdown(f"**Actionable Recommendations:** \n{info['recommendation']}")
                
                st.markdown(f"""
                <div class="disclaimer-box">
                    <strong>⚠️ Institutional Disclaimer:</strong><br>
                    <small>This automated calculation report model is configured explicitly for validation, informational, and computer engineering research workflows. It does not construct binding professional medical options or standard clinical diagnosis documentation.</small>
                </div>
                """, unsafe_allow_html=True)
                
        elif uploaded_file and not analyze_btn:
            st.warning("Click 'Analyze Scan Parameters' to compute diagnostic matrices.")
        else:
            st.write("Results metadata generation will print dynamically here following image parsing.")

elif app_mode == "Supported Variants":
    st.title("Supported Target Variants")
    st.markdown("---")
    
    v1, v2 = st.columns(2)
    with v1:
        st.markdown(f"### 🧠 {tumor_info['glioma']['name']}")
        st.write(tumor_info['glioma']['description'])
        
        st.markdown(f"### 🧪 {tumor_info['pituitary']['name']}")
        st.write(tumor_info['pituitary']['description'])
        
    with v2:
        st.markdown(f"### 🛡️ {tumor_info['meningioma']['name']}")
        st.write(tumor_info['meningioma']['description'])
        
        st.markdown(f"### ✅ {tumor_info['notumor']['name']}")
        st.write(tumor_info['notumor']['description'])

elif app_mode == "Model Infrastructure":
    st.title("Deep Learning Infrastructure Specification")
    st.markdown("---")
    
    st.info("📊 **Core Pipeline Blueprint**")
    st.markdown("""
    * **Base Feature Extractor:** VGG16 Architecture (Transfer Learning)
    * **Framework Engine:** TensorFlow / Keras API
    * **Input Image Target Array:** $128 \times 128 \times 3$ (RGB Dimension Matrix)
    * **Classification Out-layer:** 4 Distinct Target Classes (Softmax Node Output)
    * **Stochastic Weight Optimization:** Adam Optimization Method
    """)
    st.code("MRI Scan ➜ Input Processing Array ➜ Feature Extraction (VGG16) ➜ Softmax Probability Output")

elif app_mode == "Performance Metrics":
    st.title("Model Performance Metrics Validation")
    st.markdown("---")
    
    m1, m2, m3 = st.columns(3)
    m1.metric(label="Training Accuracy", value="98.5%")
    m2.metric(label="Validation Accuracy", value="96.8%")
    m3.metric(label="Test Accuracy", value="95.7%")
    st.markdown("---")
    
    g1, g2, g3 = st.columns(3)
    with g1:
        st.info("📈 Accuracy Graphs")
    with g2:
        st.info("📊 Loss Convergence Graphs")
    with g3:
        st.info("🧱 Confusion Evaluation Matrix")

