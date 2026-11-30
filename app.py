"""
Streamlit Web Application for Indian Soil Classification

Fixes vs. the previous version:
- Class names are loaded from data/models/class_indices.json (saved during
  training) so the label order always matches the model's output order
- Preprocessing uses VGG16 preprocess_input (must match training)
- Results are kept in st.session_state so the Gemini button no longer wipes
  the prediction (nested st.button problem)
- Removed unused SoilDataPreprocessor import
- Replaced deprecated use_container_width with width='stretch'
"""

import os
import sys
import json
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras
from tensorflow.keras.applications.vgg16 import preprocess_input
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from gemini_integration import GeminiSoilAdvisor, SOIL_CHARACTERISTICS

MODEL_PATH = 'data/models/soil_classifier_vgg16.h5'
CLASS_INDICES_PATH = 'data/models/class_indices.json'

# Fallback ONLY if class_indices.json is missing.
# Must match the `classes` order in data_preprocessing.py.
DEFAULT_CLASS_NAMES = ['black_soil', 'alluvial_soil', 'laterite_soil', 'other_soil']

DISPLAY_NAMES = {
    'black_soil': 'Black Soil (Regur)',
    'alluvial_soil': 'Alluvial Soil',
    'laterite_soil': 'Laterite Soil',
    'other_soil': 'Other Soil'
}

# Page configuration
st.set_page_config(
    page_title="Indian Soil Classification",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2e7d32;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f0f8f0;
        border-left: 5px solid #2e7d32;
        margin: 10px 0;
    }
    .confidence-high { color: #2e7d32; font-weight: bold; }
    .confidence-medium { color: #f57c00; font-weight: bold; }
    .confidence-low { color: #c62828; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path=MODEL_PATH):
    """Load trained model with caching."""
    if not os.path.exists(model_path):
        return None
    try:
        # compile=False: we only predict, avoids the compile-metrics warning
        return keras.models.load_model(model_path, compile=False)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


@st.cache_resource
def initialize_gemini():
    """Initialize Gemini advisor with caching."""
    try:
        return GeminiSoilAdvisor()
    except Exception:
        return None


def load_class_names(path=CLASS_INDICES_PATH):
    """
    Load class names in the exact order the model was trained with.
    class_indices.json looks like {"alluvial_soil": 0, "black_soil": 1, ...}
    """
    if os.path.exists(path):
        try:
            with open(path) as f:
                idx = json.load(f)
            return [name for name, _ in sorted(idx.items(), key=lambda kv: kv[1])], True
        except Exception:
            pass
    return DEFAULT_CLASS_NAMES, False


def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess uploaded image EXACTLY like training (VGG16 preprocess_input).
    """
    if image.mode != "RGB":
        image = image.convert("RGB")

    img = image.resize(target_size)
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)          # RGB->BGR + mean subtraction
    return np.expand_dims(img_array, axis=0)         # (1, 224, 224, 3)


def predict_soil(model, image_array, class_names):
    """Return (predicted_class, confidence, {class: probability})."""
    predictions = model.predict(image_array, verbose=0)[0]

    predicted_idx = int(np.argmax(predictions))
    predicted_class = class_names[predicted_idx]
    confidence = float(predictions[predicted_idx])

    probabilities = {class_names[i]: float(predictions[i])
                     for i in range(len(class_names))}
    return predicted_class, confidence, probabilities


def display_prediction_results(predicted_class, confidence, probabilities):
    """Display prediction results with styling."""
    display_name = DISPLAY_NAMES.get(predicted_class, predicted_class)

    if confidence > 0.8:
        conf_class, conf_label = "confidence-high", "High Confidence"
    elif confidence > 0.6:
        conf_class, conf_label = "confidence-medium", "Medium Confidence"
    else:
        conf_class, conf_label = "confidence-low", "Low Confidence"

    st.markdown(f"""
    <div class="prediction-box">
        <h2>🎯 Predicted Soil Type: {display_name}</h2>
        <h3 class="{conf_class}">Confidence: {confidence:.1%} ({conf_label})</h3>
    </div>
    """, unsafe_allow_html=True)

    if confidence < 0.6:
        st.warning("The model is not confident about this image. Try a clearer, "
                   "well-lit close-up photo of the soil.")

    st.subheader("📊 Confidence Scores for All Classes")

    chart_data = {
        DISPLAY_NAMES.get(k, k): v
        for k, v in sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    top = max(chart_data.values())
    colors = ['#2e7d32' if v == top else '#81c784' for v in chart_data.values()]

    # Reverse so the highest score appears at the top of the horizontal chart
    labels = list(chart_data.keys())[::-1]
    values = list(chart_data.values())[::-1]
    colors = colors[::-1]

    bars = ax.barh(labels, values, color=colors)
    ax.set_xlabel('Confidence Score', fontsize=12)
    ax.set_xlim(0, 1.1)
    ax.set_title('Classification Confidence by Soil Type', fontsize=14, pad=20)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{width:.1%}', ha='left', va='center', fontsize=10,
                fontweight='bold', color='#1b5e20')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def display_soil_information(soil_type):
    """Display detailed soil information."""
    soil_info = SOIL_CHARACTERISTICS.get(soil_type, SOIL_CHARACTERISTICS['other_soil'])

    st.subheader("📋 Soil Characteristics")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**Common Name:** {soil_info['common_name']}")
        st.markdown(f"**pH Range:** {soil_info['ph_range']}")
        st.markdown(f"**Texture:** {soil_info['texture']}")
        st.markdown(f"**Color:** {soil_info['color']}")

    with col2:
        st.markdown(f"**Common Regions:** {soil_info['regions']}")
        st.markdown(f"**Advantages:** {soil_info['advantages']}")
        st.markdown(f"**Challenges:** {soil_info['challenges']}")

    st.markdown("---")
    st.markdown(f"**Properties:** {soil_info['properties']}")


def display_crop_recommendations(predicted_class):
    """Basic crop recommendations from the local soil table."""
    st.subheader("🌾 Crop Recommendations")
    soil_info = SOIL_CHARACTERISTICS.get(predicted_class, SOIL_CHARACTERISTICS['other_soil'])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**✅ Best Crops for this Soil:**")
        for crop in soil_info['best_crops']:
            st.markdown(f"- {crop}")
    with col2:
        st.markdown("**❌ Crops to Avoid:**")
        for crop in soil_info['avoid_crops']:
            st.markdown(f"- {crop}")


def display_gemini_section(predicted_class):
    """Optional Gemini recommendations. Lives OUTSIDE the classify button block."""
    with st.expander("🤖 Get AI-Powered Detailed Recommendations (Gemini API)"):
        st.info("This feature requires a Google Gemini API key. Configure it in the `.env` file.")

        gemini_advisor = initialize_gemini()

        if not gemini_advisor:
            st.warning("⚠️ Gemini API not configured. Showing basic recommendations only.")
            st.markdown("""
            **To enable AI recommendations:**
            1. Get API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
            2. Add to `.env`: `GEMINI_API_KEY=your_key_here`
            3. Restart the app
            """)
            return

        rec_key = f"gemini_rec_{predicted_class}"

        if st.button("Generate Detailed Recommendations", key="gemini_btn"):
            with st.spinner("Generating AI recommendations..."):
                try:
                    st.session_state[rec_key] = gemini_advisor.generate_crop_recommendations(
                        soil_type=predicted_class, region=None, season=None
                    )
                except Exception as e:
                    st.error(f"Error generating recommendations: {e}")
                    st.warning("Showing fallback recommendations instead:")
                    st.session_state[rec_key] = gemini_advisor._get_fallback_recommendations(
                        predicted_class
                    )

        if rec_key in st.session_state:
            st.markdown(st.session_state[rec_key])


def main():
    """Main Streamlit application."""

    st.markdown('<h1 class="main-header">🌾 Indian Soil Classification System</h1>',
                unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Soil Type Identification using VGG16 Deep Learning</p>',
                unsafe_allow_html=True)

    st.sidebar.title("📖 About")
    st.sidebar.info("""
    This application uses a **VGG16 Convolutional Neural Network**
    to classify Indian soil types from images.

    **Supported Soil Types:**
    - Black Soil (Regur)
    - Alluvial Soil
    - Laterite Soil
    - Other Soil Types

    **How to use:**
    1. Upload a soil image (JPG/PNG)
    2. View classification results
    3. Get crop recommendations
    """)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model:** VGG16 Transfer Learning")
    st.sidebar.markdown("**Framework:** TensorFlow/Keras")
    st.sidebar.markdown("**UI:** Streamlit")

    # Class names in the exact order used during training
    class_names, from_file = load_class_names()
    if not from_file:
        st.sidebar.warning("class_indices.json not found - using alphabetical "
                           "default order. Re-run training to generate it.")

    with st.spinner("Loading model..."):
        model = load_model(MODEL_PATH)

    if model is None:
        st.error("❌ **Model not found!**")
        st.warning(f"""
        The trained model is not available at: `{MODEL_PATH}`

        **To train the model:**
        1. Organize your dataset in `data/raw/` folder
        2. Run: `python src/model_training.py`
        3. Wait for training to complete
        4. Refresh this page
        """)
        st.stop()

    # Safety check: model output size must match the number of class names
    n_outputs = model.output_shape[-1]
    if n_outputs != len(class_names):
        st.error(f"Model outputs {n_outputs} classes but {len(class_names)} class "
                 f"names were loaded. Check data/models/class_indices.json.")
        st.stop()

    st.success("✅ Model loaded successfully!")

    st.markdown("### 📤 Upload Soil Image")
    uploaded_file = st.file_uploader(
        "Choose an image of soil (JPG, JPEG, PNG)",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of soil for classification"
    )

    if uploaded_file is None:
        st.session_state.pop('result', None)
        st.info("👆 Please upload a soil image to begin classification")

        st.markdown("### 📸 Tips for Best Results")
        st.markdown("""
        For best results, upload images that:
        - Show clear soil texture and color
        - Are well-lit (natural lighting preferred)
        - Show a close-up view of the soil
        - Avoid excessive shadows or glare
        """)
        return

    file_key = f"{uploaded_file.name}_{uploaded_file.size}"
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📷 Uploaded Image")
        st.image(image, width='stretch', caption="Your soil sample")

    with col2:
        st.subheader("🔍 Image Information")
        st.write(f"**Format:** {image.format}")
        st.write(f"**Size:** {image.size[0]} x {image.size[1]} pixels")
        st.write(f"**Mode:** {image.mode}")
        st.write(f"**File Size:** {uploaded_file.size / 1024:.2f} KB")

    st.markdown("---")

    if st.button("🚀 Classify Soil", type="primary", width='stretch'):
        with st.spinner("Analyzing soil image..."):
            img_array = preprocess_image(image)
            predicted_class, confidence, probabilities = predict_soil(
                model, img_array, class_names
            )
        # Store the result so it survives reruns (e.g. clicking the Gemini button)
        st.session_state['result'] = {
            'file_key': file_key,
            'predicted_class': predicted_class,
            'confidence': confidence,
            'probabilities': probabilities,
        }

    # Show stored result only if it belongs to the currently uploaded image
    result = st.session_state.get('result')
    if result and result['file_key'] == file_key:
        display_prediction_results(
            result['predicted_class'], result['confidence'], result['probabilities']
        )
        st.markdown("---")
        display_soil_information(result['predicted_class'])
        st.markdown("---")
        display_crop_recommendations(result['predicted_class'])
        st.markdown("---")
        display_gemini_section(result['predicted_class'])


if __name__ == "__main__":
    main()