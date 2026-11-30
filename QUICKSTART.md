# Quick Start Guide - Indian Soil Classification

This guide will help you set up and run the soil classification project from scratch.

## 📋 Prerequisites

- **Python 3.9 or higher**
- **pip** package manager
- **8GB RAM minimum** (for model training)
- **GPU recommended** (optional, but speeds up training significantly)

## 🚀 Step-by-Step Setup

### 1. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On Linux/Mac:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** This may take 5-10 minutes depending on your internet speed.

### 3. Download Dataset

You have several options for getting the dataset:

#### Option A: Kaggle Dataset (Recommended)

1. **Get Kaggle API credentials:**
   - Go to [kaggle.com/account](https://www.kaggle.com/account)
   - Click "Create New API Token"
   - Save `kaggle.json` to `~/.kaggle/` (Linux/Mac) or `C:\Users\<username>\.kaggle\` (Windows)

2. **Download soil dataset:**
   ```bash
   # Example: Download OMIII1997 Soil-Type dataset
   kaggle datasets download -d omiii1997/soil-type
   unzip soil-type.zip -d data/raw/
   ```

#### Option B: Manual Download

1. Visit one of these Kaggle datasets:
   - [OMIII1997 Soil Type Dataset](https://www.kaggle.com/datasets/omiii1997/soil-type)
   - [Comprehensive Soil Classification Dataset](https://www.kaggle.com/datasets/)

2. Download the ZIP file
3. Extract to `data/raw/` folder

#### Option C: Use Your Own Images

Organize your soil images in this structure:

```
data/raw/
├── black_soil/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── alluvial_soil/
│   ├── image1.jpg
│   └── ...
├── laterite_soil/
│   ├── image1.jpg
│   └── ...
└── other_soil/
    ├── image1.jpg
    └── ...
```

**Important:**
- Each folder should contain at least **100 images** for decent results
- **200-500 images per class** is ideal for this basic project
- Image formats: JPG, JPEG, or PNG

### 4. Verify Dataset

```bash
python src/data_preprocessing.py
```

Expected output:
```
Dataset Information:
  Total Images: 800
  Number of Classes: 4
  Classes: black_soil, alluvial_soil, laterite_soil, other_soil

Class Distribution:
  black_soil: 200 images
  alluvial_soil: 200 images
  laterite_soil: 200 images
  other_soil: 200 images

✓ Data preprocessing module ready!
```

### 5. Train the Model

```bash
python src/model_training.py
```

**Training Details:**
- **Time:** 1-2 hours on CPU, 15-30 minutes on GPU
- **Two-stage training:**
  - Stage 1: Train classification head (20 epochs)
  - Stage 2: Fine-tune last 4 layers (10 epochs)
- **Output:** Model saved to `data/models/soil_classifier_vgg16.h5`

**Expected Results:**
- Training Accuracy: 85-95%
- Validation Accuracy: 75-85%
- Acceptable if accuracy gap < 10%

### 6. Evaluate the Model

```bash
python src/model_evaluation.py
```

This generates:
- Confusion matrix: `data/models/confusion_matrix.png`
- Classification report: `data/models/classification_report.txt`
- Per-class accuracy metrics

### 7. Run the Web Application

```bash
streamlit run app.py
```

The app will open in your browser at: **http://localhost:8501**

**Features:**
- ✅ Upload soil images
- ✅ Real-time classification
- ✅ Confidence scores
- ✅ Crop recommendations
- ✅ Soil characteristics

## 🎯 Using the App

1. **Upload Image:** Click "Browse files" and select a soil image
2. **Classify:** Click "🚀 Classify Soil" button
3. **View Results:**
   - Predicted soil type with confidence
   - Probability distribution chart
   - Soil characteristics
   - Recommended crops

## 🤖 Optional: Enable Gemini API (for AI Recommendations)

1. **Get API Key:**
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Click "Create API Key"
   - Copy the key

2. **Configure Environment:**
   ```bash
   # Create .env file
   cp .env.example .env
   
   # Edit .env and add your key:
   # GEMINI_API_KEY=your_actual_api_key_here
   ```

3. **Restart the app:**
   ```bash
   streamlit run app.py
   ```

Now you'll see the "Generate Detailed Recommendations" button in the app!

## 📊 Project Structure After Setup

```
soil-classification/
├── app.py                          # ✅ Streamlit web app
├── requirements.txt                # ✅ Dependencies
├── README.md                       # ✅ Documentation
├── QUICKSTART.md                   # ✅ This guide
├── .env.example                    # ✅ Environment template
├── data/
│   ├── raw/                        # 📁 Your dataset goes here
│   │   ├── black_soil/
│   │   ├── alluvial_soil/
│   │   ├── laterite_soil/
│   │   └── other_soil/
│   ├── processed/                  # 📁 Auto-generated splits
│   └── models/                     # 📁 Trained models
│       ├── soil_classifier_vgg16.h5     # ✅ Main model
│       ├── training_history.png         # ✅ Training curves
│       ├── confusion_matrix.png         # ✅ Evaluation
│       └── classification_report.txt    # ✅ Metrics
└── src/
    ├── data_preprocessing.py       # ✅ Data loading
    ├── model_training.py           # ✅ Training script
    ├── model_evaluation.py         # ✅ Evaluation script
    └── gemini_integration.py       # ✅ AI recommendations
```

## ⚠️ Troubleshooting

### Issue: "No images found in dataset"

**Solution:**
- Check that images are in the correct folders
- Verify folder names: `black_soil`, `alluvial_soil`, `laterite_soil`, `other_soil`
- Ensure images are .jpg, .jpeg, or .png format

### Issue: "Model not found" in Streamlit app

**Solution:**
- Complete training first: `python src/model_training.py`
- Check that `data/models/soil_classifier_vgg16.h5` exists

### Issue: Training is very slow

**Solution:**
- Reduce epochs to 15-20 in the training script
- Use a smaller batch size (16 instead of 32)
- Consider using Google Colab with free GPU

### Issue: Low accuracy (<70%)

**Solutions:**
- Ensure you have enough images (200+ per class)
- Check image quality (clear, well-lit soil photos)
- Increase training epochs
- Try data augmentation parameters in `data_preprocessing.py`

### Issue: Overfitting (training acc >> validation acc)

**Solutions:**
- The model already uses dropout and data augmentation
- Reduce epochs (stop earlier)
- Add more diverse images to dataset

## 🎓 For College Project Presentation

### What to Show:

1. **Dataset:** Show the organized folder structure
2. **Training:** Show training curves and accuracy metrics
3. **Evaluation:** Show confusion matrix and classification report
4. **Demo:** Live demo of the Streamlit app classifying soil images
5. **Results:** Discuss accuracy, strengths, and limitations

### Key Points to Mention:

- Uses **VGG16** pre-trained model (transfer learning)
- **Two-stage training** prevents overfitting
- **Data augmentation** for better generalization
- Focuses on **Indian soil types** relevant to agriculture
- **70-85% accuracy** is good for a basic project with limited data
- Real-world application: helping farmers choose appropriate crops

## 📚 Next Steps (Optional Improvements)

- [ ] Add more soil types (red soil, sandy soil, etc.)
- [ ] Collect more training images per class (500-1000)
- [ ] Try other models (ResNet50, EfficientNet)
- [ ] Add soil moisture detection
- [ ] Deploy to cloud (Streamlit Cloud, Heroku)
- [ ] Create mobile app version

## 🆘 Need Help?

- Check the main `README.md` for detailed documentation
- Review error messages carefully
- Ensure all dependencies are installed correctly
- Verify Python version is 3.9 or higher

---

**Good luck with your project! 🌾**
