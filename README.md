# Indian Soil Classification using CNN (VGG16)

A deep learning application that classifies Indian soil types using VGG16 transfer learning and provides crop recommendations using Google Gemini API.

## Features

- **Soil Classification**: Classifies images into 4 Indian soil types:
  - Black Soil
  - Alluvial Soil
  - Laterite Soil
  - Other Soil
- **VGG16 Transfer Learning**: Uses pre-trained VGG16 model for robust feature extraction
- **Crop Recommendations**: AI-powered suggestions using Google Gemini API
- **Interactive UI**: User-friendly Streamlit web interface
- **High Accuracy**: Implements data augmentation and regularization to prevent overfitting

## Project Structure

```
soil-classification/
├── data/
│   ├── raw/              # Raw dataset images
│   ├── processed/        # Preprocessed data
│   └── models/           # Saved model weights
├── src/
│   ├── data_preprocessing.py   # Data loading and augmentation
│   ├── model_training.py       # VGG16 model training
│   ├── model_evaluation.py     # Model evaluation metrics
│   └── gemini_integration.py   # Gemini API integration
├── app.py                # Streamlit web application
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variables template
└── README.md            # Project documentation
```

## Setup Instructions

### Prerequisites

- Python 3.9 or higher
- pip package manager
- Google Gemini API key ([Get one here](https://makersuite.google.com/app/apikey))
- Kaggle account (for dataset download)

### Installation

1. **Clone or download this project**

2. **Create virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Configure environment variables**:
```bash
cp .env.example .env
# Edit .env and add your Gemini API key
```

5. **Download dataset**:
- Download Indian soil dataset from Kaggle
- Extract to `data/raw/` folder
- Organize into subfolders: `black_soil/`, `alluvial_soil/`, `laterite_soil/`, `other_soil/`

## Usage

### 1. Train the Model
```bash
python src/model_training.py
```

### 2. Evaluate the Model
```bash
python src/model_evaluation.py
```

### 3. Run the Web Application
```bash
streamlit run app.py
```

## Model Architecture

- **Base Model**: VGG16 (pre-trained on ImageNet)
- **Custom Head**: Dense layers with Dropout for classification

## License

MIT License
