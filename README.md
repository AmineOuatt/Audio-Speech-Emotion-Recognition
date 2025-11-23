# Audio Speech Emotion Recognition

A simple machine learning application for recognizing emotions from audio speech files.

## Features

- Train Random Forest or XGBoost models on audio emotion dataset
- GUI application to select and play audio files
- Real-time emotion prediction with confidence scores
- Support for 8 emotion classes: Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised
- Improved version with XGBoost and class weights following instructor's recommendations

## Installation

1. Install Python 3.8 or higher

2. Install required packages:
```bash
pip install -r requirements.txt
# or
py -m pip install -r requirements.txt
```

**Note:** On Windows, you can use either `python` or `py` as the command prefix. Use whichever works on your system.

## Dataset

Download the dataset from Kaggle using the following command:

```bash
kaggle competitions download -c audio-speech-emotion-recognition
```

After downloading, extract the dataset and ensure it follows the structure described in the "Dataset Structure" section below.

## Usage

### Step 1: Train the Model

#### Original Version (Random Forest)

Train the original model using the training dataset:

```bash
python train_model.py
# or on Windows:
py train_model.py
```

This will:
- Extract audio features from all training files
- Train a Random Forest classifier
- Save the model to `models/` directory

#### Improved Version (XGBoost) - Recommended

Train the improved model following instructor's recommendations:

```bash
python train_model_improved.py
# or on Windows:
py train_model_improved.py
```

This will:
- Extract audio features from all training files (same as original)
- Train an XGBoost classifier with class weights for imbalanced data
- Use better hyperparameters (200 trees, regularization)
- Save the model to `models_improved/` directory
- Show detailed evaluation metrics (Accuracy + F1 Score)

**Note:** Training may take several minutes depending on your system. The improved version typically achieves better accuracy (~62-63% vs ~57%).

### Step 2: Create Submission File

After training, create a submission file for Kaggle:

**For original model:**
```bash
python create_submission.py
# or on Windows:
py create_submission.py
```

**For improved model:**
```bash
python create_submission_improved.py
# or on Windows:
py create_submission_improved.py
```

This will generate a `submission.csv` file with predictions for all test files.

### Step 3: Run the GUI Application

After training, run the GUI application:

```bash
python app.py
# or on Windows:
py app.py
```

The application will:
- Load the trained model
- Display a window with buttons to:
  - Select an audio file from the test folder
  - Play the selected audio
  - Predict the emotion

## Dataset Structure

The dataset should be organized as follows:

```
Audio-Speech-Emotion-Recognition/
├── Train/
│   └── *.wav files
├── Test/
│   └── *.wav files
├── train.csv
├── test.csv
└── sample_submission.csv
```

## Emotion Classes

The model recognizes 8 emotion categories:

- **01** - Neutral
- **02** - Calm
- **03** - Happy
- **04** - Sad
- **05** - Angry
- **06** - Fearful
- **07** - Disgust
- **08** - Surprised

## Model Details

### Original Model
- **Algorithm:** Random Forest Classifier
- **Hyperparameters:** 100 trees, max_depth=20
- **Features:** MFCC (13), Chroma, Mel Spectrogram, Zero Crossing Rate, Spectral Centroid, Spectral Rolloff
- **Performance:** ~57% accuracy (0.57 on Kaggle)
- **Model Files:**
  - `models/emotion_model.pkl` - Trained model
  - `models/scaler.pkl` - Feature scaler
  - `models/emotion_map.pkl` - Emotion label mapping

### Improved Model (Following Instructor's Recommendations)
- **Algorithm:** XGBoost Classifier
- **Hyperparameters:** 
  - 200 trees (n_estimators=200)
  - max_depth=10
  - learning_rate=0.05
  - Regularization: min_child_weight=3, subsample=0.8, colsample_bytree=0.8
- **Features:** Same as original (MFCC, Chroma, Mel, ZCR, Spectral features)
- **Improvements:**
  - ✅ Class weights for imbalanced data (as recommended by instructor)
  - ✅ XGBoost classifier (as recommended by instructor)
  - ✅ Better hyperparameters
  - ✅ F1 Score evaluation (better for imbalanced data)
- **Performance:** ~63% accuracy (0.59+ on Kaggle)
- **Model Files:**
  - `models_improved/emotion_model.pkl` - Trained model
  - `models_improved/scaler.pkl` - Feature scaler
  - `models_improved/emotion_map.pkl` - Emotion label mapping

### Instructor's Recommendations Implemented
Following the instructor's guidance, the improved version includes:
1. ✅ **XGBoost classifier** - Advanced gradient boosting (as recommended)
2. ✅ **Class weights** - Handles imbalanced data using `compute_class_weight('balanced')`
3. ✅ **F1 Score evaluation** - Better metric for imbalanced datasets
4. ✅ **Better hyperparameters** - More trees, regularization, proper tuning

## Performance Comparison

| Version | Algorithm | Test Accuracy | Kaggle Score | Notes |
|---------|-----------|---------------|--------------|-------|
| Original | RandomForest | ~57% | 0.57 | Baseline model |
| Improved | XGBoost | ~63% | 0.59+ | With class weights & better hyperparameters |

## Troubleshooting

- **Model not found error:** Make sure to run `train_model.py` or `train_model_improved.py` first
- **Audio playback issues:** Ensure pygame is properly installed
- **Feature extraction errors:** Check that audio files are valid WAV format
- **XGBoost not available:** Install with `pip install xgboost` or `py -m pip install xgboost`

## License

This project is for educational purposes.

