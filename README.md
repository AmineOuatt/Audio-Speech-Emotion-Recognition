# Audio Speech Emotion Recognition

A simple machine learning application for recognizing emotions from audio speech files.

## Features

- Train a Random Forest model on audio emotion dataset
- GUI application to select and play audio files
- Real-time emotion prediction with confidence scores
- Support for 8 emotion classes: Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised

## Installation

1. Install Python 3.8 or higher

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Dataset

Download the dataset from Kaggle using the following command:

```bash
kaggle competitions download -c audio-speech-emotion-recognition
```

After downloading, extract the dataset and ensure it follows the structure described in the "Dataset Structure" section below.

## Usage

### Step 1: Train the Model

First, train the model using the training dataset:

```bash
python train_model.py
```

This will:
- Extract audio features from all training files
- Train a Random Forest classifier
- Save the model to `models/` directory

**Note:** Training may take several minutes depending on your system.

### Step 2: Run the GUI Application

After training, run the GUI application:

```bash
python app.py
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
Voice-Emotion-Dataset/
├── Train/
│   └── *.wav files
├── Test/
│   └── *.wav files
├── train.csv
└── test.csv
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

- **Algorithm:** Random Forest Classifier
- **Features:** MFCC, Chroma, Mel Spectrogram, Zero Crossing Rate, Spectral Centroid, Spectral Rolloff
- **Model Files:**
  - `models/emotion_model.pkl` - Trained model
  - `models/scaler.pkl` - Feature scaler
  - `models/emotion_map.pkl` - Emotion label mapping

## Troubleshooting

- **Model not found error:** Make sure to run `train_model.py` first
- **Audio playback issues:** Ensure pygame is properly installed
- **Feature extraction errors:** Check that audio files are valid WAV format

## License

This project is for educational purposes.

