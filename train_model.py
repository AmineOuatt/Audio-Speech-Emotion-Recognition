"""
Train ML model for Audio Speech Emotion Recognition
"""
import os
import pandas as pd  # pyright: ignore[reportMissingImports]
import numpy as np  # pyright: ignore[reportMissingImports]
import librosa  # pyright: ignore[reportMissingImports]
from sklearn.ensemble import RandomForestClassifier  # pyright: ignore[reportMissingImports]
from sklearn.model_selection import train_test_split  # pyright: ignore[reportMissingImports]
from sklearn.preprocessing import StandardScaler  # pyright: ignore[reportMissingImports]
import joblib  # pyright: ignore[reportMissingImports]
import warnings
warnings.filterwarnings('ignore')

def extract_features(audio_path):
    """Extract audio features using librosa"""
    try:
        # Load audio file
        y, sr = librosa.load(audio_path, duration=3, offset=0.5)
        
        # Extract features
        features = []
        
        # MFCC (Mel-frequency cepstral coefficients)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features.extend(np.mean(mfccs, axis=1))
        features.extend(np.std(mfccs, axis=1))
        
        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features.extend(np.mean(chroma, axis=1))
        features.extend(np.std(chroma, axis=1))
        
        # Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        features.extend(np.mean(mel, axis=1))
        features.extend(np.std(mel, axis=1))
        
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        features.append(np.mean(zcr))
        features.append(np.std(zcr))
        
        # Spectral Centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        features.append(np.mean(spectral_centroid))
        features.append(np.std(spectral_centroid))
        
        # Spectral Rolloff
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        features.append(np.mean(spectral_rolloff))
        features.append(np.std(spectral_rolloff))
        
        return np.array(features)
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None

def train_model():
    """Train the emotion recognition model"""
    print("Loading training data...")
    
    # Load training CSV
    train_df = pd.read_csv('train.csv')
    
    # Emotion mapping
    emotion_map = {
        'neutral': 0,
        'calm': 1,
        'happy': 2,
        'sad': 3,
        'angry': 4,
        'fearful': 5,
        'disgust': 6,
        'surprised': 7
    }
    
    reverse_emotion_map = {v: k for k, v in emotion_map.items()}
    
    print("Extracting features from audio files...")
    features_list = []
    labels_list = []
    
    train_dir = 'Train'
    
    for idx, row in train_df.iterrows():
        audio_file = os.path.join(train_dir, row['Filename'])
        
        if os.path.exists(audio_file):
            features = extract_features(audio_file)
            if features is not None:
                features_list.append(features)
                labels_list.append(emotion_map[row['Label']])
        
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(train_df)} files...")
    
    print(f"\nTotal samples: {len(features_list)}")
    
    # Convert to numpy arrays
    X = np.array(features_list)
    y = np.array(labels_list)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training Random Forest model...")
    # Train Random Forest classifier
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    print(f"\nTraining Accuracy: {train_score:.4f}")
    print(f"Test Accuracy: {test_score:.4f}")
    
    # Save model and scaler
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/emotion_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(reverse_emotion_map, 'models/emotion_map.pkl')
    
    print("\nModel saved successfully!")
    print("Files saved:")
    print("  - models/emotion_model.pkl")
    print("  - models/scaler.pkl")
    print("  - models/emotion_map.pkl")

if __name__ == "__main__":
    train_model()

