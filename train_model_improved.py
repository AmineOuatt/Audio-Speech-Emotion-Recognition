"""
Improved Train ML model for Audio Speech Emotion Recognition
Small tweaks to the original - keeping all features that work!
- Better hyperparameters
- Option to use XGBoost
- Class weights for imbalanced data
- F1 score evaluation
"""
import os
import pandas as pd
import numpy as np
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Using RandomForest only.")

def extract_features(audio_path):
    """Extract audio features using librosa - KEEPING ALL ORIGINAL FEATURES"""
    try:
        # Load audio file
        y, sr = librosa.load(audio_path, duration=3, offset=0.5)
        
        # Extract features - SAME AS ORIGINAL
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

def train_model(use_xgboost=False, use_class_weights=True):
    """
    Train the emotion recognition model with small improvements
    Args:
        use_xgboost: If True and available, use XGBoost. Otherwise use RandomForest.
        use_class_weights: If True, use class weights for imbalanced data.
    """
    print("="*60)
    print("IMPROVED VERSION - Small Tweaks to Original")
    print("Keeping ALL original features that work!")
    print("="*60)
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
    print("Using: ALL original features (13 MFCC + Chroma + Mel + ZCR + Spectral)")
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
    print(f"Feature vector size: {len(features_list[0]) if features_list else 0}")
    
    # Convert to numpy arrays
    X = np.array(features_list)
    y = np.array(labels_list)
    
    # Check class distribution
    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution:")
    for label, count in zip(unique, counts):
        print(f"  {reverse_emotion_map[label]:12s}: {count:4d} samples")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Compute class weights if requested
    class_weight_dict = None
    if use_class_weights:
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weight_dict = dict(zip(np.unique(y_train), class_weights))
        
        print("\nClass weights (for imbalanced data):")
        for label, weight in class_weight_dict.items():
            print(f"  {reverse_emotion_map[label]:12s}: {weight:.4f}")
    
    # Train model
    if use_xgboost and XGBOOST_AVAILABLE:
        print("\nTraining XGBoost model...")
        model = xgb.XGBClassifier(
            n_estimators=200,      # More trees
            max_depth=10,          # Deeper trees
            learning_rate=0.05,    # Lower learning rate
            min_child_weight=3,    # Regularization
            subsample=0.8,         # Row sampling
            colsample_bytree=0.8,  # Column sampling
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        # XGBoost uses sample_weight
        if class_weight_dict:
            sample_weights = np.array([class_weight_dict[y] for y in y_train])
            model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
        else:
            model.fit(X_train_scaled, y_train)
        model_name = "XGBoost"
    else:
        print("\nTraining Random Forest model...")
        # Better hyperparameters
        model = RandomForestClassifier(
            n_estimators=200,      # More trees (was 100)
            max_depth=25,          # Deeper trees (was 20)
            min_samples_split=5,   # Regularization
            min_samples_leaf=2,    # Regularization
            max_features='sqrt',   # Feature sampling
            random_state=42,
            n_jobs=-1,
            class_weight='balanced' if use_class_weights else None
        )
        model.fit(X_train_scaled, y_train)
        model_name = "RandomForest"
    
    # Evaluate
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)
    
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    train_f1 = f1_score(y_train, y_train_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    
    print(f"\n{'='*60}")
    print(f"{model_name} Model Results:")
    print(f"{'='*60}")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy:     {test_accuracy:.4f}")
    print(f"\nTraining F1 Score (weighted): {train_f1:.4f}")
    print(f"Test F1 Score (weighted):     {test_f1:.4f}")
    
    print(f"\n{'='*60}")
    print("Detailed Classification Report (Test Set):")
    print(f"{'='*60}")
    print(classification_report(
        y_test, y_test_pred,
        target_names=[reverse_emotion_map[i] for i in range(8)],
        digits=4
    ))
    
    # Save model and scaler
    os.makedirs('models_improved', exist_ok=True)
    joblib.dump(model, 'models_improved/emotion_model.pkl')
    joblib.dump(scaler, 'models_improved/scaler.pkl')
    joblib.dump(reverse_emotion_map, 'models_improved/emotion_map.pkl')
    
    print("\nModel saved successfully!")
    print("Files saved:")
    print("  - models_improved/emotion_model.pkl")
    print("  - models_improved/scaler.pkl")
    print("  - models_improved/emotion_map.pkl")

if __name__ == "__main__":
    # Try XGBoost - often performs better than RandomForest
    print("Training with XGBoost...")
    train_model(use_xgboost=True, use_class_weights=True)

