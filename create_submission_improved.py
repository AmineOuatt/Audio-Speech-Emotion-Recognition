"""
Create submission file for Kaggle competition (Improved Version)
Uses the improved model with same features as original but better hyperparameters
"""
import os
import pandas as pd
import numpy as np
import librosa
import joblib
import warnings
warnings.filterwarnings('ignore')

def extract_features(audio_path):
    """Extract audio features using librosa - SAME AS ORIGINAL"""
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

def create_submission():
    """Create submission CSV file with predictions"""
    print("="*60)
    print("Creating Submission File (Improved Version)")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists('models_improved/emotion_model.pkl'):
        print("ERROR: Model not found!")
        print("Please run train_model_improved.py first to train the model.")
        return
    
    # Load model and scaler
    print("Loading model...")
    model = joblib.load('models_improved/emotion_model.pkl')
    scaler = joblib.load('models_improved/scaler.pkl')
    reverse_emotion_map = joblib.load('models_improved/emotion_map.pkl')
    
    print(f"\nAvailable emotion classes: {sorted(reverse_emotion_map.keys())}")
    
    # Load test CSV
    print("Loading test data...")
    test_df = pd.read_csv('test.csv')
    print(f"Total test files: {len(test_df)}")
    
    # Extract features and make predictions
    predictions = []
    test_dir = 'Test'
    
    print("\nProcessing test files...")
    for idx, row in test_df.iterrows():
        audio_file = os.path.join(test_dir, row['Filename'])
        
        if os.path.exists(audio_file):
            features = extract_features(audio_file)
            if features is not None:
                # Scale features
                features_scaled = scaler.transform(features.reshape(1, -1))
                # Predict
                prediction = model.predict(features_scaled)[0]
                # Safety check
                if prediction in reverse_emotion_map:
                    emotion = reverse_emotion_map[prediction]
                else:
                    print(f"Warning: Prediction {prediction} not in emotion map, using 'neutral'")
                    emotion = 'neutral'
                predictions.append(emotion)
            else:
                predictions.append('neutral')
                print(f"Warning: Failed to extract features for {row['Filename']}, using 'neutral'")
        else:
            predictions.append('neutral')
            print(f"Warning: File not found: {audio_file}, using 'neutral'")
        
        if (idx + 1) % 50 == 0:
            print(f"Processed {idx + 1}/{len(test_df)} files...")
    
    # Create submission DataFrame
    submission_df = pd.DataFrame({
        'Id': test_df['Id'],
        'Label': predictions
    })
    
    # Save submission file
    submission_file = 'submission_improved.csv'
    submission_df.to_csv(submission_file, index=False)
    
    print(f"\n{'='*60}")
    print(f"Submission file created: {submission_file}")
    print(f"Total predictions: {len(submission_df)}")
    print(f"{'='*60}")
    
    # Show prediction distribution
    print("\nPrediction distribution:")
    print(submission_df['Label'].value_counts().sort_index())
    
    print(f"\nSubmission file saved as: {submission_file}")
    print("You can now upload this file to Kaggle!")

if __name__ == "__main__":
    create_submission()

