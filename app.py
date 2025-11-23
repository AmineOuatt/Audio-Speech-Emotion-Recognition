"""
GUI Application for Audio Speech Emotion Recognition
"""
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import librosa  # pyright: ignore[reportMissingImports]
import numpy as np  # pyright: ignore[reportMissingImports]
import joblib  # pyright: ignore[reportMissingImports]
import pygame  # pyright: ignore[reportMissingImports]
import warnings
warnings.filterwarnings('ignore')

class EmotionRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Audio Speech Emotion Recognition")
        self.root.geometry("700x650")
        self.root.resizable(True, True)
        
        # Initialize pygame mixer for audio playback
        pygame.mixer.init()
        
        # Load model
        self.model = None
        self.scaler = None
        self.emotion_map = None
        self.current_audio_path = None
        
        self.load_model()
        self.create_widgets()
        
    def load_model(self):
        """Load the trained model and scaler"""
        try:
            if os.path.exists('models/emotion_model.pkl'):
                self.model = joblib.load('models/emotion_model.pkl')
                self.scaler = joblib.load('models/scaler.pkl')
                self.emotion_map = joblib.load('models/emotion_map.pkl')
                print("Model loaded successfully!")
            else:
                messagebox.showerror(
                    "Model Not Found",
                    "Model not found. Please run train_model.py first to train the model."
                )
        except Exception as e:
            messagebox.showerror("Error", f"Error loading model: {e}")
    
    def extract_features(self, audio_path):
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
    
    def select_audio(self):
        """Select audio file from test folder"""
        test_dir = 'Test'
        
        if not os.path.exists(test_dir):
            messagebox.showerror("Error", f"Test folder not found: {test_dir}")
            return
        
        # Open file dialog
        audio_path = filedialog.askopenfilename(
            initialdir=test_dir,
            title="Select Audio File",
            filetypes=[("Audio files", "*.wav"), ("All files", "*.*")]
        )
        
        if audio_path:
            self.current_audio_path = audio_path
            filename = os.path.basename(audio_path)
            self.file_label.config(text=f"Selected: {filename}")
            self.predict_button.config(state=tk.NORMAL)
            self.play_button.config(state=tk.NORMAL)
            self.result_label.config(text="")
    
    def play_audio(self):
        """Play the selected audio file"""
        if self.current_audio_path and os.path.exists(self.current_audio_path):
            try:
                # Stop any currently playing audio
                pygame.mixer.music.stop()
                # Load and play
                pygame.mixer.music.load(self.current_audio_path)
                pygame.mixer.music.play()
            except Exception as e:
                messagebox.showerror("Error", f"Error playing audio: {e}")
        else:
            messagebox.showwarning("Warning", "Please select an audio file first.")
    
    def predict_emotion(self):
        """Predict emotion from selected audio"""
        if not self.model or not self.scaler:
            messagebox.showerror("Error", "Model not loaded. Please train the model first.")
            return
        
        if not self.current_audio_path:
            messagebox.showwarning("Warning", "Please select an audio file first.")
            return
        
        try:
            # Extract features
            self.status_label.config(text="Extracting features...")
            self.root.update()
            
            features = self.extract_features(self.current_audio_path)
            
            if features is None:
                messagebox.showerror("Error", "Failed to extract features from audio file.")
                return
            
            # Scale features
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            
            # Predict
            self.status_label.config(text="Predicting emotion...")
            self.root.update()
            
            prediction = self.model.predict(features_scaled)[0]
            emotion = self.emotion_map[prediction]
            
            # Get prediction probabilities
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            # Display result
            self.result_label.config(
                text=f"Predicted Emotion: {emotion.upper()}",
                font=("Arial", 16, "bold"),
                fg="#2E7D32"
            )
            
            # Show probabilities in a formatted way
            prob_text = "Confidence Scores:\n" + "="*40 + "\n"
            # Sort emotions by probability (descending)
            emotion_probs = [(self.emotion_map[i], prob*100) for i, prob in enumerate(probabilities)]
            emotion_probs.sort(key=lambda x: x[1], reverse=True)
            
            for emotion_name, prob in emotion_probs:
                # Create a bar visualization
                bar_length = int(prob / 2)  # Scale bar to fit
                bar = "=" * bar_length
                prob_text += f"{emotion_name.capitalize():12s}: {prob:6.2f}% {bar}\n"
            
            self.prob_text.config(state=tk.NORMAL)
            self.prob_text.delete(1.0, tk.END)
            self.prob_text.insert(1.0, prob_text)
            self.prob_text.config(state=tk.DISABLED)
            self.status_label.config(text="Ready")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error during prediction: {e}")
            self.status_label.config(text="Error occurred")
    
    def create_widgets(self):
        """Create GUI widgets"""
        # Title
        title_label = tk.Label(
            self.root,
            text="Audio Speech Emotion Recognition",
            font=("Arial", 20, "bold"),
            pady=20
        )
        title_label.pack()
        
        # Select audio button
        select_frame = tk.Frame(self.root, pady=20)
        select_frame.pack()
        
        select_button = tk.Button(
            select_frame,
            text="Select Audio File",
            command=self.select_audio,
            font=("Arial", 12),
            bg="#2196F3",
            fg="white",
            padx=20,
            pady=10,
            cursor="hand2"
        )
        select_button.pack()
        
        # File label
        self.file_label = tk.Label(
            self.root,
            text="No file selected",
            font=("Arial", 10),
            fg="gray",
            pady=10
        )
        self.file_label.pack()
        
        # Play and Predict buttons frame
        button_frame = tk.Frame(self.root, pady=20)
        button_frame.pack()
        
        self.play_button = tk.Button(
            button_frame,
            text="▶ Play Audio",
            command=self.play_audio,
            font=("Arial", 12),
            bg="#4CAF50",
            fg="white",
            padx=20,
            pady=10,
            cursor="hand2",
            state=tk.DISABLED
        )
        self.play_button.pack(side=tk.LEFT, padx=10)
        
        self.predict_button = tk.Button(
            button_frame,
            text="Predict Emotion",
            command=self.predict_emotion,
            font=("Arial", 12),
            bg="#FF9800",
            fg="white",
            padx=20,
            pady=10,
            cursor="hand2",
            state=tk.DISABLED
        )
        self.predict_button.pack(side=tk.LEFT, padx=10)
        
        # Result label
        self.result_label = tk.Label(
            self.root,
            text="",
            font=("Arial", 18, "bold"),
            pady=15
        )
        self.result_label.pack()
        
        # Probability frame with scrollable text
        prob_frame = tk.Frame(self.root)
        prob_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        prob_title = tk.Label(
            prob_frame,
            text="Emotion Confidence Scores",
            font=("Arial", 12, "bold"),
            pady=5
        )
        prob_title.pack()
        
        # Text widget with scrollbar for probabilities
        text_frame = tk.Frame(prob_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.prob_text = tk.Text(
            text_frame,
            font=("Consolas", 11),
            wrap=tk.NONE,
            yscrollcommand=scrollbar.set,
            height=10,
            width=50,
            bg="#F5F5F5",
            relief=tk.SUNKEN,
            borderwidth=2
        )
        self.prob_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.prob_text.yview)
        
        # Status label
        self.status_label = tk.Label(
            self.root,
            text="Ready",
            font=("Arial", 9),
            fg="gray",
            pady=10
        )
        self.status_label.pack()

def main():
    root = tk.Tk()
    app = EmotionRecognitionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()

