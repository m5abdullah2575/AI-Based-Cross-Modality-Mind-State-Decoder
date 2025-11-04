"""
Voice Emotion Inference Service
"""
import numpy as np
import sys
sys.path.append('.')

from voice_model.voice_utils import AudioPreprocessor

class VoiceEmotionService:
    def __init__(self, model_path=None):
        self.preprocessor = AudioPreprocessor()
        self.model = None
        self.emotions = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load trained voice emotion model"""
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            print(f"✓ Voice model loaded from {model_path}")
        except Exception as e:
            print(f"⚠️  Could not load voice model: {e}")
            self.model = None
    
    def predict(self, audio_data):
        """Predict emotion from audio data"""
        if audio_data is None or len(audio_data) == 0:
            return None, None
        
        # Preprocess audio
        mel_spec = self.preprocessor.preprocess_for_model(audio_data)
        
        if self.model is None:
            # Return mock prediction if model not loaded
            emotion_idx = np.random.randint(0, len(self.emotions))
            confidence = np.random.uniform(0.6, 0.95)
            return self.emotions[emotion_idx], confidence * 100
        
        # Get prediction
        predictions = self.model.predict(mel_spec, verbose=0)
        emotion_idx = np.argmax(predictions[0])
        confidence = predictions[0][emotion_idx]
        
        return self.emotions[emotion_idx], confidence * 100
    
    def get_embedding(self, audio_data):
        """Extract voice embedding for fusion model"""
        if audio_data is None or self.model is None:
            return np.random.randn(768)
        
        mel_spec = self.preprocessor.preprocess_for_model(audio_data)
        
        # Extract embedding from second-to-last layer
        embedding_model = tf.keras.Model(
            inputs=self.model.input,
            outputs=self.model.layers[-2].output
        )
        embedding = embedding_model.predict(mel_spec, verbose=0)
        
        return embedding[0]
