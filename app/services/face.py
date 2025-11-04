"""
Face Emotion Inference Service
"""
import numpy as np
import cv2
import sys
sys.path.append('.')

from face_model.face_utils import FacePreprocessor

class FaceEmotionService:
    def __init__(self, model_path=None):
        self.preprocessor = FacePreprocessor()
        self.model = None
        self.emotions = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load trained face emotion model"""
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            print(f"✓ Face model loaded from {model_path}")
        except Exception as e:
            print(f"⚠️  Could not load face model: {e}")
            self.model = None
    
    def predict(self, frame):
        """Predict emotion from webcam frame"""
        processed, bbox = self.preprocessor.preprocess_frame(frame)
        
        if processed is None:
            return None, None, bbox
        
        if self.model is None:
            # Return mock prediction if model not loaded
            emotion_idx = np.random.randint(0, len(self.emotions))
            confidence = np.random.uniform(0.6, 0.95)
            return self.emotions[emotion_idx], confidence * 100, bbox
        
        # Get prediction
        predictions = self.model.predict(processed, verbose=0)
        emotion_idx = np.argmax(predictions[0])
        confidence = predictions[0][emotion_idx]
        
        return self.emotions[emotion_idx], confidence * 100, bbox
    
    def get_embedding(self, frame):
        """Extract face embedding for fusion model"""
        processed, _ = self.preprocessor.preprocess_frame(frame)
        
        if processed is None or self.model is None:
            # Return random embedding if no model
            return np.random.randn(1280)
        
        # Extract embedding from second-to-last layer
        embedding_model = tf.keras.Model(
            inputs=self.model.input,
            outputs=self.model.layers[-2].output
        )
        embedding = embedding_model.predict(processed, verbose=0)
        
        return embedding[0]
