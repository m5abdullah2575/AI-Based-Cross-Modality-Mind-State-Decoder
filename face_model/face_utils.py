"""
Face Emotion Analysis Utilities
Preprocessing and helper functions for facial emotion detection
"""
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array

class FacePreprocessor:
    def __init__(self, target_size=(48, 48)):
        self.target_size = target_size
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
    
    def detect_face(self, frame):
        """Detect face in frame and return cropped face region"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        if len(faces) > 0:
            # Get largest face
            (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y+h, x:x+w]
            return face_roi, (x, y, w, h)
        return None, None
    
    def preprocess_face(self, face_img):
        """Preprocess face image for model input"""
        if face_img is None:
            return None
        
        # Resize to target size
        face_resized = cv2.resize(face_img, self.target_size)
        
        # Convert to array and normalize
        face_array = img_to_array(face_resized)
        face_array = np.expand_dims(face_array, axis=0)
        face_array = face_array / 255.0
        
        return face_array
    
    def preprocess_frame(self, frame):
        """Detect and preprocess face from webcam frame"""
        face_roi, bbox = self.detect_face(frame)
        if face_roi is not None:
            processed = self.preprocess_face(face_roi)
            return processed, bbox
        return None, None

def draw_emotion_label(frame, emotion, confidence, bbox):
    """Draw emotion label and bounding box on frame"""
    if bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        label = f"{emotion}: {confidence:.2f}%"
        cv2.putText(
            frame, label, (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
        )
    return frame
