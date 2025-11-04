"""
Fusion Inference Service
Combines all modality predictions into final mind state
"""
import numpy as np
import torch
import sys
sys.path.append('.')

from fusion_model.fusion_network import FusionNetwork

class FusionService:
    def __init__(self, model_path=None):
        self.model = None
        self.mind_states = ["Calm", "Angry", "Focused", "Stressed", "Anxious", "Happy", "Deceptive"]
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load trained fusion model"""
        try:
            self.model = FusionNetwork()
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
            print(f"✓ Fusion model loaded from {model_path}")
        except Exception as e:
            print(f"⚠️  Could not load fusion model: {e}")
            self.model = None
    
    def predict(self, face_embedding, voice_embedding, text_embedding):
        """Predict mind state from all modality embeddings"""
        if self.model is None:
            # Return mock prediction
            state_idx = np.random.randint(0, len(self.mind_states))
            confidence = np.random.uniform(0.65, 0.95)
            return self.mind_states[state_idx], confidence * 100
        
        # Convert to tensors
        face_emb = torch.tensor(face_embedding, dtype=torch.float32).unsqueeze(0).to(self.device)
        voice_emb = torch.tensor(voice_embedding, dtype=torch.float32).unsqueeze(0).to(self.device)
        text_emb = torch.tensor(text_embedding, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            logits = self.model(face_emb, voice_emb, text_emb)
            probabilities = torch.softmax(logits, dim=1)
            
            state_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][state_idx].item()
        
        return self.mind_states[state_idx], confidence * 100
    
    def predict_with_voting(self, face_pred, voice_pred, text_pred):
        """
        Simple voting-based fusion (fallback when fusion model not available)
        """
        # Map individual predictions to mind states
        predictions = []
        
        if face_pred:
            predictions.append(self._map_face_to_mindstate(face_pred))
        if voice_pred:
            predictions.append(self._map_voice_to_mindstate(voice_pred))
        if text_pred:
            predictions.append(text_pred)  # Text already predicts mind states
        
        if not predictions:
            return "Unknown", 0.0
        
        # Simple majority voting
        from collections import Counter
        vote_counts = Counter(predictions)
        most_common = vote_counts.most_common(1)[0]
        
        mind_state = most_common[0]
        confidence = (most_common[1] / len(predictions)) * 100
        
        return mind_state, confidence
    
    def _map_face_to_mindstate(self, face_emotion):
        """Map face emotion to mind state"""
        mapping = {
            "Happy": "Happy",
            "Calm": "Calm",
            "Neutral": "Calm",
            "Angry": "Angry",
            "Sad": "Stressed",
            "Fear": "Anxious",
            "Surprise": "Focused",
            "Disgust": "Deceptive"
        }
        return mapping.get(face_emotion, "Calm")
    
    def _map_voice_to_mindstate(self, voice_emotion):
        """Map voice emotion to mind state"""
        mapping = {
            "happy": "Happy",
            "calm": "Calm",
            "neutral": "Calm",
            "angry": "Angry",
            "sad": "Stressed",
            "fearful": "Anxious",
            "surprised": "Focused",
            "disgust": "Deceptive"
        }
        return mapping.get(voice_emotion, "Calm")
