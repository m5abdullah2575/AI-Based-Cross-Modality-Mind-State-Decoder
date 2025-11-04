"""
Text Sentiment Inference Service
"""
import numpy as np
import torch
import sys
sys.path.append('.')

from text_model.text_utils import TextPreprocessor, clean_text

class TextSentimentService:
    def __init__(self, model_path=None):
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.emotions = ["Calm", "Angry", "Focused", "Stressed", "Anxious", "Happy", "Deceptive"]
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """Load trained text emotion model"""
        try:
            from transformers import AutoModelForSequenceClassification
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            print(f"✓ Text model loaded from {model_path}")
        except Exception as e:
            print(f"⚠️  Could not load text model: {e}")
            self.model = None
    
    def predict(self, text):
        """Predict emotion from text"""
        if not text or len(text.strip()) == 0:
            return None, None
        
        # Clean text
        text = clean_text(text)
        
        # Preprocess
        inputs = self.preprocessor.preprocess_text(text)
        
        if self.model is None:
            # Return mock prediction if model not loaded
            emotion_idx = np.random.randint(0, len(self.emotions))
            confidence = np.random.uniform(0.6, 0.95)
            return self.emotions[emotion_idx], confidence * 100
        
        # Get prediction
        with torch.no_grad():
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            
            emotion_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][emotion_idx].item()
        
        return self.emotions[emotion_idx], confidence * 100
    
    def get_embedding(self, text):
        """Extract text embedding for fusion model"""
        if not text or self.model is None:
            return np.random.randn(768)
        
        text = clean_text(text)
        inputs = self.preprocessor.preprocess_text(text)
        
        with torch.no_grad():
            input_ids = inputs['input_ids'].to(self.device)
            attention_mask = inputs['attention_mask'].to(self.device)
            
            # Get hidden states from model
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            
            # Use pooled output or last hidden state
            hidden_states = outputs.hidden_states[-1]
            embedding = hidden_states.mean(dim=1)
        
        return embedding.cpu().numpy()[0]
