"""
Multi-Modal Fusion Network
Combines Face, Voice, and Text embeddings to predict mind states
"""
import torch
import torch.nn as nn
import yaml

# Load config
with open('config/datasets.yaml', 'r') as f:
    config = yaml.safe_load(f)

FACE_DIM = config['fusion']['embedding_dims']['face']
VOICE_DIM = config['fusion']['embedding_dims']['voice']
TEXT_DIM = config['fusion']['embedding_dims']['text']
NUM_CLASSES = len(config['fusion']['mind_states'])

class FusionNetwork(nn.Module):
    def __init__(self, face_dim=1280, voice_dim=768, text_dim=768, num_classes=7):
        super(FusionNetwork, self).__init__()
        
        # Calculate total embedding dimension
        total_dim = face_dim + voice_dim + text_dim
        
        # Fusion layers
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, num_classes)
        )
    
    def forward(self, face_emb, voice_emb, text_emb):
        """
        Forward pass
        Args:
            face_emb: Face embeddings (batch, face_dim)
            voice_emb: Voice embeddings (batch, voice_dim)
            text_emb: Text embeddings (batch, text_dim)
        Returns:
            logits: Class logits (batch, num_classes)
        """
        # Concatenate all embeddings
        combined = torch.cat([face_emb, voice_emb, text_emb], dim=1)
        
        # Pass through fusion network
        logits = self.fusion(combined)
        
        return logits

class FusionTrainer:
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    
    def train_step(self, face_emb, voice_emb, text_emb, labels):
        """Single training step"""
        self.model.train()
        self.optimizer.zero_grad()
        
        # Move to device
        face_emb = face_emb.to(self.device)
        voice_emb = voice_emb.to(self.device)
        text_emb = text_emb.to(self.device)
        labels = labels.to(self.device)
        
        # Forward pass
        logits = self.model(face_emb, voice_emb, text_emb)
        loss = self.criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(self, dataloader):
        """Evaluate model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                face_emb, voice_emb, text_emb, labels = batch
                
                face_emb = face_emb.to(self.device)
                voice_emb = voice_emb.to(self.device)
                text_emb = text_emb.to(self.device)
                labels = labels.to(self.device)
                
                logits = self.model(face_emb, voice_emb, text_emb)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def save_model(self, path):
        """Save model checkpoint"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def load_model(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

def create_fusion_model():
    """Create fusion network model"""
    model = FusionNetwork(
        face_dim=FACE_DIM,
        voice_dim=VOICE_DIM,
        text_dim=TEXT_DIM,
        num_classes=NUM_CLASSES
    )
    return model
