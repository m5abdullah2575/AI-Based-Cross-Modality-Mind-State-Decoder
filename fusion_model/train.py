"""
Fusion Model Training Script
Trains the multi-modal fusion network
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
import yaml
from fusion_network import create_fusion_model, FusionTrainer

# Load config
with open('config/datasets.yaml', 'r') as f:
    config = yaml.safe_load(f)

BATCH_SIZE = 32
EPOCHS = 50
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class MultiModalDataset(Dataset):
    """Dataset for multi-modal fusion training"""
    def __init__(self, face_embeddings, voice_embeddings, text_embeddings, labels):
        self.face_emb = face_embeddings
        self.voice_emb = voice_embeddings
        self.text_emb = text_embeddings
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return (
            torch.tensor(self.face_emb[idx], dtype=torch.float32),
            torch.tensor(self.voice_emb[idx], dtype=torch.float32),
            torch.tensor(self.text_emb[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long)
        )

def train():
    """Train fusion model"""
    print("🚀 Starting Fusion Model Training")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    
    # Create model
    print("\n🏗️  Building Fusion Network...")
    model = create_fusion_model()
    print(model)
    
    # Initialize trainer
    trainer = FusionTrainer(model, device=DEVICE)
    
    print("\n⚠️  Note: Fusion model training requires pre-extracted embeddings")
    print("   from face, voice, and text models.")
    print("   Run individual modality training first to generate embeddings.")
    
    # Create checkpoint directory
    checkpoint_dir = 'fusion_model/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save model architecture
    torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'fusion_model_init.pth'))
    print(f"\n✓ Model architecture saved to {checkpoint_dir}/")

if __name__ == "__main__":
    train()
