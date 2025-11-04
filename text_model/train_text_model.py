"""
Text Emotion Model Training
Fine-tunes DistilBERT for text-based emotion classification
"""
import os
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# Load config
with open('config/datasets.yaml', 'r') as f:
    config = yaml.safe_load(f)

MAX_LENGTH = config['text']['max_length']
MODEL_NAME = 'distilbert-base-uncased'
BATCH_SIZE = 16
EPOCHS = 5

class EmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def prepare_data():
    """Prepare GoEmotions dataset"""
    print("📊 Preparing GoEmotions dataset...")
    
    try:
        from datasets import load_dataset
        dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
        
        # Map emotions to our target classes
        # This is simplified - actual implementation would need careful mapping
        print("✓ Dataset loaded")
        return dataset
    except Exception as e:
        print(f"⚠️  Error loading dataset: {e}")
        print("   Please run cli/download_datasets.py first")
        return None

def train():
    """Train text emotion model"""
    print("🚀 Starting Text Emotion Model Training")
    print("=" * 60)
    
    # Check GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load tokenizer and model
    print("\n🏗️  Loading DistilBERT model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=7  # 7 mind states
    )
    
    # Prepare data
    dataset = prepare_data()
    
    if dataset is None:
        print("⚠️  Dataset not available, saving model architecture only")
        checkpoint_dir = 'text_model/checkpoints'
        os.makedirs(checkpoint_dir, exist_ok=True)
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
        return
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir='text_model/checkpoints',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='text_model/logs',
        logging_steps=100,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset['train'],
        eval_dataset=dataset['validation'] if 'validation' in dataset else dataset['test'],
    )
    
    # Train
    print("\n🎯 Training model...")
    trainer.train()
    
    # Save
    checkpoint_dir = 'text_model/checkpoints'
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    print(f"\n✓ Model saved to {checkpoint_dir}/")

if __name__ == "__main__":
    train()
