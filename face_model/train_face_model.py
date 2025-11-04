"""
Face Emotion Model Training
Trains EfficientNetB0 for facial emotion recognition on FER2013
"""
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import yaml

# Load config
with open('config/datasets.yaml', 'r') as f:
    config = yaml.safe_load(f)

EMOTIONS = config['face']['classes']
IMG_SIZE = tuple(config['face']['image_size'])
BATCH_SIZE = 32
EPOCHS = 50

def create_model(num_classes=7):
    """Create EfficientNetB0 model for emotion classification"""
    # Load pre-trained EfficientNetB0
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(48, 48, 3)
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    return model, base_model

def prepare_data():
    """Prepare FER2013 dataset"""
    print("📊 Loading FER2013 dataset...")
    
    # Data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        validation_split=0.2
    )
    
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load from directory (assumes FER2013 is organized in folders)
    data_dir = config['face']['path']
    
    if not os.path.exists(data_dir):
        print(f"⚠️  Dataset not found at {data_dir}")
        print("   Please download FER2013 using cli/download_datasets.py")
        return None, None, None
    
    train_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        color_mode='rgb'
    )
    
    val_generator = train_datagen.flow_from_directory(
        os.path.join(data_dir, 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        color_mode='rgb'
    )
    
    test_generator = test_datagen.flow_from_directory(
        os.path.join(data_dir, 'test'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        color_mode='rgb'
    )
    
    return train_generator, val_generator, test_generator

def train():
    """Train face emotion model"""
    print("🚀 Starting Face Emotion Model Training")
    print("=" * 60)
    
    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU detected: {gpus}")
    else:
        print("⚠️  No GPU detected, using CPU")
    
    # Prepare data
    train_gen, val_gen, test_gen = prepare_data()
    if train_gen is None:
        return
    
    # Create model
    print("\n🏗️  Building EfficientNetB0 model...")
    model, base_model = create_model(num_classes=len(EMOTIONS))
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(model.summary())
    
    # Callbacks
    checkpoint_dir = 'face_model/checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    callbacks = [
        ModelCheckpoint(
            os.path.join(checkpoint_dir, 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
    ]
    
    # Train
    print("\n🎯 Training model (Phase 1: Transfer Learning)...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=20,
        callbacks=callbacks
    )
    
    # Fine-tune
    print("\n🎯 Fine-tuning model (Phase 2: Unfreezing layers)...")
    base_model.trainable = True
    
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history_fine = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=30,
        initial_epoch=20,
        callbacks=callbacks
    )
    
    # Evaluate
    if test_gen:
        print("\n📊 Evaluating on test set...")
        test_loss, test_acc = model.evaluate(test_gen)
        print(f"Test Accuracy: {test_acc * 100:.2f}%")
    
    # Save final model
    model.save(os.path.join(checkpoint_dir, 'final_model.h5'))
    print(f"\n✓ Model saved to {checkpoint_dir}/final_model.h5")

if __name__ == "__main__":
    train()
