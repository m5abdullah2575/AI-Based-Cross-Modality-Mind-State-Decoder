# 🧠 AI-Based Cross-Modality Mind State Decoder

A cutting-edge multi-modal AI system that fuses **Face** (video), **Voice** (audio), and **Text** analysis to predict a person's mental state in real-time.

## 🎯 Mind States
- **Calm** 🧘 - Relaxed and peaceful
- **Happy** 😊 - Joyful and positive
- **Focused** 🎯 - Concentrated and attentive
- **Stressed** 😰 - Under pressure or anxious
- **Anxious** 😨 - Worried or nervous
- **Angry** 😠 - Frustrated or angry
- **Deceptive** 🤥 - Potentially dishonest

## 🌟 Features

### Multi-Modal Analysis
1. **Face Emotion Recognition** 😊
   - Uses EfficientNetB0 for facial emotion detection
   - Real-time webcam support
   - Dataset: FER2013

2. **Voice Emotion Recognition** 🎤
   - CNN on Mel-spectrograms
   - Analyzes vocal tone and patterns
   - Dataset: RAVDESS

3. **Text Sentiment Analysis** 📝
   - DistilBERT for NLP
   - Analyzes spoken/written words
   - Dataset: GoEmotions

4. **Fusion Network** 🔗
   - Combines all three modalities
   - Neural network for final prediction
   - Higher accuracy through multi-modal fusion

### Hardware Integration
- **Arduino RGB LED Ring** 💡
  - Changes color based on detected mind state
  - Perfect for expo presentations
  - Serial communication support

## 🚀 Quick Start

### Running in Replit (Demo Mode)
This project is pre-configured for Replit. Simply click the **Run** button!

The Streamlit app will start automatically on port 5000.

### Running on Local Laptop

#### 1. Prerequisites
```bash
# Python 3.8 or higher
python --version

# Install dependencies
pip install -r requirements.txt
```

#### 2. Download Datasets (for training)
```bash
# Run the dataset download utility
python cli/download_datasets.py
```

Follow the instructions to download:
- **FER2013**: Facial expression dataset from Kaggle
- **RAVDESS**: Audio emotion dataset
- **GoEmotions**: Text emotion dataset from HuggingFace

#### 3. Train Models (Optional - for better accuracy)

**Train Face Model:**
```bash
cd face_model
python train_face_model.py
```

**Train Voice Model:**
```bash
cd voice_model
python train_voice_model.py
```

**Train Text Model:**
```bash
cd text_model
python train_text_model.py
```

**Train Fusion Model:**
```bash
cd fusion_model
python train.py
```

#### 4. Run the Streamlit App
```bash
streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 5000
```

Access at: `http://localhost:5000`

## 🔧 Arduino Setup (For LED Ring)

### Hardware Requirements
- Arduino Uno/Nano
- WS2812B RGB LED Ring (12-16 LEDs)
- USB cable

### Arduino Sketch
1. Open Arduino IDE
2. Install `FastLED` library
3. Upload the sketch from `app/hardware/arduino.py` (see comments)
4. Connect LED ring to pin 6

### Configuration
Edit `config/runtime.yaml`:
```yaml
arduino:
  enabled: true
  port: "auto"  # or "/dev/ttyUSB0" or "COM3"
  baud_rate: 9600
```

## 📁 Project Structure

```
project/
│
├── config/                    # Configuration files
│   ├── datasets.yaml         # Dataset configurations
│   └── runtime.yaml          # Runtime settings
│
├── face_model/               # Face emotion analysis
│   ├── train_face_model.py  # Training script
│   ├── face_utils.py        # Preprocessing utilities
│   └── checkpoints/         # Saved models
│
├── voice_model/              # Voice emotion analysis
│   ├── train_voice_model.py # Training script
│   ├── voice_utils.py       # Audio processing
│   └── checkpoints/         # Saved models
│
├── text_model/               # Text sentiment analysis
│   ├── train_text_model.py  # Training script
│   ├── text_utils.py        # Text preprocessing
│   └── checkpoints/         # Saved models
│
├── fusion_model/             # Multi-modal fusion
│   ├── fusion_network.py    # Fusion neural network
│   ├── train.py             # Training script
│   └── checkpoints/         # Saved models
│
├── app/                      # Streamlit application
│   ├── streamlit_app.py     # Main app
│   ├── services/            # Inference services
│   │   ├── face.py
│   │   ├── voice.py
│   │   ├── text.py
│   │   └── fusion.py
│   └── hardware/            # Hardware integration
│       └── arduino.py       # LED controller
│
├── cli/                      # Command-line utilities
│   └── download_datasets.py # Dataset downloader
│
├── datasets/                 # Dataset storage
│   ├── raw/                 # Raw datasets
│   └── processed/           # Processed data
│
└── requirements.txt          # Python dependencies
```

## 🎓 Training Details

### Face Model
- **Architecture**: EfficientNetB0 (pretrained on ImageNet)
- **Input**: 48x48 RGB images
- **Output**: 7 emotion classes
- **Training**: Transfer learning + fine-tuning
- **Expected Accuracy**: 65-70% on FER2013

### Voice Model
- **Architecture**: CNN on Mel-spectrograms
- **Input**: 3-second audio clips
- **Features**: 128 Mel-frequency bins
- **Output**: 8 emotion classes
- **Expected Accuracy**: 60-70% on RAVDESS

### Text Model
- **Architecture**: DistilBERT
- **Input**: Text sequences (max 128 tokens)
- **Output**: 7 mind state classes
- **Training**: Fine-tuning pretrained model
- **Expected Accuracy**: 70-80%

### Fusion Model
- **Input**: Concatenated embeddings (1280 + 768 + 768 = 2816)
- **Architecture**: 
  - Dense(256) → ReLU → Dropout(0.3)
  - Dense(128) → ReLU → Dropout(0.3)
  - Dense(64) → ReLU → Dropout(0.2)
  - Dense(7) → Softmax
- **Expected Accuracy**: 75-85% (better than individual models)

## 💡 Usage Tips

### For Demo/Expo Presentation
1. Use the **Real-Time Webcam** mode
2. Enable **Arduino LED Control**
3. Position the LED ring behind you for dramatic effect
4. Ensure good lighting for face detection

### For Training on Local Machine
1. Download high-quality datasets
2. Use GPU if available (CUDA support)
3. Training time:
   - Face: ~2-4 hours
   - Voice: ~1-3 hours
   - Text: ~30-60 minutes
   - Fusion: ~30 minutes

### For Best Accuracy
1. Train all models on full datasets
2. Use the fusion model (not individual predictions)
3. Ensure good quality input:
   - Clear face visibility
   - Clean audio without background noise
   - Coherent text input

## 🐛 Troubleshooting

### Webcam not working
- Check browser permissions
- Try different browser (Chrome/Firefox work best)
- For Replit: Webcam may not work in iframe preview

### Arduino not connecting
- Check USB connection
- Verify correct COM port in config
- Install Arduino drivers if needed
- Check baud rate matches (9600)

### Models not loading
- Run training scripts first
- Check checkpoint directories exist
- Verify model files are present

### GPU not detected
```python
# Check GPU availability
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))

import torch
print(torch.cuda.is_available())
```

## 📊 Performance

### System Requirements
- **Minimum**: 
  - CPU: 4 cores
  - RAM: 8GB
  - Storage: 5GB
  
- **Recommended**:
  - CPU: 8 cores
  - RAM: 16GB
  - GPU: NVIDIA GTX 1060 or better
  - Storage: 10GB

### Real-Time Performance
- Face inference: ~30 FPS (with GPU)
- Voice inference: ~100ms per 3s clip
- Text inference: ~50ms per sentence
- Fusion: ~10ms

## 🤝 Contributing

Feel free to contribute to this project:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📝 License

This project is open-source and available under the MIT License.

## 🙏 Acknowledgments

- **TensorFlow** & **PyTorch** teams
- **HuggingFace** for transformers
- **Streamlit** for the web framework
- Dataset creators: FER2013, RAVDESS, GoEmotions

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

Built with ❤️ for AI enthusiasts and researchers
# AI-Based-Cross-Modality-Mind-State-Decoder
# AI-Based-Cross-Modality-Mind-State-Decoder
