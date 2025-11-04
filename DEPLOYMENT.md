# 🚀 Deployment Guide

## Running in Different Environments

### 1. Replit (Cloud Demo/Development)

#### Automatic Setup
The project is pre-configured for Replit. Just click **Run**!

#### Manual Setup
If you need to configure manually:

```bash
# Install dependencies
pip install -r requirements.txt

# Run Streamlit
streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 5000
```

#### Important Notes
- Webcam may not work in Replit's iframe (browser security)
- Arduino serial port not available in cloud environment
- Use "Upload Image" mode for testing in Replit
- Models will use demo/mock predictions if not trained

---

### 2. Local Laptop (Full Training + Inference)

#### Step 1: Environment Setup

**Using Conda (Recommended)**
```bash
# Create environment
conda create -n mindstate python=3.9
conda activate mindstate

# Install dependencies
pip install -r requirements.txt
```

**Using venv**
```bash
# Create environment
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Step 2: Download Datasets

```bash
python cli/download_datasets.py
```

**Manual Download:**

1. **FER2013** (Face Dataset)
   - Go to: https://www.kaggle.com/datasets/msambare/fer2013
   - Download and extract to `datasets/raw/fer2013/`
   - Required structure:
     ```
     datasets/raw/fer2013/
     ├── train/
     │   ├── angry/
     │   ├── happy/
     │   └── ...
     └── test/
         ├── angry/
         ├── happy/
         └── ...
     ```

2. **RAVDESS** (Voice Dataset)
   - Go to: https://zenodo.org/record/1188976
   - Download and extract to `datasets/raw/ravdess/`

3. **GoEmotions** (Text Dataset)
   - Automatically downloaded via HuggingFace
   - Or run: 
     ```python
     from datasets import load_dataset
     dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
     ```

#### Step 3: Train Models

**Face Model** (~2-4 hours on GPU)
```bash
cd face_model
python train_face_model.py
```

**Voice Model** (~1-3 hours on GPU)
```bash
cd voice_model
python train_voice_model.py
```

**Text Model** (~30-60 minutes on GPU)
```bash
cd text_model
python train_text_model.py
```

**Fusion Model** (~30 minutes)
```bash
cd fusion_model
python train.py
```

#### Step 4: Configure Arduino (Optional)

1. Upload Arduino sketch (see `app/hardware/arduino.py` comments)
2. Connect LED ring to Arduino pin 6
3. Connect Arduino via USB
4. Update `config/runtime.yaml`:
   ```yaml
   arduino:
     enabled: true
     port: "/dev/ttyUSB0"  # or "COM3" on Windows
     baud_rate: 9600
   ```

#### Step 5: Run Application

```bash
streamlit run app/streamlit_app.py --server.address 0.0.0.0 --server.port 5000
```

Access at: **http://localhost:5000**

---

### 3. Expo/Presentation Setup

#### Equipment Needed
- Laptop with webcam
- External microphone (optional, for better audio quality)
- Arduino + RGB LED Ring
- USB cables

#### Setup Checklist

✅ **Before Expo:**
1. Train all models on your laptop
2. Test webcam, microphone, and Arduino
3. Ensure models are loaded correctly
4. Test in well-lit environment
5. Practice with demo scenarios

✅ **At Expo:**
1. Connect Arduino LED ring via USB
2. Position LED ring for visibility (behind laptop or on stand)
3. Ensure good lighting for face detection
4. Test microphone levels
5. Have backup demo images/videos ready

✅ **Demo Flow:**
1. Start with "Upload Image" mode to show accuracy
2. Switch to "Real-Time Webcam" for live demo
3. Ask audience member to demonstrate different emotions
4. Show LED ring changing colors
5. Explain multi-modal fusion

#### Troubleshooting at Expo

**Webcam Issues:**
- Check camera permissions in browser
- Use Chrome or Firefox
- Restart application if needed

**Arduino Not Responding:**
- Unplug and replug USB
- Check COM port in Device Manager (Windows)
- Verify baud rate matches (9600)

**Poor Face Detection:**
- Improve lighting
- Face camera directly
- Remove glasses/hats if needed
- Adjust distance from camera

---

### 4. GPU Configuration

#### Check GPU Availability

```python
# TensorFlow
import tensorflow as tf
print("Num GPUs:", len(tf.config.list_physical_devices('GPU')))

# PyTorch
import torch
print("CUDA Available:", torch.cuda.is_available())
print("CUDA Device:", torch.cuda.get_device_name(0))
```

#### Install CUDA (if needed)

**NVIDIA GPU Users:**
1. Install CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
2. Install cuDNN: https://developer.nvidia.com/cudnn
3. Install GPU-enabled packages:
   ```bash
   pip install tensorflow-gpu torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

---

### 5. Performance Optimization

#### For Real-Time Inference:
1. Use GPU if available
2. Reduce face detection interval (process every 5th frame)
3. Use quantized models (TFLite/ONNX)
4. Enable batch processing

#### For Training:
1. Use mixed precision training
2. Increase batch size on GPU
3. Use data augmentation
4. Enable multi-GPU if available

---

### 6. Common Issues

#### Issue: ImportError for packages
**Solution:**
```bash
pip install --upgrade -r requirements.txt
```

#### Issue: Out of memory during training
**Solution:**
- Reduce batch size
- Use smaller model variant
- Free up GPU memory
- Use CPU for some models

#### Issue: Low accuracy
**Solution:**
- Train for more epochs
- Use larger datasets
- Improve data quality
- Use data augmentation
- Train fusion model

#### Issue: Slow inference
**Solution:**
- Use GPU
- Convert to TFLite/ONNX
- Reduce input resolution
- Process fewer frames per second

---

### 7. Environment Variables

Create `.env` file (optional):
```bash
# Dataset paths
FER2013_PATH=datasets/raw/fer2013
RAVDESS_PATH=datasets/raw/ravdess

# Model paths
FACE_MODEL_PATH=face_model/checkpoints/best_model.h5
VOICE_MODEL_PATH=voice_model/checkpoints/best_model.h5
TEXT_MODEL_PATH=text_model/checkpoints
FUSION_MODEL_PATH=fusion_model/checkpoints/fusion_model.pth

# Hardware
ARDUINO_PORT=/dev/ttyUSB0
ARDUINO_ENABLED=true

# Performance
USE_GPU=true
BATCH_SIZE=32
```

---

## Production Deployment

For production deployment (web hosting), consider:

1. **Docker Container**
   - Create Dockerfile with all dependencies
   - Expose port 5000
   - Mount model checkpoints

2. **Cloud Platforms**
   - AWS SageMaker
   - Google Cloud AI Platform
   - Azure ML

3. **Optimization**
   - Use model quantization
   - Implement caching
   - Load balancing for multiple users
   - CDN for static assets

---

## Support

For issues or questions:
1. Check this deployment guide
2. Review README.md
3. Check model training logs
4. Open GitHub issue

---

**Happy Deploying! 🚀**
