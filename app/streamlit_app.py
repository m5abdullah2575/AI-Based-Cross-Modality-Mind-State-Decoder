"""
AI-Based Cross-Modality Mind State Decoder
Real-time Streamlit Application
"""
import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import services
from app.services.face import FaceEmotionService
from app.services.voice import VoiceEmotionService
from app.services.text import TextSentimentService
from app.services.fusion import FusionService
from app.hardware.arduino import ArduinoLEDController

# Page configuration
st.set_page_config(
    page_title="Mind State Decoder",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .status-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .stButton>button {
        width: 100%;
        background-color: #667eea;
        color: white;
        font-size: 1.1rem;
        padding: 0.75rem;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'face_service' not in st.session_state:
    st.session_state.face_service = FaceEmotionService()
if 'voice_service' not in st.session_state:
    st.session_state.voice_service = VoiceEmotionService()
if 'text_service' not in st.session_state:
    st.session_state.text_service = TextSentimentService()
if 'fusion_service' not in st.session_state:
    st.session_state.fusion_service = FusionService()
if 'arduino' not in st.session_state:
    try:
        st.session_state.arduino = ArduinoLEDController()
    except:
        st.session_state.arduino = None
if 'prediction_history' not in st.session_state:
    st.session_state.prediction_history = []

# Mind state colors
MIND_STATE_COLORS = {
    "Calm": "#00FF00",
    "Happy": "#FFFF00",
    "Focused": "#0000FF",
    "Stressed": "#FFA500",
    "Anxious": "#800080",
    "Angry": "#FF0000",
    "Deceptive": "#FF00FF"
}

def display_header():
    """Display application header"""
    st.markdown('<p class="main-header">🧠 AI-Based Cross-Modality Mind State Decoder</p>', unsafe_allow_html=True)
    st.markdown("---")

def process_webcam_frame(frame):
    """Process webcam frame for face emotion"""
    face_service = st.session_state.face_service
    emotion, confidence, bbox = face_service.predict(frame)
    
    if emotion and bbox:
        # Draw bounding box
        x, y, w, h = bbox
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{emotion}: {confidence:.1f}%", (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    return frame, emotion, confidence

def update_led(mind_state):
    """Update Arduino LED ring"""
    if st.session_state.arduino and mind_state in MIND_STATE_COLORS:
        st.session_state.arduino.set_mind_state(mind_state)

def main():
    display_header()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Controls")
        
        mode = st.radio(
            "Select Mode",
            ["Real-Time Webcam", "Upload Image/Video", "Text Analysis Only"],
            index=0
        )
        
        st.markdown("---")
        st.subheader("🔧 Settings")
        
        use_fusion = st.checkbox("Use Fusion Model", value=False, 
                                help="Combine all modalities (requires trained fusion model)")
        
        show_individual = st.checkbox("Show Individual Predictions", value=True)
        
        arduino_enabled = st.checkbox("Arduino LED Control", value=bool(st.session_state.arduino))
        
        st.markdown("---")
        st.subheader("📊 About")
        st.info("""
        This system analyzes:
        - 😊 **Face**: Facial expressions
        - 🎤 **Voice**: Vocal emotions  
        - 📝 **Text**: Sentiment analysis
        
        **Mind States**: Calm, Happy, Focused, Stressed, Anxious, Angry, Deceptive
        """)
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if mode == "Real-Time Webcam":
            st.subheader("📹 Live Webcam Feed")
            
            # Webcam capture
            run_webcam = st.checkbox("Start Webcam", value=False)
            
            if run_webcam:
                stframe = st.empty()
                cap = cv2.VideoCapture(0)
                
                if not cap.isOpened():
                    st.error("⚠️ Could not access webcam. Please check permissions.")
                else:
                    while run_webcam:
                        ret, frame = cap.read()
                        if not ret:
                            st.error("Failed to capture frame")
                            break
                        
                        # Process frame
                        processed_frame, emotion, confidence = process_webcam_frame(frame)
                        
                        # Display
                        stframe.image(processed_frame, channels="BGR", use_container_width=True)
                        
                        # Update predictions in col2
                        if emotion:
                            with col2:
                                st.markdown("### 🎯 Current Prediction")
                                st.markdown(f"""
                                <div class="status-box" style="background-color: {MIND_STATE_COLORS.get(emotion, '#CCCCCC')}; color: white;">
                                    {emotion}
                                </div>
                                """, unsafe_allow_html=True)
                                st.metric("Confidence", f"{confidence:.1f}%")
                        
                        time.sleep(0.03)  # ~30 FPS
                    
                    cap.release()
        
        elif mode == "Upload Image/Video":
            st.subheader("📤 Upload Media")
            
            uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])
            
            if uploaded_file:
                image = Image.open(uploaded_file)
                frame = np.array(image)
                
                # Convert RGB to BGR for OpenCV
                if len(frame.shape) == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                processed_frame, emotion, confidence = process_webcam_frame(frame)
                
                # Convert back to RGB for display
                display_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                st.image(display_frame, use_container_width=True)
                
                if emotion:
                    with col2:
                        st.markdown("### 🎯 Prediction")
                        st.markdown(f"""
                        <div class="status-box" style="background-color: {MIND_STATE_COLORS.get(emotion, '#CCCCCC')}; color: white;">
                            {emotion}
                        </div>
                        """, unsafe_allow_html=True)
                        st.metric("Confidence", f"{confidence:.1f}%")
                        
                        if arduino_enabled:
                            update_led(emotion)
        
        else:  # Text Analysis Only
            st.subheader("📝 Text Sentiment Analysis")
            
            text_input = st.text_area("Enter text to analyze:", 
                                     placeholder="Type or paste your text here...",
                                     height=150)
            
            if st.button("Analyze Text"):
                if text_input:
                    text_service = st.session_state.text_service
                    emotion, confidence = text_service.predict(text_input)
                    
                    if emotion:
                        with col2:
                            st.markdown("### 🎯 Text Sentiment")
                            st.markdown(f"""
                            <div class="status-box" style="background-color: {MIND_STATE_COLORS.get(emotion, '#CCCCCC')}; color: white;">
                                {emotion}
                            </div>
                            """, unsafe_allow_html=True)
                            st.metric("Confidence", f"{confidence:.1f}%")
                            
                            if arduino_enabled:
                                update_led(emotion)
                else:
                    st.warning("Please enter some text to analyze.")
    
    with col2:
        st.markdown("### 📈 Prediction History")
        
        if st.session_state.prediction_history:
            for i, pred in enumerate(st.session_state.prediction_history[-5:]):
                st.text(f"{i+1}. {pred['state']} ({pred['confidence']:.1f}%)")
        else:
            st.info("No predictions yet")
        
        if st.button("Clear History"):
            st.session_state.prediction_history = []
            st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        Built with ❤️ using TensorFlow, PyTorch, Transformers, and Streamlit<br>
        Multi-Modal AI | Face + Voice + Text Analysis
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
