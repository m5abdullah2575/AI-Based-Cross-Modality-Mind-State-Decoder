"""
Voice Emotion Analysis Utilities
Audio preprocessing and feature extraction for emotion detection
"""
import librosa
import numpy as np
import soundfile as sf

class AudioPreprocessor:
    def __init__(self, sample_rate=16000, duration=3.0, n_mels=128):
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mels = n_mels
        self.target_length = int(sample_rate * duration)
    
    def load_audio(self, file_path):
        """Load audio file"""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            return audio
        except Exception as e:
            print(f"Error loading audio: {e}")
            return None
    
    def pad_audio(self, audio):
        """Pad or trim audio to target length"""
        if len(audio) < self.target_length:
            # Pad
            audio = np.pad(audio, (0, self.target_length - len(audio)))
        elif len(audio) > self.target_length:
            # Trim
            audio = audio[:self.target_length]
        return audio
    
    def extract_mel_spectrogram(self, audio):
        """Extract Mel-spectrogram features"""
        # Ensure correct length
        audio = self.pad_audio(audio)
        
        # Compute Mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            fmax=8000
        )
        
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def extract_mfcc(self, audio, n_mfcc=40):
        """Extract MFCC features"""
        audio = self.pad_audio(audio)
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc
        )
        return mfcc
    
    def extract_features(self, audio):
        """Extract comprehensive audio features"""
        audio = self.pad_audio(audio)
        
        # Mel-spectrogram
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # MFCC
        mfcc = self.extract_mfcc(audio)
        
        # Chroma
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate)
        
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        
        # Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate)
        
        return {
            'mel_spectrogram': mel_spec,
            'mfcc': mfcc,
            'chroma': chroma,
            'zcr': zcr,
            'spectral_centroid': spectral_centroid,
            'spectral_rolloff': spectral_rolloff
        }
    
    def preprocess_for_model(self, audio):
        """Preprocess audio for model input (Mel-spectrogram)"""
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # Normalize
        mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)
        
        # Add channel dimension for CNN
        mel_spec = np.expand_dims(mel_spec, axis=-1)
        mel_spec = np.expand_dims(mel_spec, axis=0)
        
        return mel_spec

def record_audio(duration=3, sample_rate=16000):
    """Record audio from microphone"""
    try:
        import pyaudio
        
        p = pyaudio.PyAudio()
        
        print(f"🎤 Recording for {duration} seconds...")
        
        stream = p.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=sample_rate,
            input=True,
            frames_per_buffer=1024
        )
        
        frames = []
        for _ in range(0, int(sample_rate / 1024 * duration)):
            data = stream.read(1024)
            frames.append(np.frombuffer(data, dtype=np.float32))
        
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        audio = np.concatenate(frames)
        print("✓ Recording complete")
        
        return audio
    except Exception as e:
        print(f"Error recording audio: {e}")
        return None
