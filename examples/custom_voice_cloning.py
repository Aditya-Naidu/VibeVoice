#!/usr/bin/env python3
"""
Example script demonstrating how to use custom audio for voice cloning in VibeVoice
"""

import os
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

def load_custom_audio(audio_path, target_sr=24000):
    """Load and preprocess custom audio for voice cloning"""
    
    print(f"Loading audio from: {audio_path}")
    
    # Load audio file
    try:
        audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        print(f"Original sample rate: {sr} Hz")
        print(f"Audio duration: {len(audio) / sr:.2f} seconds")
        
        # Ensure audio is float32
        audio = audio.astype(np.float32)
        
        # Normalize audio
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio)) * 0.95
            
        print(f"Audio loaded successfully - shape: {audio.shape}")
        return audio
        
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None

def create_voice_samples_directory():
    """Create a directory structure for organizing voice samples"""
    
    voice_dir = Path("./custom_voice_samples")
    voice_dir.mkdir(exist_ok=True)
    
    # Create subdirectories for different speakers
    speakers = ["speaker_1", "speaker_2", "speaker_3", "speaker_4"]
    for speaker in speakers:
        (voice_dir / speaker).mkdir(exist_ok=True)
    
    print(f"Created voice samples directory: {voice_dir}")
    return voice_dir

def validate_audio_requirements(audio, min_duration=1.0, max_duration=30.0, sample_rate=24000):
    """Validate that audio meets requirements for voice cloning"""
    
    print("Validating audio requirements...")
    
    duration = len(audio) / sample_rate
    issues = []
    
    # Check duration
    if duration < min_duration:
        issues.append(f"Audio too short: {duration:.2f}s (minimum: {min_duration}s)")
    elif duration > max_duration:
        issues.append(f"Audio too long: {duration:.2f}s (maximum: {max_duration}s)")
    
    # Check for silence
    rms_energy = np.sqrt(np.mean(audio**2))
    if rms_energy < 0.01:
        issues.append(f"Audio may be too quiet (RMS: {rms_energy:.4f})")
    
    # Check for clipping
    clipped_samples = np.sum(np.abs(audio) > 0.99)
    if clipped_samples > len(audio) * 0.01:  # More than 1% clipped
        issues.append(f"Audio may be clipped ({clipped_samples} samples)")
    
    if issues:
        print("⚠️ Audio validation issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("✅ Audio validation passed")
        return True

def demonstrate_voice_cloning_processor():
    """Demonstrate using custom audio with the VibeVoice processor"""
    
    print("\nDemonstrating voice cloning with processor...")
    
    # Create sample audio (since we don't have real model weights)
    sample_rate = 24000
    duration = 5.0  # 5 seconds
    
    # Generate a simple synthetic voice sample for demonstration
    t = np.linspace(0, duration, int(sample_rate * duration))
    # Mix of different frequencies to simulate speech
    audio_sample = (
        0.3 * np.sin(2 * np.pi * 200 * t) +  # Base frequency
        0.2 * np.sin(2 * np.pi * 400 * t) +  # First harmonic
        0.1 * np.sin(2 * np.pi * 800 * t)    # Second harmonic
    )
    
    # Add some noise and envelope to make it more speech-like
    envelope = np.exp(-t * 0.5) + 0.3
    noise = np.random.normal(0, 0.02, len(audio_sample))
    audio_sample = audio_sample * envelope + noise
    
    # Normalize
    audio_sample = audio_sample / np.max(np.abs(audio_sample)) * 0.8
    
    print(f"Created synthetic voice sample: {audio_sample.shape}")
    
    # Save the sample
    sample_path = "./custom_voice_samples/demo_voice.wav"
    sf.write(sample_path, audio_sample, sample_rate)
    print(f"Saved sample to: {sample_path}")
    
    # Validate the audio
    is_valid = validate_audio_requirements(audio_sample, sample_rate=sample_rate)
    
    if is_valid:
        print("✅ Audio is ready for voice cloning!")
    
    return audio_sample, sample_path

def demonstrate_batch_voice_cloning():
    """Demonstrate using multiple custom voices for multi-speaker generation"""
    
    print("\nDemonstrating batch voice cloning...")
    
    # Create multiple voice samples
    voices = {}
    sample_rate = 24000
    
    # Create different synthetic voices
    voice_configs = [
        {"name": "voice_1", "base_freq": 150, "color": "warm"},      # Lower pitch
        {"name": "voice_2", "base_freq": 200, "color": "bright"},   # Medium pitch  
        {"name": "voice_3", "base_freq": 250, "color": "crisp"},    # Higher pitch
        {"name": "voice_4", "base_freq": 180, "color": "smooth"},   # Medium-low pitch
    ]
    
    for config in voice_configs:
        # Generate unique voice characteristics
        duration = 4.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        base_freq = config["base_freq"]
        audio = (
            0.4 * np.sin(2 * np.pi * base_freq * t) +
            0.3 * np.sin(2 * np.pi * base_freq * 2 * t) +
            0.2 * np.sin(2 * np.pi * base_freq * 3 * t) +
            0.1 * np.random.normal(0, 1, len(t))  # Noise for uniqueness
        )
        
        # Apply different envelopes for different "speaking styles"
        if config["color"] == "warm":
            envelope = np.exp(-t * 0.3) + 0.4
        elif config["color"] == "bright": 
            envelope = np.exp(-t * 0.6) + 0.5
        elif config["color"] == "crisp":
            envelope = np.exp(-t * 0.8) + 0.3
        else:  # smooth
            envelope = np.exp(-t * 0.4) + 0.6
            
        audio = audio * envelope
        audio = audio / np.max(np.abs(audio)) * 0.8
        
        voices[config["name"]] = audio
        
        # Save each voice
        voice_path = f"./custom_voice_samples/{config['name']}.wav"
        sf.write(voice_path, audio, sample_rate)
        print(f"Created {config['name']} ({config['color']}, {base_freq}Hz): {voice_path}")
    
    return voices

def create_usage_example():
    """Create a complete usage example"""
    
    print("\nCreating complete usage example...")
    
    example_code = '''
# Complete example of using custom audio for voice cloning

import numpy as np
import librosa
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference  
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

# 1. Load your custom audio
def load_custom_voice(audio_path, target_sr=24000):
    audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    return audio.astype(np.float32)

# 2. Load model and processor
model_path = "microsoft/VibeVoice-1.5B"  # or your custom model path
model = VibeVoiceForConditionalGenerationInference.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="cuda"
)
processor = VibeVoiceProcessor.from_pretrained(model_path)

# 3. Load your custom voice samples
my_voice = load_custom_voice("path/to/your_voice.wav")
friend_voice = load_custom_voice("path/to/friend_voice.wav")

# 4. Create conversation with custom voices
conversation_script = """
Speaker 0: Hello! This is my cloned voice speaking.
Speaker 1: And this is my friend's voice responding.
Speaker 0: Amazing how natural this sounds!
Speaker 1: Yes, the voice cloning is very impressive.
"""

# 5. Process with custom voices
inputs = processor(
    text=[conversation_script],
    voice_samples=[my_voice, friend_voice],
    return_tensors="pt"
)

# 6. Generate speech with cloned voices
outputs = model.generate(
    **inputs,
    max_new_tokens=None,
    cfg_scale=1.3,
    tokenizer=processor.tokenizer
)

# 7. Save the generated audio
processor.save_audio(
    outputs.audio,
    output_path="./cloned_conversation.wav"
)

print("Conversation with cloned voices saved to cloned_conversation.wav")
'''
    
    # Save the example
    with open("./examples/voice_cloning_example.py", "w") as f:
        f.write(example_code)
    
    print("Complete usage example saved to: ./examples/voice_cloning_example.py")

def main():
    """Main demonstration function"""
    
    print("VibeVoice Custom Audio & Voice Cloning Demo")
    print("=" * 50)
    
    # Create directory structure
    voice_dir = create_voice_samples_directory()
    
    print("\n" + "=" * 50)
    
    # Demonstrate voice cloning with processor
    audio_sample, sample_path = demonstrate_voice_cloning_processor()
    
    print("\n" + "=" * 50)
    
    # Demonstrate batch voice cloning
    voices = demonstrate_batch_voice_cloning()
    
    print("\n" + "=" * 50)
    
    # Create usage example
    create_usage_example()
    
    print("\n" + "=" * 50)
    print("Demo completed!")
    print("\nWhat was created:")
    print(f"- Custom voice samples directory: {voice_dir}")
    print(f"- Demo synthetic voice: ./custom_voice_samples/demo_voice.wav")
    print(f"- Multiple voice samples: {len(voices)} different voices")
    print("- Complete usage example: ./examples/voice_cloning_example.py")
    
    print("\nNext steps:")
    print("1. Replace synthetic samples with your real voice recordings")
    print("2. Ensure audio meets requirements (1-30 seconds, clear speech)")
    print("3. Use the provided example code to clone your voice")
    print("4. Experiment with different CFG scales for voice similarity")

if __name__ == "__main__":
    main()