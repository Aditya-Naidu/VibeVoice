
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
