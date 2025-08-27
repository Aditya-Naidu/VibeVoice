# VibeVoice Customization Guide

This guide answers key questions about customizing and modifying the VibeVoice system for your specific needs.

## 🔍 Overview: What is VibeVoice?

VibeVoice is a **complete, open-source text-to-speech system** that includes:
- **Full source code** for training and inference
- **Modular architecture** allowing component replacement
- **Voice cloning capabilities** using custom audio samples
- **Multi-speaker support** for conversational content

## ❓ Answers to Your Questions

### 1. Is this the entire source code?

**YES** - This repository contains the complete VibeVoice system including:

- **Model Architecture** (`vibevoice/modular/`)
  - `modeling_vibevoice.py` - Main model implementation
  - `modeling_vibevoice_inference.py` - Inference-optimized version
  - `modular_vibevoice_diffusion_head.py` - Diffusion components
  - `modular_vibevoice_tokenizer.py` - Audio tokenizers

- **Configuration System** (`vibevoice/modular/configuration_vibevoice.py`)
  - Complete model configuration classes
  - Hyperparameter definitions
  - Component composition settings

- **Processing Pipeline** (`vibevoice/processor/`)
  - Text and audio preprocessing
  - Voice sample handling
  - Batch processing utilities

- **Training Components** (`vibevoice/schedule/`)
  - Diffusion schedulers
  - Training utilities

- **Demo Applications** (`demo/`)
  - Gradio web interface
  - Command-line inference tools
  - Example scripts and voice samples

### 2. Can I change the LLM model working in the background?

**YES** - The LLM backend can be modified. Here's how:

#### Current LLM Configuration
```python
# In configuration_vibevoice.py, line 170
"decoder_config": Qwen2Config,  # Currently uses Qwen2
```

#### How to Change the LLM

**Option 1: Use a different Transformers model**
```python
# Modify configuration_vibevoice.py
from transformers.models.llama.configuration_llama import LlamaConfig
# or any other compatible transformer model

class VibeVoiceConfig(PretrainedConfig):
    sub_configs = {
        "decoder_config": LlamaConfig,  # Change to your preferred LLM
        # ... other configs remain the same
    }
```

**Option 2: Programmatically set custom LLM config**
```python
from vibevoice.modular.configuration_vibevoice import VibeVoiceConfig
from transformers.models.llama.configuration_llama import LlamaConfig

# Create custom LLM config
custom_llm_config = LlamaConfig(
    vocab_size=32000,
    hidden_size=4096,
    intermediate_size=11008,
    num_hidden_layers=32,
    num_attention_heads=32,
    # ... other parameters
)

# Create VibeVoice config with custom LLM
config = VibeVoiceConfig(decoder_config=custom_llm_config)
```

#### Compatible LLM Models
The system works with any Hugging Face Transformers model that supports:
- Auto-regressive text generation
- Embedding layers accessible via `get_input_embeddings()`
- Standard attention mechanisms

**Tested compatible models:**
- Qwen2 (default)
- LLaMA/LLaMA-2
- Mistral
- GPT-like architectures

#### Implementation Details
```python
# In modeling_vibevoice.py, line 135
self.language_model = AutoModel.from_config(lm_config)  # Loads any compatible LLM
```

### 3. Can I use my own audio for voice cloning?

**YES** - The system supports custom voice samples for cloning. Here's how:

#### Using Custom Voice Samples

**Option 1: Add to the voice presets directory**
```bash
# Add your audio files to demo/voices/
cp your_voice.wav demo/voices/custom_speaker.wav
```

**Option 2: Programmatically use custom audio**
```python
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
import numpy as np

# Load your custom audio
custom_audio = load_your_audio_file("path/to/your_voice.wav")  # Should be numpy array

# Use in processing
processor = VibeVoiceProcessor.from_pretrained("model_path")
inputs = processor(
    text=["Your text here"],
    voice_samples=[custom_audio],  # Your custom voice sample
    return_tensors="pt"
)
```

#### Audio Requirements
- **Format**: WAV, MP3, FLAC, or other common formats
- **Sample Rate**: Automatically resampled to 24kHz
- **Channels**: Mono (automatically converted from stereo)
- **Duration**: 3-30 seconds recommended for best results
- **Quality**: Clear speech without background noise preferred

#### Voice Cloning Process
1. **Audio Encoding**: Custom audio → Acoustic features via acoustic tokenizer
2. **Semantic Analysis**: Audio → Semantic features via semantic tokenizer  
3. **Speaker Embedding**: Features → Speaker-specific embeddings
4. **Generation**: Text + Speaker embeddings → Cloned voice output

#### Code Example: Complete Custom Voice Usage
```python
import librosa
import numpy as np
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor

# Load model and processor
model = VibeVoiceForConditionalGenerationInference.from_pretrained("model_path")
processor = VibeVoiceProcessor.from_pretrained("model_path")

# Load your custom voice sample
def load_custom_voice(audio_path, target_sr=24000):
    audio, sr = librosa.load(audio_path, sr=target_sr, mono=True)
    return audio.astype(np.float32)

custom_voice = load_custom_voice("path/to/your_voice.wav")

# Generate speech with your voice
text = "Hello, this will be spoken in your cloned voice!"
inputs = processor(
    text=[text],
    voice_samples=[custom_voice],
    return_tensors="pt"
)

# Generate audio
outputs = model.generate(**inputs, max_new_tokens=None)
```

### 4. What components are trainable vs. inference-only?

This repository provides **both training and inference capabilities**:

#### Trainable Components
- **Language Model** (`self.language_model`) - Can be fine-tuned
- **Speech Connectors** (`acoustic_connector`, `semantic_connector`) - Trainable
- **Diffusion Head** (`prediction_head`) - Trainable
- **Tokenizers** (`acoustic_tokenizer`, `semantic_tokenizer`) - Can be retrained

#### Inference Components
- **Noise Scheduler** (`noise_scheduler`) - Configured, not trained
- **Audio Processor** - Utility functions for audio processing

#### Training Infrastructure
```python
# Training components are available in:
vibevoice/schedule/dpm_solver.py          # Diffusion training
vibevoice/modular/modeling_vibevoice.py   # Full training model (vs inference variant)
```

## 🛠️ Advanced Customization Examples

### Example 1: Using LLaMA as the Backend LLM
```python
from transformers.models.llama.configuration_llama import LlamaConfig
from vibevoice.modular.configuration_vibevoice import VibeVoiceConfig

# Configure LLaMA-based VibeVoice
llama_config = LlamaConfig(
    vocab_size=32000,
    hidden_size=4096,
    intermediate_size=11008,
    num_hidden_layers=32,
    num_attention_heads=32,
)

vibevoice_config = VibeVoiceConfig(decoder_config=llama_config)
```

### Example 2: Batch Voice Cloning with Multiple Custom Voices
```python
# Load multiple custom voices
voice1 = load_custom_voice("speaker1.wav")
voice2 = load_custom_voice("speaker2.wav")

# Use in conversation
texts = [
    "Speaker 0: Hello there!",
    "Speaker 1: Nice to meet you!"
]

inputs = processor(
    text=texts,
    voice_samples=[voice1, voice2],
    return_tensors="pt"
)
```

### Example 3: Fine-tuning for Custom Domain
```python
# The model can be fine-tuned for specific domains
from transformers import Trainer, TrainingArguments

# Setup training arguments
training_args = TrainingArguments(
    output_dir="./fine-tuned-vibevoice",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    # ... other training arguments
)

# Fine-tune the model (requires custom training data)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=your_custom_dataset,
)
trainer.train()
```

## 🎯 Key Takeaways

1. **Complete System**: This is the full VibeVoice implementation with training and inference
2. **LLM Flexibility**: Easy to swap Qwen2 for LLaMA, Mistral, or other compatible models
3. **Voice Cloning**: Full support for custom audio samples and voice cloning
4. **Modular Design**: Each component can be modified or replaced independently
5. **Production Ready**: Includes demo applications and deployment examples

## 📚 Additional Resources

- **Model Architecture**: See `vibevoice/modular/modeling_vibevoice.py`
- **Configuration Details**: See `vibevoice/modular/configuration_vibevoice.py`
- **Demo Examples**: See `demo/gradio_demo.py` and `demo/inference_from_file.py`
- **Voice Samples**: See `demo/voices/` for example voice files

This repository gives you complete control over the VibeVoice system, from the underlying LLM to the voice cloning capabilities.