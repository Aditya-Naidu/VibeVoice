# Enhanced VibeVoice Features

This document describes the enhanced features added to VibeVoice, including LLM model switching and custom voice cloning capabilities.

## 🧠 LLM Model Switching

VibeVoice now supports dynamic switching between different Large Language Model (LLM) architectures:

### Supported Models
- **Qwen2** (Default) - Alibaba's Qwen2 model family
- **Llama** - Meta's Llama model family  
- **Mistral** - Mistral AI's model family
- **Gemma** - Google's Gemma model family

### Features
- **Dynamic Model Switching**: Change the underlying LLM without restarting
- **Configurable Hidden Sizes**: Adjust model capacity for performance/quality trade-offs
- **Automatic Connector Updates**: Speech connectors adapt to new model dimensions
- **Configuration Templates**: Generate model config files for different architectures

### Usage

#### CLI Tool
```bash
# List supported models
python vibevoice_cli.py list-models

# Create configuration template
python vibevoice_cli.py create-config --model-type llama --output llama_config.json
```

#### Python API
```python
from vibevoice.modular.model_manager import model_manager
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference

# Load model
model = VibeVoiceForConditionalGenerationInference.from_pretrained("path/to/model")

# Switch to Llama model
model.switch_llm_model("llama", hidden_size=4096)

# Switch to Mistral model with custom settings
model.switch_llm_model("mistral", hidden_size=2048, num_hidden_layers=16)
```

## 🎤 Custom Voice Cloning

Upload and use your own voice samples for speech generation:

### Features
- **Audio Upload**: Support for WAV, MP3, FLAC, OGG formats
- **Voice Validation**: Automatic quality checks and preprocessing
- **Voice Management**: Upload, delete, and organize custom voices
- **Preset Integration**: Mix custom and preset voices in the same conversation

### Voice Requirements
- **Duration**: 3-60 seconds of clear speech
- **Quality**: High-quality audio without background noise
- **Content**: Natural speech, single speaker only
- **Sample Rate**: 8kHz or higher (24kHz recommended)

### Usage

#### CLI Tool
```bash
# Upload a custom voice
python vibevoice_cli.py upload-voice my_voice.wav --name "MyCustomVoice" --description "My personal voice"

# Validate audio file before upload
python vibevoice_cli.py validate-voice audio_sample.wav

# List all voices (preset + custom)
python vibevoice_cli.py list-voices

# Delete a custom voice
python vibevoice_cli.py delete-voice --name "MyCustomVoice"

# Clean up old custom voices
python vibevoice_cli.py cleanup-voices --days 30
```

#### Python API
```python
from vibevoice.modular.voice_manager import voice_manager

# Upload custom voice
success, message, voice_info = voice_manager.upload_custom_voice(
    audio_path="my_voice.wav",
    voice_name="MyVoice",
    description="Custom uploaded voice"
)

# List available voices
voices = voice_manager.get_voice_list()
for voice in voices:
    print(f"{voice.name}: {voice.duration:.1f}s ({'Custom' if voice.is_custom else 'Preset'})")

# Get voice by name
voice_info = voice_manager.get_voice_by_name("MyVoice")
if voice_info:
    print(f"Found voice: {voice_info.file_path}")
```

## 🎙️ Enhanced Gradio Demo

The new enhanced demo provides a complete interface for all features:

### Launch Enhanced Demo
```bash
python demo/enhanced_gradio_demo.py --model_path /path/to/model --share
```

### Features
- **LLM Model Selection**: Dropdown to switch between model architectures
- **Custom Voice Upload**: Direct audio upload with validation
- **Voice Management**: Delete custom voices from the interface
- **Real-time Streaming**: Live audio generation with progress updates
- **Enhanced UI**: Modern interface with better organization

### Interface Sections

#### 🧠 LLM Model Settings
- Current model information display
- Model type selection (Qwen2, Llama, Mistral, Gemma)
- Hidden size adjustment slider
- One-click model switching

#### 🎤 Voice Management
- Audio file upload with drag-and-drop
- Voice name and description input
- Real-time validation feedback
- Custom voice deletion interface

#### 📝 Script Input & Generation
- Enhanced script editor
- Speaker assignment with custom voices
- Advanced generation parameters
- Streaming audio output

## 🛠️ CLI Tool

A comprehensive command-line interface for managing VibeVoice:

```bash
# Show system information
python vibevoice_cli.py info

# Model management
python vibevoice_cli.py list-models
python vibevoice_cli.py create-config --model-type llama

# Voice management  
python vibevoice_cli.py list-voices
python vibevoice_cli.py upload-voice audio.wav --name "MyVoice"
python vibevoice_cli.py validate-voice audio.wav
python vibevoice_cli.py delete-voice --name "MyVoice"

# Maintenance
python vibevoice_cli.py cleanup-voices --days 30
python vibevoice_cli.py export --output voices_backup.json
```

## 📁 File Structure

```
VibeVoice/
├── vibevoice/
│   └── modular/
│       ├── model_manager.py          # LLM model management
│       ├── voice_manager.py          # Voice upload/management
│       ├── modeling_vibevoice.py     # Enhanced with LLM switching
│       └── modeling_vibevoice_inference.py  # Enhanced inference model
├── demo/
│   ├── enhanced_gradio_demo.py       # New enhanced demo
│   ├── voices/                       # Preset voices
│   └── custom_voices/                # Uploaded custom voices
└── vibevoice_cli.py                  # Command-line tool
```

## 🔧 Technical Details

### LLM Model Manager
- **Configuration Generation**: Creates valid configs for different model types
- **Compatibility Validation**: Ensures model settings work with VibeVoice
- **Dynamic Loading**: Hot-swaps language models during inference
- **Memory Management**: Properly handles device placement and cleanup

### Voice Manager
- **Audio Processing**: Normalizes, trims, and validates uploaded audio
- **Format Support**: Handles multiple audio formats via librosa/soundfile
- **Quality Checks**: Validates duration, sample rate, and audio levels
- **Storage Management**: Organizes preset and custom voices separately

### Enhanced Models
- **Connector Adaptation**: Speech connectors resize automatically for new LLM dimensions
- **Configuration Sync**: Model configs update when LLM architecture changes
- **Device Handling**: Maintains proper GPU/CPU placement during switches
- **Backward Compatibility**: Original functionality preserved

## 🚀 Getting Started

1. **Install Dependencies**: The enhanced features use the existing VibeVoice dependencies
2. **Set Up Directories**: Custom voice storage is created automatically
3. **Try the CLI**: Run `python vibevoice_cli.py info` to test functionality
4. **Launch Enhanced Demo**: Use `demo/enhanced_gradio_demo.py` for the full experience
5. **Upload Custom Voices**: Add your own voice samples for personalized generation

## 💡 Use Cases

### LLM Model Switching
- **Performance Tuning**: Switch to smaller models for faster generation
- **Quality Enhancement**: Use larger models for higher quality output  
- **Multilingual Support**: Choose models optimized for specific languages
- **Experimentation**: Compare different model architectures

### Custom Voice Cloning
- **Personal Voices**: Clone your own voice for personalized content
- **Character Voices**: Create unique character voices for storytelling
- **Brand Voices**: Develop consistent brand voice for corporate content
- **Accessibility**: Generate speech in familiar voices for users

## ⚠️ Important Notes

### Model Switching
- Switching models resets some internal state
- Larger models require more GPU memory
- Hidden size changes affect generation quality
- Some model combinations may need fine-tuning

### Voice Cloning
- Custom voices are stored locally only
- Voice quality depends on input audio quality
- Clear, noise-free recordings work best
- Longer samples (10-30s) generally produce better results

## 🤝 Contributing

The enhanced features are designed to be modular and extensible:

- **Adding New Models**: Extend `LLMModelManager.SUPPORTED_MODELS`
- **Voice Formats**: Add support via `VoiceManager.validate_audio_file()`
- **CLI Commands**: Add new commands to `vibevoice_cli.py`
- **UI Components**: Enhance the Gradio interface in `enhanced_gradio_demo.py`

## 📋 Changelog

### Enhanced Features Added
- ✅ LLM model switching infrastructure
- ✅ Custom voice upload and management
- ✅ Enhanced Gradio demo interface  
- ✅ Comprehensive CLI tool
- ✅ Voice validation and preprocessing
- ✅ Model configuration templates
- ✅ Automated voice cleanup
- ✅ Real-time streaming with custom voices

### Backward Compatibility
- ✅ Original demo functionality preserved
- ✅ Existing model loading unchanged
- ✅ Preset voices continue to work
- ✅ API compatibility maintained

This completes the enhanced VibeVoice implementation with full LLM model switching and custom voice cloning capabilities!