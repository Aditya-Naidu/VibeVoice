#!/usr/bin/env python3
"""
Quick Demo of Enhanced VibeVoice Features
"""

import os
import sys

# Add VibeVoice to path
sys.path.insert(0, os.path.dirname(__file__))

def demo_model_manager():
    """Demonstrate LLM model management"""
    print("🧠 LLM Model Management Demo")
    print("=" * 50)
    
    from vibevoice.modular.model_manager import model_manager
    
    # List supported models
    print("Supported LLM Models:")
    models = model_manager.get_supported_models()
    for model_type, info in models.items():
        print(f"  - {info.name} ({model_type}): {info.description}")
        print(f"    Hidden Size: {info.recommended_hidden_size}, Context: {info.context_length}")
    
    print("\n" + "=" * 50)
    
    # Create a sample configuration
    print("Creating Llama model configuration...")
    config = model_manager.create_llm_config(
        model_type="llama",
        hidden_size=2048,
        num_hidden_layers=16
    )
    print(f"Created Llama config with hidden_size={config.hidden_size}, layers={config.num_hidden_layers}")
    
    # Create VibeVoice config with different LLM
    print("\nCreating VibeVoice config with Mistral LLM...")
    vibevoice_config = model_manager.create_vibevoice_config_with_llm(
        model_type="mistral",
        hidden_size=1536
    )
    print(f"Created VibeVoice config with Mistral LLM (hidden_size={vibevoice_config.decoder_config.hidden_size})")
    
    print("\n✅ Model Manager Demo Complete!\n")


def demo_voice_manager():
    """Demonstrate voice management"""
    print("🎤 Voice Management Demo")
    print("=" * 50)
    
    from vibevoice.modular.voice_manager import voice_manager
    
    # List all voices
    voices = voice_manager.get_voice_list()
    
    preset_voices = [v for v in voices if not v.is_custom]
    custom_voices = [v for v in voices if v.is_custom]
    
    print(f"Found {len(preset_voices)} preset voices and {len(custom_voices)} custom voices")
    
    print("\nPreset Voices:")
    for voice in preset_voices[:3]:  # Show first 3
        print(f"  🎭 {voice.name}: {voice.duration:.1f}s at {voice.sample_rate}Hz")
    
    if custom_voices:
        print("\nCustom Voices:")
        for voice in custom_voices:
            print(f"  🎤 {voice.name}: {voice.duration:.1f}s (Created: {voice.created_at})")
    else:
        print("\nNo custom voices found. You can upload custom voices using:")
        print("  python vibevoice_cli.py upload-voice audio.wav --name 'MyVoice'")
    
    # Show voice choices for UI
    choices = voice_manager.get_voice_choices()
    print(f"\nAvailable voice choices for UI: {len(choices)} total")
    for display_name, voice_id in choices[:3]:  # Show first 3
        print(f"  {display_name} -> {voice_id}")
    
    print("\n✅ Voice Manager Demo Complete!\n")


def demo_cli_features():
    """Demonstrate CLI tool features"""
    print("🛠️ CLI Tool Demo")
    print("=" * 50)
    
    print("Available CLI commands:")
    commands = [
        ("info", "Show system information"),
        ("list-models", "List supported LLM models"),
        ("list-voices", "List available voices"),
        ("upload-voice", "Upload a custom voice"),
        ("validate-voice", "Validate audio file"),
        ("create-config", "Create model configuration"),
        ("delete-voice", "Delete custom voice"),
        ("cleanup-voices", "Clean up old voices"),
        ("export", "Export voice database")
    ]
    
    for cmd, desc in commands:
        print(f"  python vibevoice_cli.py {cmd:<15} # {desc}")
    
    print("\nExample usage:")
    print("  # Show system status")
    print("  python vibevoice_cli.py info")
    print()
    print("  # Upload custom voice")
    print("  python vibevoice_cli.py upload-voice my_voice.wav --name 'MyVoice'")
    print()
    print("  # Create Llama configuration")
    print("  python vibevoice_cli.py create-config --model-type llama")
    
    print("\n✅ CLI Demo Complete!\n")


def demo_integration():
    """Demonstrate how features work together"""
    print("🔗 Integration Demo")
    print("=" * 50)
    
    print("Enhanced VibeVoice provides:")
    print()
    
    print("1. 🧠 LLM Model Switching:")
    print("   - Switch between Qwen2, Llama, Mistral, Gemma")
    print("   - Configurable hidden sizes and model parameters")
    print("   - Runtime model switching without restart")
    print()
    
    print("2. 🎤 Custom Voice Cloning:")
    print("   - Upload 3-60s audio samples")
    print("   - Automatic validation and preprocessing")
    print("   - Mix custom and preset voices")
    print()
    
    print("3. 🖥️ Enhanced Demo Interface:")
    print("   - Modern Gradio UI with model switching")
    print("   - Voice upload with drag-and-drop")
    print("   - Real-time streaming audio generation")
    print()
    
    print("4. 📱 Command Line Tool:")
    print("   - Complete CLI for all features")
    print("   - Voice management and validation")
    print("   - Model configuration generation")
    print()
    
    print("Usage Example:")
    print("  1. Upload custom voice: python vibevoice_cli.py upload-voice audio.wav --name 'MyVoice'")
    print("  2. Launch enhanced demo: python demo/enhanced_gradio_demo.py --model_path /path/to/model")
    print("  3. Select Llama model in UI dropdown")
    print("  4. Choose custom voice for Speaker 1")
    print("  5. Generate podcast with custom voice and Llama LLM")
    
    print("\n✅ Integration Demo Complete!\n")


def main():
    """Run all demos"""
    print("🎙️ Enhanced VibeVoice Feature Demo")
    print("=" * 60)
    print()
    
    try:
        demo_model_manager()
        demo_voice_manager()
        demo_cli_features()
        demo_integration()
        
        print("🎉 All demos completed successfully!")
        print()
        print("Next steps:")
        print("1. Try the CLI tool: python vibevoice_cli.py info")
        print("2. Launch enhanced demo: python demo/enhanced_gradio_demo.py")
        print("3. Upload custom voices for personalized generation")
        print("4. Experiment with different LLM models")
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure VibeVoice is properly installed:")
        print("  pip install -e .")
    except Exception as e:
        print(f"❌ Demo error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()