#!/usr/bin/env python3
"""
VibeVoice CLI Tool - Command line interface for model and voice management
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Add the vibevoice package to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from vibevoice.modular.model_manager import model_manager, LLMModelManager
from vibevoice.modular.voice_manager import voice_manager, VoiceManager


def cmd_list_models(args):
    """List supported LLM models"""
    print("🧠 Supported LLM Models:")
    print("=" * 50)
    
    models = model_manager.get_supported_models()
    for model_type, model_info in models.items():
        status = "✅" if model_info.supported else "❌"
        print(f"{status} {model_info.name} ({model_type})")
        print(f"   Description: {model_info.description}")
        print(f"   Hidden Size: {model_info.recommended_hidden_size}")
        print(f"   Context Length: {model_info.context_length}")
        print()


def cmd_create_config(args):
    """Create a model configuration template"""
    try:
        if not args.model_type:
            print("❌ Please specify a model type with --model-type")
            return
        
        output_path = args.output or f"vibevoice_{args.model_type}_config.json"
        
        model_manager.save_config_template(args.model_type, output_path)
        print(f"✅ Created configuration template for {args.model_type} at {output_path}")
        
    except Exception as e:
        print(f"❌ Error creating config: {e}")


def cmd_list_voices(args):
    """List available voices"""
    print("🎭 Available Voices:")
    print("=" * 50)
    
    voices = voice_manager.get_voice_list()
    
    preset_voices = [v for v in voices if not v.is_custom]
    custom_voices = [v for v in voices if v.is_custom]
    
    if preset_voices:
        print("📦 Preset Voices:")
        for voice in preset_voices:
            print(f"   🎭 {voice.name}")
            print(f"      Duration: {voice.duration:.1f}s")
            print(f"      Sample Rate: {voice.sample_rate}Hz")
            print(f"      Path: {voice.file_path}")
            print()
    
    if custom_voices:
        print("🎤 Custom Voices:")
        for voice in custom_voices:
            print(f"   🎤 {voice.name}")
            print(f"      Duration: {voice.duration:.1f}s")
            print(f"      Sample Rate: {voice.sample_rate}Hz")
            print(f"      Created: {voice.created_at}")
            print(f"      Description: {voice.description}")
            print(f"      Path: {voice.file_path}")
            print()
    
    if not voices:
        print("No voices found. Make sure the voices directory exists.")


def cmd_upload_voice(args):
    """Upload a custom voice"""
    try:
        if not args.audio_file:
            print("❌ Please specify an audio file with --audio-file")
            return
        
        if not args.name:
            print("❌ Please specify a voice name with --name")
            return
        
        audio_path = args.audio_file
        if not os.path.exists(audio_path):
            print(f"❌ Audio file not found: {audio_path}")
            return
        
        success, message, voice_info = voice_manager.upload_custom_voice(
            audio_path=audio_path,
            voice_name=args.name,
            description=args.description or "",
            overwrite=args.force
        )
        
        if success:
            print(f"✅ {message}")
            if voice_info:
                print(f"   Duration: {voice_info.duration:.1f}s")
                print(f"   Sample Rate: {voice_info.sample_rate}Hz")
                print(f"   Path: {voice_info.file_path}")
        else:
            print(f"❌ {message}")
            
    except Exception as e:
        print(f"❌ Error uploading voice: {e}")


def cmd_delete_voice(args):
    """Delete a custom voice"""
    try:
        if not args.name:
            print("❌ Please specify a voice name with --name")
            return
        
        # Try to find the voice by name
        voice_info = voice_manager.get_voice_by_name(args.name)
        if not voice_info:
            print(f"❌ Voice '{args.name}' not found")
            return
        
        if not voice_info.is_custom:
            print(f"❌ Cannot delete preset voice '{args.name}'")
            return
        
        if not args.force:
            confirm = input(f"Are you sure you want to delete voice '{args.name}'? (y/N): ")
            if confirm.lower() != 'y':
                print("❌ Deletion cancelled")
                return
        
        success, message = voice_manager.delete_custom_voice(voice_info.id)
        
        if success:
            print(f"✅ {message}")
        else:
            print(f"❌ {message}")
            
    except Exception as e:
        print(f"❌ Error deleting voice: {e}")


def cmd_validate_voice(args):
    """Validate an audio file for voice cloning"""
    try:
        if not args.audio_file:
            print("❌ Please specify an audio file with --audio-file")
            return
        
        audio_path = args.audio_file
        if not os.path.exists(audio_path):
            print(f"❌ Audio file not found: {audio_path}")
            return
        
        is_valid, message = voice_manager.validate_audio_file(audio_path)
        
        if is_valid:
            print(f"✅ {message}")
            
            # Show additional info
            import soundfile as sf
            info = sf.info(audio_path)
            print(f"   Duration: {info.duration:.1f}s")
            print(f"   Sample Rate: {info.samplerate}Hz")
            print(f"   Channels: {info.channels}")
            print(f"   Format: {info.format}")
        else:
            print(f"❌ {message}")
            
    except Exception as e:
        print(f"❌ Error validating audio: {e}")


def cmd_cleanup_voices(args):
    """Clean up old custom voices"""
    try:
        days = args.days or 30
        
        if not args.force:
            confirm = input(f"Delete custom voices older than {days} days? (y/N): ")
            if confirm.lower() != 'y':
                print("❌ Cleanup cancelled")
                return
        
        deleted_count = voice_manager.cleanup_old_voices(days)
        print(f"✅ Deleted {deleted_count} old custom voices")
        
    except Exception as e:
        print(f"❌ Error cleaning up voices: {e}")


def cmd_info(args):
    """Show system information"""
    print("🎙️ VibeVoice System Information")
    print("=" * 50)
    
    # Voice information
    voices = voice_manager.get_voice_list()
    preset_count = len([v for v in voices if not v.is_custom])
    custom_count = len([v for v in voices if v.is_custom])
    
    print(f"🎭 Voices:")
    print(f"   Preset voices: {preset_count}")
    print(f"   Custom voices: {custom_count}")
    print(f"   Total voices: {len(voices)}")
    print()
    
    # Model information
    models = model_manager.get_supported_models()
    print(f"🧠 Supported LLM Models: {len(models)}")
    for model_type, model_info in models.items():
        status = "✅" if model_info.supported else "❌"
        print(f"   {status} {model_info.name}")
    print()
    
    # Directory information
    print(f"📁 Directories:")
    print(f"   Preset voices: {voice_manager.voices_dir}")
    print(f"   Custom voices: {voice_manager.custom_voices_dir}")
    print()


def cmd_export(args):
    """Export voice database information"""
    try:
        output_path = args.output or "vibevoice_voices.json"
        
        voice_info = voice_manager.export_voice_info()
        
        with open(output_path, 'w') as f:
            json.dump(voice_info, f, indent=2)
        
        print(f"✅ Exported voice information to {output_path}")
        
    except Exception as e:
        print(f"❌ Error exporting voice info: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="VibeVoice CLI Tool - Manage models and voices",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s list-models                    # List supported LLM models
  %(prog)s list-voices                    # List available voices
  %(prog)s upload-voice audio.wav --name MyVoice  # Upload custom voice
  %(prog)s validate-voice audio.wav      # Validate audio file
  %(prog)s create-config --model-type llama       # Create LLM config template
  %(prog)s info                          # Show system information
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # List models command
    list_models_parser = subparsers.add_parser(
        'list-models', 
        help='List supported LLM models'
    )
    
    # Create config command
    create_config_parser = subparsers.add_parser(
        'create-config',
        help='Create a model configuration template'
    )
    create_config_parser.add_argument(
        '--model-type',
        type=str,
        required=True,
        choices=['qwen2', 'llama', 'mistral', 'gemma'],
        help='LLM model type'
    )
    create_config_parser.add_argument(
        '--output',
        type=str,
        help='Output file path (default: vibevoice_{model_type}_config.json)'
    )
    
    # List voices command
    list_voices_parser = subparsers.add_parser(
        'list-voices',
        help='List available voices'
    )
    
    # Upload voice command
    upload_voice_parser = subparsers.add_parser(
        'upload-voice',
        help='Upload a custom voice'
    )
    upload_voice_parser.add_argument(
        'audio_file',
        type=str,
        help='Path to audio file'
    )
    upload_voice_parser.add_argument(
        '--name',
        type=str,
        required=True,
        help='Name for the voice'
    )
    upload_voice_parser.add_argument(
        '--description',
        type=str,
        help='Description of the voice'
    )
    upload_voice_parser.add_argument(
        '--force',
        action='store_true',
        help='Overwrite existing voice'
    )
    
    # Delete voice command
    delete_voice_parser = subparsers.add_parser(
        'delete-voice',
        help='Delete a custom voice'
    )
    delete_voice_parser.add_argument(
        '--name',
        type=str,
        required=True,
        help='Name of the voice to delete'
    )
    delete_voice_parser.add_argument(
        '--force',
        action='store_true',
        help='Skip confirmation prompt'
    )
    
    # Validate voice command
    validate_voice_parser = subparsers.add_parser(
        'validate-voice',
        help='Validate an audio file for voice cloning'
    )
    validate_voice_parser.add_argument(
        'audio_file',
        type=str,
        help='Path to audio file to validate'
    )
    
    # Cleanup voices command
    cleanup_voices_parser = subparsers.add_parser(
        'cleanup-voices',
        help='Clean up old custom voices'
    )
    cleanup_voices_parser.add_argument(
        '--days',
        type=int,
        default=30,
        help='Delete voices older than this many days (default: 30)'
    )
    cleanup_voices_parser.add_argument(
        '--force',
        action='store_true',
        help='Skip confirmation prompt'
    )
    
    # Info command
    info_parser = subparsers.add_parser(
        'info',
        help='Show system information'
    )
    
    # Export command
    export_parser = subparsers.add_parser(
        'export',
        help='Export voice database information'
    )
    export_parser.add_argument(
        '--output',
        type=str,
        help='Output JSON file (default: vibevoice_voices.json)'
    )
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Route to appropriate command function
    command_map = {
        'list-models': cmd_list_models,
        'create-config': cmd_create_config,
        'list-voices': cmd_list_voices,
        'upload-voice': cmd_upload_voice,
        'delete-voice': cmd_delete_voice,
        'validate-voice': cmd_validate_voice,
        'cleanup-voices': cmd_cleanup_voices,
        'info': cmd_info,
        'export': cmd_export,
    }
    
    command_func = command_map.get(args.command)
    if command_func:
        command_func(args)
    else:
        print(f"❌ Unknown command: {args.command}")


if __name__ == "__main__":
    main()