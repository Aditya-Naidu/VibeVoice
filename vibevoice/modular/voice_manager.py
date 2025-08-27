"""
Voice Manager for VibeVoice - Handles custom voice upload, processing, and cloning
"""

import os
import shutil
import tempfile
import uuid
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
from datetime import datetime

@dataclass
class VoiceInfo:
    """Information about a voice sample"""
    id: str
    name: str
    file_path: str
    duration: float
    sample_rate: int
    created_at: str
    is_custom: bool = True
    description: str = ""

class VoiceManager:
    """Manages voice samples for VibeVoice, including custom uploads"""
    
    def __init__(self, voices_dir: str = None, custom_voices_dir: str = None):
        # Default voice directory (preset voices)
        if voices_dir is None:
            voices_dir = os.path.join(os.path.dirname(__file__), "../../demo/voices")
        self.voices_dir = Path(voices_dir)
        
        # Custom voices directory
        if custom_voices_dir is None:
            custom_voices_dir = os.path.join(os.path.dirname(__file__), "../../demo/custom_voices")
        self.custom_voices_dir = Path(custom_voices_dir)
        self.custom_voices_dir.mkdir(exist_ok=True)
        
        # Voice database
        self.voices: Dict[str, VoiceInfo] = {}
        self.load_preset_voices()
        self.load_custom_voices()
        
    def load_preset_voices(self):
        """Load preset voice samples from the default voices directory"""
        if not self.voices_dir.exists():
            return
            
        for voice_file in self.voices_dir.glob("*.wav"):
            try:
                # Get audio info
                info = sf.info(voice_file)
                duration = info.duration
                sample_rate = info.samplerate
                
                # Create voice info
                voice_name = voice_file.stem
                voice_id = f"preset_{voice_name}"
                
                voice_info = VoiceInfo(
                    id=voice_id,
                    name=voice_name,
                    file_path=str(voice_file),
                    duration=duration,
                    sample_rate=sample_rate,
                    created_at="preset",
                    is_custom=False,
                    description=f"Preset voice: {voice_name}"
                )
                
                self.voices[voice_id] = voice_info
                
            except Exception as e:
                print(f"Error loading preset voice {voice_file}: {e}")
    
    def load_custom_voices(self):
        """Load custom voice samples from the custom voices directory"""
        for voice_file in self.custom_voices_dir.glob("*.wav"):
            try:
                # Get audio info
                info = sf.info(voice_file)
                duration = info.duration
                sample_rate = info.samplerate
                
                # Parse filename to get voice info
                voice_name = voice_file.stem
                voice_id = f"custom_{voice_name}"
                
                voice_info = VoiceInfo(
                    id=voice_id,
                    name=voice_name,
                    file_path=str(voice_file),
                    duration=duration,
                    sample_rate=sample_rate,
                    created_at=datetime.fromtimestamp(voice_file.stat().st_mtime).isoformat(),
                    is_custom=True,
                    description=f"Custom uploaded voice: {voice_name}"
                )
                
                self.voices[voice_id] = voice_info
                
            except Exception as e:
                print(f"Error loading custom voice {voice_file}: {e}")
    
    def validate_audio_file(self, audio_path: str) -> Tuple[bool, str]:
        """Validate if an audio file is suitable for voice cloning"""
        try:
            # Check if file exists
            if not os.path.exists(audio_path):
                return False, "File does not exist"
            
            # Check file format
            try:
                info = sf.info(audio_path)
            except Exception:
                return False, "Unsupported audio format. Please use WAV, MP3, FLAC, or OGG."
            
            # Check duration (should be between 3 and 60 seconds)
            if info.duration < 3.0:
                return False, "Audio is too short. Please provide at least 3 seconds of audio."
            
            if info.duration > 60.0:
                return False, "Audio is too long. Please provide audio shorter than 60 seconds."
            
            # Check sample rate (should be reasonable)
            if info.samplerate < 8000:
                return False, "Sample rate is too low. Please use audio with at least 8kHz sample rate."
            
            # Check if audio contains actual content (not silence)
            audio, sr = librosa.load(audio_path, sr=None)
            if np.max(np.abs(audio)) < 0.01:
                return False, "Audio appears to be mostly silent. Please provide audio with clear speech."
            
            # Check for reasonable audio levels
            rms = np.sqrt(np.mean(audio**2))
            if rms < 0.001:
                return False, "Audio level is too low. Please provide audio with clear speech."
            
            return True, "Audio file is valid"
            
        except Exception as e:
            return False, f"Error validating audio: {str(e)}"
    
    def process_audio_for_voice_cloning(
        self, 
        audio_path: str, 
        target_sr: int = 24000,
        normalize: bool = True,
        trim_silence: bool = True
    ) -> Tuple[np.ndarray, int]:
        """Process audio file for optimal voice cloning"""
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=target_sr)
        
        # Trim silence from beginning and end
        if trim_silence:
            audio, _ = librosa.effects.trim(audio, top_db=20)
        
        # Normalize audio
        if normalize:
            audio = librosa.util.normalize(audio)
        
        # Ensure minimum length (3 seconds)
        min_length = target_sr * 3
        if len(audio) < min_length:
            # Pad with silence if too short
            padding = min_length - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        
        # Ensure maximum length (60 seconds)
        max_length = target_sr * 60
        if len(audio) > max_length:
            audio = audio[:max_length]
        
        return audio, target_sr
    
    def upload_custom_voice(
        self, 
        audio_path: str, 
        voice_name: str,
        description: str = "",
        overwrite: bool = False
    ) -> Tuple[bool, str, Optional[VoiceInfo]]:
        """Upload and process a custom voice sample"""
        
        try:
            # Validate input
            if not voice_name.strip():
                return False, "Voice name cannot be empty", None
            
            # Clean voice name (remove special characters)
            voice_name = "".join(c for c in voice_name if c.isalnum() or c in (' ', '_', '-')).strip()
            voice_name = voice_name.replace(' ', '_')
            
            # Check if voice already exists
            voice_id = f"custom_{voice_name}"
            if voice_id in self.voices and not overwrite:
                return False, f"Voice '{voice_name}' already exists. Use overwrite=True to replace it.", None
            
            # Validate audio file
            is_valid, validation_message = self.validate_audio_file(audio_path)
            if not is_valid:
                return False, validation_message, None
            
            # Process audio
            processed_audio, sample_rate = self.process_audio_for_voice_cloning(audio_path)
            
            # Save processed audio
            output_filename = f"{voice_name}.wav"
            output_path = self.custom_voices_dir / output_filename
            
            sf.write(output_path, processed_audio, sample_rate)
            
            # Create voice info
            voice_info = VoiceInfo(
                id=voice_id,
                name=voice_name,
                file_path=str(output_path),
                duration=len(processed_audio) / sample_rate,
                sample_rate=sample_rate,
                created_at=datetime.now().isoformat(),
                is_custom=True,
                description=description or f"Custom uploaded voice: {voice_name}"
            )
            
            # Add to voices database
            self.voices[voice_id] = voice_info
            
            return True, f"Successfully uploaded voice '{voice_name}'", voice_info
            
        except Exception as e:
            return False, f"Error uploading voice: {str(e)}", None
    
    def delete_custom_voice(self, voice_id: str) -> Tuple[bool, str]:
        """Delete a custom voice sample"""
        
        if voice_id not in self.voices:
            return False, "Voice not found"
        
        voice_info = self.voices[voice_id]
        
        if not voice_info.is_custom:
            return False, "Cannot delete preset voices"
        
        try:
            # Delete file
            if os.path.exists(voice_info.file_path):
                os.remove(voice_info.file_path)
            
            # Remove from database
            del self.voices[voice_id]
            
            return True, f"Successfully deleted voice '{voice_info.name}'"
            
        except Exception as e:
            return False, f"Error deleting voice: {str(e)}"
    
    def get_voice_list(self, include_custom: bool = True, include_preset: bool = True) -> List[VoiceInfo]:
        """Get list of available voices"""
        voices = []
        
        for voice_info in self.voices.values():
            if voice_info.is_custom and include_custom:
                voices.append(voice_info)
            elif not voice_info.is_custom and include_preset:
                voices.append(voice_info)
        
        return sorted(voices, key=lambda x: (not x.is_custom, x.name))
    
    def get_voice_by_id(self, voice_id: str) -> Optional[VoiceInfo]:
        """Get voice information by ID"""
        return self.voices.get(voice_id)
    
    def get_voice_by_name(self, voice_name: str) -> Optional[VoiceInfo]:
        """Get voice information by name (tries custom first, then preset)"""
        # Try custom first
        custom_id = f"custom_{voice_name}"
        if custom_id in self.voices:
            return self.voices[custom_id]
        
        # Try preset
        preset_id = f"preset_{voice_name}"
        if preset_id in self.voices:
            return self.voices[preset_id]
        
        # Try partial matching
        for voice_info in self.voices.values():
            if voice_name.lower() in voice_info.name.lower():
                return voice_info
        
        return None
    
    def get_voice_choices(self) -> List[Tuple[str, str]]:
        """Get voice choices for UI dropdowns (name, id)"""
        choices = []
        
        for voice_info in self.get_voice_list():
            display_name = voice_info.name
            if voice_info.is_custom:
                display_name = f"🎤 {display_name} (Custom)"
            else:
                display_name = f"🎭 {display_name} (Preset)"
            
            choices.append((display_name, voice_info.id))
        
        return choices
    
    def export_voice_info(self) -> Dict:
        """Export voice database information"""
        return {
            voice_id: {
                "name": voice_info.name,
                "duration": voice_info.duration,
                "sample_rate": voice_info.sample_rate,
                "created_at": voice_info.created_at,
                "is_custom": voice_info.is_custom,
                "description": voice_info.description
            }
            for voice_id, voice_info in self.voices.items()
        }
    
    def cleanup_old_voices(self, days: int = 30):
        """Clean up old custom voices (older than specified days)"""
        from datetime import datetime, timedelta
        
        cutoff_date = datetime.now() - timedelta(days=days)
        voices_to_delete = []
        
        for voice_id, voice_info in self.voices.items():
            if voice_info.is_custom:
                try:
                    created_date = datetime.fromisoformat(voice_info.created_at)
                    if created_date < cutoff_date:
                        voices_to_delete.append(voice_id)
                except ValueError:
                    continue  # Skip if date parsing fails
        
        deleted_count = 0
        for voice_id in voices_to_delete:
            success, message = self.delete_custom_voice(voice_id)
            if success:
                deleted_count += 1
        
        return deleted_count

# Global instance
voice_manager = VoiceManager()

__all__ = ["VoiceManager", "VoiceInfo", "voice_manager"]