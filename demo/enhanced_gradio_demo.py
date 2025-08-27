"""
Enhanced VibeVoice Gradio Demo with LLM Model Switching and Custom Voice Upload
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Dict, Any, Iterator, Tuple, Optional
from datetime import datetime
import threading
import numpy as np
import gradio as gr
import librosa
import soundfile as sf
import torch
import traceback

from vibevoice.modular.configuration_vibevoice import VibeVoiceConfig
from vibevoice.modular.modeling_vibevoice_inference import VibeVoiceForConditionalGenerationInference
from vibevoice.processor.vibevoice_processor import VibeVoiceProcessor
from vibevoice.modular.streamer import AudioStreamer
from vibevoice.modular.model_manager import model_manager
from vibevoice.modular.voice_manager import voice_manager
from transformers.utils import logging
from transformers import set_seed

logging.set_verbosity_info()
logger = logging.get_logger(__name__)


class EnhancedVibeVoiceDemo:
    def __init__(self, model_path: str, device: str = "cuda", inference_steps: int = 5):
        """Initialize the enhanced VibeVoice demo with model loading."""
        self.model_path = model_path
        self.device = device
        self.inference_steps = inference_steps
        self.is_generating = False
        self.stop_generation = False
        self.current_streamer = None
        
        # Load model and processor
        self.load_model()
        
        # Initialize voice manager
        self.voice_manager = voice_manager
        
        # Load example scripts
        self.load_example_scripts()
        
    def load_model(self):
        """Load the VibeVoice model and processor."""
        print(f"Loading processor & model from {self.model_path}")
        
        # Load processor
        self.processor = VibeVoiceProcessor.from_pretrained(self.model_path)
        
        # Load model
        self.model = VibeVoiceForConditionalGenerationInference.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map='cuda',
            attn_implementation="flash_attention_2",
        )
        self.model.eval()
        
        # Use SDE solver by default
        self.model.model.noise_scheduler = self.model.model.noise_scheduler.from_config(
            self.model.model.noise_scheduler.config, 
            algorithm_type='sde-dpmsolver++',
            beta_schedule='squaredcos_cap_v2'
        )
        self.model.set_ddpm_inference_steps(num_steps=self.inference_steps)
        
        if hasattr(self.model.model, 'language_model'):
            print(f"Language model attention: {self.model.model.language_model.config._attn_implementation}")
    
    def get_current_llm_info(self) -> Dict[str, Any]:
        """Get information about the currently loaded LLM"""
        llm_config = self.model.model.language_model.config
        return {
            "model_type": getattr(llm_config, 'model_type', 'unknown'),
            "hidden_size": getattr(llm_config, 'hidden_size', 0),
            "num_layers": getattr(llm_config, 'num_hidden_layers', 0),
            "num_attention_heads": getattr(llm_config, 'num_attention_heads', 0),
            "vocab_size": getattr(llm_config, 'vocab_size', 0),
        }
    
    def switch_llm_model(self, model_type: str, hidden_size: int = None) -> Tuple[bool, str]:
        """Switch the LLM model and return success status and message"""
        try:
            if hidden_size is None:
                model_info = model_manager.get_model_info(model_type)
                hidden_size = model_info.recommended_hidden_size if model_info else 1536
            
            success = self.model.switch_llm_model(
                model_type=model_type,
                hidden_size=hidden_size
            )
            
            if success:
                current_info = self.get_current_llm_info()
                message = f"✅ Successfully switched to {model_type.upper()} model\n"
                message += f"Hidden size: {current_info['hidden_size']}\n"
                message += f"Layers: {current_info['num_layers']}\n"
                message += f"Attention heads: {current_info['num_attention_heads']}"
                return True, message
            else:
                return False, f"❌ Failed to switch to {model_type} model"
                
        except Exception as e:
            error_msg = f"❌ Error switching LLM model: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            return False, error_msg
    
    def upload_custom_voice(self, audio_file, voice_name: str, description: str = "") -> Tuple[bool, str, List]:
        """Upload a custom voice sample"""
        try:
            if audio_file is None:
                return False, "❌ Please select an audio file", self.get_voice_choices()
            
            if not voice_name.strip():
                return False, "❌ Please provide a voice name", self.get_voice_choices()
            
            # Upload voice using voice manager
            success, message, voice_info = self.voice_manager.upload_custom_voice(
                audio_path=audio_file,
                voice_name=voice_name.strip(),
                description=description,
                overwrite=True  # Allow overwriting
            )
            
            if success:
                success_msg = f"✅ {message}\n"
                if voice_info:
                    success_msg += f"Duration: {voice_info.duration:.1f}s\n"
                    success_msg += f"Sample rate: {voice_info.sample_rate}Hz"
                return True, success_msg, self.get_voice_choices()
            else:
                return False, f"❌ {message}", self.get_voice_choices()
                
        except Exception as e:
            error_msg = f"❌ Error uploading voice: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            return False, error_msg, self.get_voice_choices()
    
    def delete_custom_voice(self, voice_id: str) -> Tuple[bool, str, List]:
        """Delete a custom voice sample"""
        try:
            if not voice_id or not voice_id.startswith("custom_"):
                return False, "❌ Can only delete custom voices", self.get_voice_choices()
            
            success, message = self.voice_manager.delete_custom_voice(voice_id)
            
            if success:
                return True, f"✅ {message}", self.get_voice_choices()
            else:
                return False, f"❌ {message}", self.get_voice_choices()
                
        except Exception as e:
            error_msg = f"❌ Error deleting voice: {str(e)}"
            print(error_msg)
            return False, error_msg, self.get_voice_choices()
    
    def get_voice_choices(self) -> List[Tuple[str, str]]:
        """Get voice choices for dropdowns"""
        return self.voice_manager.get_voice_choices()
    
    def read_audio(self, audio_path: str, target_sr: int = 24000) -> np.ndarray:
        """Read and preprocess audio file."""
        try:
            wav, sr = sf.read(audio_path)
            if len(wav.shape) > 1:
                wav = np.mean(wav, axis=1)
            if sr != target_sr:
                wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
            return wav
        except Exception as e:
            print(f"Error reading audio {audio_path}: {e}")
            return np.array([])
    
    def generate_podcast_streaming(self, 
                                 num_speakers: int,
                                 script: str,
                                 speaker_1: str = None,
                                 speaker_2: str = None,
                                 speaker_3: str = None,
                                 speaker_4: str = None,
                                 cfg_scale: float = 1.3) -> Iterator[tuple]:
        try:
            # Reset stop flag and set generating state
            self.stop_generation = False
            self.is_generating = True
            
            # Validate inputs
            if not script.strip():
                self.is_generating = False
                raise gr.Error("Error: Please provide a script.")

            script = script.replace("'", "'")
            
            if num_speakers < 1 or num_speakers > 4:
                self.is_generating = False
                raise gr.Error("Error: Number of speakers must be between 1 and 4.")
            
            # Collect selected speakers
            selected_speakers = [speaker_1, speaker_2, speaker_3, speaker_4][:num_speakers]
            
            # Validate speaker selections and get voice files
            voice_samples = []
            for i, speaker_id in enumerate(selected_speakers):
                if not speaker_id:
                    self.is_generating = False
                    raise gr.Error(f"Error: Please select a voice for Speaker {i+1}.")
                
                voice_info = self.voice_manager.get_voice_by_id(speaker_id)
                if not voice_info:
                    self.is_generating = False
                    raise gr.Error(f"Error: Voice not found for Speaker {i+1}.")
                
                audio_data = self.read_audio(voice_info.file_path)
                if len(audio_data) == 0:
                    self.is_generating = False
                    raise gr.Error(f"Error: Failed to load audio for {voice_info.name}")
                voice_samples.append(audio_data)
            
            # Build initial log
            current_llm = self.get_current_llm_info()
            log = f"🎙️ Generating podcast with {num_speakers} speakers\n"
            log += f"🧠 LLM: {current_llm['model_type'].upper()} (Hidden: {current_llm['hidden_size']})\n"
            log += f"📊 Parameters: CFG Scale={cfg_scale}, Inference Steps={self.inference_steps}\n"
            log += f"🎭 Speakers: {', '.join([self.voice_manager.get_voice_by_id(sid).name for sid in selected_speakers])}\n"
            
            # Check for stop signal
            if self.stop_generation:
                self.is_generating = False
                yield None, "🛑 Generation stopped by user", gr.update(visible=False)
                return
            
            # Parse script to assign speaker ID's
            lines = script.strip().split('\n')
            formatted_script_lines = []
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                    
                # Check if line already has speaker format
                if line.startswith('Speaker ') and ':' in line:
                    formatted_script_lines.append(line)
                else:
                    # Auto-assign to speakers in rotation
                    speaker_id = len(formatted_script_lines) % num_speakers
                    formatted_script_lines.append(f"Speaker {speaker_id}: {line}")
            
            formatted_script = '\n'.join(formatted_script_lines)
            log += f"📝 Formatted script with {len(formatted_script_lines)} turns\n\n"
            log += "🔄 Processing with VibeVoice (streaming mode)...\n"
            
            # Check for stop signal before processing
            if self.stop_generation:
                self.is_generating = False
                yield None, "🛑 Generation stopped by user", gr.update(visible=False)
                return
            
            start_time = time.time()
            
            inputs = self.processor(
                text=[formatted_script],
                voice_samples=[voice_samples],
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )
            
            # Create audio streamer
            audio_streamer = AudioStreamer(
                batch_size=1,
                stop_signal=None,
                timeout=None
            )
            
            # Store current streamer for potential stopping
            self.current_streamer = audio_streamer
            
            # Start generation in a separate thread
            generation_thread = threading.Thread(
                target=self._generate_with_streamer,
                args=(inputs, cfg_scale, audio_streamer)
            )
            generation_thread.start()
            
            # Wait for generation to actually start producing audio
            time.sleep(1)

            # Check for stop signal after thread start
            if self.stop_generation:
                audio_streamer.end()
                generation_thread.join(timeout=5.0)
                self.is_generating = False
                yield None, "🛑 Generation stopped by user", gr.update(visible=False)
                return

            # Collect audio chunks as they arrive
            sample_rate = 24000
            all_audio_chunks = []
            pending_chunks = []
            chunk_count = 0
            last_yield_time = time.time()
            min_yield_interval = 15
            min_chunk_size = sample_rate * 30
            
            audio_stream = audio_streamer.get_stream(0)
            
            has_yielded_audio = False
            has_received_chunks = False
            
            for audio_chunk in audio_stream:
                if self.stop_generation:
                    audio_streamer.end()
                    break
                    
                chunk_count += 1
                has_received_chunks = True
                
                # Convert tensor to numpy
                if torch.is_tensor(audio_chunk):
                    if audio_chunk.dtype == torch.bfloat16:
                        audio_chunk = audio_chunk.float()
                    audio_np = audio_chunk.cpu().numpy().astype(np.float32)
                else:
                    audio_np = np.array(audio_chunk, dtype=np.float32)
                
                # Ensure audio is 1D and properly normalized
                if len(audio_np.shape) > 1:
                    audio_np = audio_np.squeeze()
                
                # Convert to 16-bit for Gradio
                audio_16bit = convert_to_16_bit_wav(audio_np)
                
                # Store for final statistics
                all_audio_chunks.append(audio_16bit)
                
                # Add to pending chunks buffer
                pending_chunks.append(audio_16bit)
                
                # Calculate pending audio size
                pending_audio_size = sum(len(chunk) for chunk in pending_chunks)
                current_time = time.time()
                time_since_last_yield = current_time - last_yield_time
                
                # Decide whether to yield
                should_yield = False
                if not has_yielded_audio and pending_audio_size >= min_chunk_size:
                    should_yield = True
                    has_yielded_audio = True
                elif has_yielded_audio and (pending_audio_size >= min_chunk_size or time_since_last_yield >= min_yield_interval):
                    should_yield = True
                
                if should_yield and pending_chunks:
                    # Concatenate and yield only the new audio chunks
                    new_audio = np.concatenate(pending_chunks)
                    total_duration = sum(len(chunk) for chunk in all_audio_chunks) / sample_rate
                    
                    log_update = log + f"🎵 Streaming: {total_duration:.1f}s generated (chunk {chunk_count})\n"
                    
                    # Yield streaming audio chunk
                    yield (sample_rate, new_audio), None, log_update, gr.update(visible=True)
                    
                    # Clear pending chunks after yielding
                    pending_chunks = []
                    last_yield_time = current_time
            
            # Yield any remaining chunks
            if pending_chunks:
                final_new_audio = np.concatenate(pending_chunks)
                total_duration = sum(len(chunk) for chunk in all_audio_chunks) / sample_rate
                log_update = log + f"🎵 Streaming final chunk: {total_duration:.1f}s total\n"
                yield (sample_rate, final_new_audio), None, log_update, gr.update(visible=True)
                has_yielded_audio = True
            
            # Wait for generation to complete
            generation_thread.join(timeout=5.0)

            if generation_thread.is_alive():
                print("Warning: Generation thread did not complete within timeout")
                audio_streamer.end()
                generation_thread.join(timeout=5.0)

            # Clean up
            self.current_streamer = None
            self.is_generating = False
            
            generation_time = time.time() - start_time
            
            # Check if stopped by user
            if self.stop_generation:
                yield None, None, "🛑 Generation stopped by user", gr.update(visible=False)
                return
            
            # Final processing
            if has_received_chunks and not has_yielded_audio and all_audio_chunks:
                complete_audio = np.concatenate(all_audio_chunks)
                final_duration = len(complete_audio) / sample_rate
                
                final_log = log + f"⏱️ Generation completed in {generation_time:.2f} seconds\n"
                final_log += f"🎵 Final audio duration: {final_duration:.2f} seconds\n"
                final_log += f"📊 Total chunks: {chunk_count}\n"
                final_log += "✨ Generation successful! Complete audio is ready.\n"
                final_log += "💡 Not satisfied? You can regenerate or adjust the CFG scale for different results."
                
                yield None, (sample_rate, complete_audio), final_log, gr.update(visible=False)
                return
            
            if not has_received_chunks:
                error_log = log + f"\n❌ Error: No audio chunks were received from the model. Generation time: {generation_time:.2f}s"
                yield None, None, error_log, gr.update(visible=False)
                return
            
            if not has_yielded_audio:
                error_log = log + f"\n❌ Error: Audio was generated but not streamed. Chunk count: {chunk_count}"
                yield None, None, error_log, gr.update(visible=False)
                return

            # Prepare the complete audio
            if all_audio_chunks:
                complete_audio = np.concatenate(all_audio_chunks)
                final_duration = len(complete_audio) / sample_rate
                
                final_log = log + f"⏱️ Generation completed in {generation_time:.2f} seconds\n"
                final_log += f"🎵 Final audio duration: {final_duration:.2f} seconds\n"
                final_log += f"📊 Total chunks: {chunk_count}\n"
                final_log += "✨ Generation successful! Complete audio is ready in the 'Complete Audio' tab.\n"
                final_log += "💡 Not satisfied? You can regenerate or adjust the CFG scale for different results."
                
                yield None, (sample_rate, complete_audio), final_log, gr.update(visible=False)
            else:
                final_log = log + "❌ No audio was generated."
                yield None, None, final_log, gr.update(visible=False)

        except gr.Error as e:
            self.is_generating = False
            self.current_streamer = None
            error_msg = f"❌ Input Error: {str(e)}"
            print(error_msg)
            yield None, None, error_msg, gr.update(visible=False)
            
        except Exception as e:
            self.is_generating = False
            self.current_streamer = None
            error_msg = f"❌ An unexpected error occurred: {str(e)}"
            print(error_msg)
            traceback.print_exc()
            yield None, None, error_msg, gr.update(visible=False)
    
    def _generate_with_streamer(self, inputs, cfg_scale, audio_streamer):
        """Helper method to run generation with streamer in a separate thread."""
        try:
            if self.stop_generation:
                audio_streamer.end()
                return
                
            def check_stop_generation():
                return self.stop_generation
                
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg_scale,
                tokenizer=self.processor.tokenizer,
                generation_config={'do_sample': False},
                audio_streamer=audio_streamer,
                stop_check_fn=check_stop_generation,
                verbose=False,
                refresh_negative=True,
            )
            
        except Exception as e:
            print(f"Error in generation thread: {e}")
            traceback.print_exc()
            audio_streamer.end()
    
    def stop_audio_generation(self):
        """Stop the current audio generation process."""
        self.stop_generation = True
        if self.current_streamer is not None:
            try:
                self.current_streamer.end()
            except Exception as e:
                print(f"Error stopping streamer: {e}")
        print("🛑 Audio generation stop requested")
    
    def load_example_scripts(self):
        """Load example scripts from the text_examples directory."""
        examples_dir = os.path.join(os.path.dirname(__file__), "text_examples")
        self.example_scripts = []
        
        if not os.path.exists(examples_dir):
            print(f"Warning: text_examples directory not found at {examples_dir}")
            return
        
        txt_files = sorted([f for f in os.listdir(examples_dir) 
                          if f.lower().endswith('.txt') and os.path.isfile(os.path.join(examples_dir, f))])
        
        for txt_file in txt_files:
            file_path = os.path.join(examples_dir, txt_file)
            
            import re
            time_pattern = re.search(r'(\d+)min', txt_file.lower())
            if time_pattern:
                minutes = int(time_pattern.group(1))
                if minutes > 15:
                    print(f"Skipping {txt_file}: duration {minutes} minutes exceeds 15-minute limit")
                    continue

            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    script_content = f.read().strip()
                
                script_content = '\n'.join(line for line in script_content.split('\n') if line.strip())
                
                if not script_content:
                    continue
                
                num_speakers = self._get_num_speakers_from_script(script_content)
                self.example_scripts.append([num_speakers, script_content])
                print(f"Loaded example: {txt_file} with {num_speakers} speakers")
                
            except Exception as e:
                print(f"Error loading example script {txt_file}: {e}")
        
        if self.example_scripts:
            print(f"Successfully loaded {len(self.example_scripts)} example scripts")
        else:
            print("No example scripts were loaded")
    
    def _get_num_speakers_from_script(self, script: str) -> int:
        """Determine the number of unique speakers in a script."""
        import re
        speakers = set()
        
        lines = script.strip().split('\n')
        for line in lines:
            match = re.match(r'^Speaker\s+(\d+)\s*:', line.strip(), re.IGNORECASE)
            if match:
                speaker_id = int(match.group(1))
                speakers.add(speaker_id)
        
        if not speakers:
            return 1
        
        max_speaker = max(speakers)
        min_speaker = min(speakers)
        
        if min_speaker == 0:
            return max_speaker + 1
        else:
            return len(speakers)


def convert_to_16_bit_wav(data):
    if torch.is_tensor(data):
        data = data.detach().cpu().numpy()
    
    data = np.array(data)

    if np.max(np.abs(data)) > 1.0:
        data = data / np.max(np.abs(data))
    
    data = (data * 32767).astype(np.int16)
    return data


def create_enhanced_demo_interface(demo_instance: EnhancedVibeVoiceDemo):
    """Create the enhanced Gradio interface with LLM switching and voice upload."""
    
    # Enhanced CSS
    custom_css = """
    .gradio-container {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
        font-family: 'SF Pro Display', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
    }
    
    .enhanced-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(226, 232, 240, 0.8);
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    .voice-upload-section {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        border: 1px solid rgba(14, 165, 233, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .llm-section {
        background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .switch-btn {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        color: white;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .upload-btn {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        color: white;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .delete-btn {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        border: none;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
        color: white;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    """
    
    with gr.Blocks(
        title="Enhanced VibeVoice - AI Podcast Generator",
        css=custom_css,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="purple",
            neutral_hue="slate",
        )
    ) as interface:
        
        # Header
        gr.HTML("""
        <div class="main-header">
            <h1>🎙️ Enhanced VibeVoice</h1>
            <p>Advanced AI Podcast Generation with LLM Model Switching & Custom Voice Cloning</p>
        </div>
        """)
        
        with gr.Row():
            # Left column - Enhanced Settings
            with gr.Column(scale=1, elem_classes="enhanced-card"):
                gr.Markdown("### 🧠 **LLM Model Settings**")
                
                # Current LLM info
                current_llm_info = demo_instance.get_current_llm_info()
                current_llm_display = gr.Markdown(
                    f"**Current LLM:** {current_llm_info['model_type'].upper()}\n"
                    f"**Hidden Size:** {current_llm_info['hidden_size']}\n"
                    f"**Layers:** {current_llm_info['num_layers']}"
                )
                
                with gr.Group(elem_classes="llm-section"):
                    # LLM model selection
                    llm_models = list(model_manager.get_supported_models().keys())
                    llm_model_dropdown = gr.Dropdown(
                        choices=llm_models,
                        value=current_llm_info['model_type'],
                        label="LLM Model Type",
                        info="Select the language model architecture"
                    )
                    
                    llm_hidden_size = gr.Slider(
                        minimum=512,
                        maximum=8192,
                        value=current_llm_info['hidden_size'],
                        step=64,
                        label="Hidden Size",
                        info="Model hidden dimension (affects quality and speed)"
                    )
                    
                    switch_llm_btn = gr.Button(
                        "🔄 Switch LLM Model",
                        variant="secondary",
                        elem_classes="switch-btn"
                    )
                    
                    llm_status = gr.Textbox(
                        label="LLM Status",
                        interactive=False,
                        lines=3
                    )
                
                gr.Markdown("### 🎭 **Voice Management**")
                
                with gr.Group(elem_classes="voice-upload-section"):
                    gr.Markdown("**Upload Custom Voice**")
                    
                    voice_upload_file = gr.Audio(
                        label="Upload Audio File",
                        type="filepath",
                        sources=["upload"],
                        format="wav"
                    )
                    
                    voice_upload_name = gr.Textbox(
                        label="Voice Name",
                        placeholder="Enter a name for this voice (e.g., 'John_Smith')",
                        max_lines=1
                    )
                    
                    voice_upload_description = gr.Textbox(
                        label="Description (Optional)",
                        placeholder="Brief description of the voice",
                        max_lines=2
                    )
                    
                    upload_voice_btn = gr.Button(
                        "📤 Upload Voice",
                        variant="primary",
                        elem_classes="upload-btn"
                    )
                    
                    voice_upload_status = gr.Textbox(
                        label="Upload Status",
                        interactive=False,
                        lines=3
                    )
                
                # Voice management
                gr.Markdown("**Manage Voices**")
                
                voice_choices = demo_instance.get_voice_choices()
                voice_list_dropdown = gr.Dropdown(
                    choices=[choice[1] for choice in voice_choices],
                    label="Select Voice to Manage",
                    info="Choose a custom voice to delete"
                )
                
                delete_voice_btn = gr.Button(
                    "🗑️ Delete Voice",
                    variant="stop",
                    elem_classes="delete-btn"
                )
                
                voice_manage_status = gr.Textbox(
                    label="Management Status",
                    interactive=False,
                    lines=2
                )
                
                # Number of speakers
                gr.Markdown("### 🎛️ **Podcast Settings**")
                
                num_speakers = gr.Slider(
                    minimum=1,
                    maximum=4,
                    value=2,
                    step=1,
                    label="Number of Speakers"
                )
                
                # Speaker selection
                gr.Markdown("### 🎭 **Speaker Selection**")
                
                # Get voice choices for dropdowns
                voice_dropdown_choices = [(choice[0], choice[1]) for choice in voice_choices]
                default_speakers = [choice[1] for choice in voice_dropdown_choices[:4]]
                
                speaker_selections = []
                for i in range(4):
                    default_value = default_speakers[i] if i < len(default_speakers) else None
                    speaker = gr.Dropdown(
                        choices=voice_dropdown_choices,
                        value=default_value,
                        label=f"Speaker {i+1}",
                        visible=(i < 2)
                    )
                    speaker_selections.append(speaker)
                
                # Advanced settings
                gr.Markdown("### ⚙️ **Advanced Settings**")
                
                with gr.Accordion("Generation Parameters", open=False):
                    cfg_scale = gr.Slider(
                        minimum=1.0,
                        maximum=2.0,
                        value=1.3,
                        step=0.05,
                        label="CFG Scale (Guidance Strength)"
                    )
                
            # Right column - Generation
            with gr.Column(scale=2, elem_classes="enhanced-card"):
                gr.Markdown("### 📝 **Script Input**")
                
                script_input = gr.Textbox(
                    label="Conversation Script",
                    placeholder="""Enter your podcast script here. You can format it as:

Speaker 0: Welcome to our podcast today!
Speaker 1: Thanks for having me. I'm excited to discuss...

Or paste text directly and it will auto-assign speakers.""",
                    lines=12,
                    max_lines=20
                )
                
                # Button row
                with gr.Row():
                    random_example_btn = gr.Button(
                        "🎲 Random Example",
                        size="lg",
                        variant="secondary",
                        scale=1
                    )
                    
                    generate_btn = gr.Button(
                        "🚀 Generate Podcast",
                        size="lg",
                        variant="primary",
                        scale=2
                    )
                
                # Stop button
                stop_btn = gr.Button(
                    "🛑 Stop Generation",
                    size="lg",
                    variant="stop",
                    visible=False
                )
                
                # Streaming status indicator
                streaming_status = gr.HTML(
                    value="""
                    <div style="background: linear-gradient(135deg, #dcfce7 0%, #bbf7d0 100%); 
                                border: 1px solid rgba(34, 197, 94, 0.3); 
                                border-radius: 8px; 
                                padding: 0.75rem; 
                                margin: 0.5rem 0;
                                text-align: center;
                                font-size: 0.9rem;
                                color: #166534;">
                        <strong>LIVE STREAMING</strong> - Audio is being generated in real-time
                    </div>
                    """,
                    visible=False
                )
                
                # Output section
                gr.Markdown("### 🎵 **Generated Podcast**")
                
                # Streaming audio output
                audio_output = gr.Audio(
                    label="Streaming Audio (Real-time)",
                    type="numpy",
                    streaming=True,
                    autoplay=True,
                    show_download_button=False,
                    visible=True
                )
                
                # Complete audio output
                complete_audio_output = gr.Audio(
                    label="Complete Podcast (Download after generation)",
                    type="numpy",
                    streaming=False,
                    autoplay=False,
                    show_download_button=True,
                    visible=False
                )
                
                gr.Markdown("""
                *💡 **Streaming**: Audio plays as it's being generated (may have slight pauses)*  
                *💡 **Complete Audio**: Will appear below after generation finishes*
                """)
                
                # Generation log
                log_output = gr.Textbox(
                    label="Generation Log",
                    lines=8,
                    max_lines=15,
                    interactive=False
                )
        
        # Event handlers
        
        # Update speaker visibility
        def update_speaker_visibility(num_speakers):
            updates = []
            for i in range(4):
                updates.append(gr.update(visible=(i < num_speakers)))
            return updates
        
        num_speakers.change(
            fn=update_speaker_visibility,
            inputs=[num_speakers],
            outputs=speaker_selections
        )
        
        # LLM model switching
        def handle_llm_switch(model_type, hidden_size):
            success, message = demo_instance.switch_llm_model(model_type, hidden_size)
            
            if success:
                # Update current LLM info display
                current_info = demo_instance.get_current_llm_info()
                new_display = (
                    f"**Current LLM:** {current_info['model_type'].upper()}\n"
                    f"**Hidden Size:** {current_info['hidden_size']}\n"
                    f"**Layers:** {current_info['num_layers']}"
                )
                return new_display, message
            else:
                return gr.update(), message
        
        switch_llm_btn.click(
            fn=handle_llm_switch,
            inputs=[llm_model_dropdown, llm_hidden_size],
            outputs=[current_llm_display, llm_status]
        )
        
        # Voice upload
        def handle_voice_upload(audio_file, voice_name, description):
            success, message, new_choices = demo_instance.upload_custom_voice(
                audio_file, voice_name, description
            )
            
            # Update voice dropdowns
            voice_dropdown_choices = [(choice[0], choice[1]) for choice in new_choices]
            speaker_updates = []
            for i in range(4):
                speaker_updates.append(gr.update(choices=voice_dropdown_choices))
            
            voice_list_update = gr.update(choices=[choice[1] for choice in new_choices])
            
            return [message, voice_list_update] + speaker_updates
        
        upload_voice_btn.click(
            fn=handle_voice_upload,
            inputs=[voice_upload_file, voice_upload_name, voice_upload_description],
            outputs=[voice_upload_status, voice_list_dropdown] + speaker_selections
        )
        
        # Voice deletion
        def handle_voice_delete(voice_id):
            success, message, new_choices = demo_instance.delete_custom_voice(voice_id)
            
            # Update voice dropdowns
            voice_dropdown_choices = [(choice[0], choice[1]) for choice in new_choices]
            speaker_updates = []
            for i in range(4):
                speaker_updates.append(gr.update(choices=voice_dropdown_choices))
            
            voice_list_update = gr.update(choices=[choice[1] for choice in new_choices])
            
            return [message, voice_list_update] + speaker_updates
        
        delete_voice_btn.click(
            fn=handle_voice_delete,
            inputs=[voice_list_dropdown],
            outputs=[voice_manage_status, voice_list_dropdown] + speaker_selections
        )
        
        # Main generation function
        def generate_podcast_wrapper(num_speakers, script, *speakers_and_params):
            try:
                speakers = speakers_and_params[:4]
                cfg_scale = speakers_and_params[4]
                
                yield None, gr.update(value=None, visible=False), "🎙️ Starting generation...", gr.update(visible=True), gr.update(visible=False), gr.update(visible=True)
                
                final_log = "Starting generation..."
                
                for streaming_audio, complete_audio, log, streaming_visible in demo_instance.generate_podcast_streaming(
                    num_speakers=int(num_speakers),
                    script=script,
                    speaker_1=speakers[0],
                    speaker_2=speakers[1],
                    speaker_3=speakers[2],
                    speaker_4=speakers[3],
                    cfg_scale=cfg_scale
                ):
                    final_log = log
                    
                    if complete_audio is not None:
                        yield None, gr.update(value=complete_audio, visible=True), log, gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
                    else:
                        if streaming_audio is not None:
                            yield streaming_audio, gr.update(visible=False), log, streaming_visible, gr.update(visible=False), gr.update(visible=True)
                        else:
                            yield None, gr.update(visible=False), log, streaming_visible, gr.update(visible=False), gr.update(visible=True)

            except Exception as e:
                error_msg = f"❌ A critical error occurred: {str(e)}"
                print(error_msg)
                traceback.print_exc()
                yield None, gr.update(value=None, visible=False), error_msg, gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
        
        def stop_generation_handler():
            demo_instance.stop_audio_generation()
            return "🛑 Generation stopped.", gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
        
        def clear_audio_outputs():
            return None, gr.update(value=None, visible=False)

        # Connect generation button
        generate_btn.click(
            fn=clear_audio_outputs,
            inputs=[],
            outputs=[audio_output, complete_audio_output],
            queue=False
        ).then(
            fn=generate_podcast_wrapper,
            inputs=[num_speakers, script_input] + speaker_selections + [cfg_scale],
            outputs=[audio_output, complete_audio_output, log_output, streaming_status, generate_btn, stop_btn],
            queue=True
        )
        
        # Connect stop button
        stop_btn.click(
            fn=stop_generation_handler,
            inputs=[],
            outputs=[log_output, streaming_status, generate_btn, stop_btn],
            queue=False
        ).then(
            fn=lambda: (None, None),
            inputs=[],
            outputs=[audio_output, complete_audio_output],
            queue=False
        )
        
        # Random example function
        def load_random_example():
            import random
            
            if hasattr(demo_instance, 'example_scripts') and demo_instance.example_scripts:
                example_scripts = demo_instance.example_scripts
            else:
                example_scripts = [
                    [2, "Speaker 0: Welcome to our AI podcast demonstration!\nSpeaker 1: Thanks for having me. This is exciting!"]
                ]
            
            if example_scripts:
                selected = random.choice(example_scripts)
                num_speakers_value = selected[0]
                script_value = selected[1]
                return num_speakers_value, script_value
            
            return 2, ""
        
        # Connect random example button
        random_example_btn.click(
            fn=load_random_example,
            inputs=[],
            outputs=[num_speakers, script_input],
            queue=False
        )
        
        # Add usage tips
        gr.Markdown("""
        ### 💡 **Enhanced Features**
        
        - **🧠 LLM Model Switching**: Change the underlying language model (Qwen2, Llama, Mistral, Gemma)
        - **🎤 Custom Voice Upload**: Upload your own voice samples for cloning (3-60 seconds, clear speech)
        - **🎭 Voice Management**: Delete custom voices and manage your voice library
        - **🔄 Real-time Streaming**: Audio generation with live streaming playback
        - **📊 Advanced Controls**: Fine-tune generation parameters for optimal results
        
        **Voice Upload Tips:**
        - Use clear, high-quality audio (24kHz recommended)
        - 3-60 seconds of natural speech works best
        - Avoid background noise and music
        - Single speaker only per file
        """)
        
        # Add example scripts if available
        if hasattr(demo_instance, 'example_scripts') and demo_instance.example_scripts:
            gr.Markdown("### 📚 **Example Scripts**")
            gr.Examples(
                examples=demo_instance.example_scripts,
                inputs=[num_speakers, script_input],
                label="Try these example scripts:"
            )

    return interface


def parse_args():
    parser = argparse.ArgumentParser(description="Enhanced VibeVoice Gradio Demo")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/tmp/vibevoice-model",
        help="Path to the VibeVoice model directory",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference",
    )
    parser.add_argument(
        "--inference_steps",
        type=int,
        default=10,
        help="Number of inference steps for DDPM",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Share the demo publicly via Gradio",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run the demo on",
    )
    
    return parser.parse_args()


def main():
    """Main function to run the enhanced demo."""
    args = parse_args()
    
    set_seed(42)

    print("🎙️ Initializing Enhanced VibeVoice Demo...")
    
    # Initialize demo instance
    demo_instance = EnhancedVibeVoiceDemo(
        model_path=args.model_path,
        device=args.device,
        inference_steps=args.inference_steps
    )
    
    # Create interface
    interface = create_enhanced_demo_interface(demo_instance)
    
    print(f"🚀 Launching enhanced demo on port {args.port}")
    print(f"📁 Model path: {args.model_path}")
    print(f"🧠 Current LLM: {demo_instance.get_current_llm_info()['model_type'].upper()}")
    print(f"🎭 Available voices: {len(demo_instance.voice_manager.voices)}")
    print(f"🔴 Features: LLM Switching, Custom Voice Upload, Streaming Mode")
    
    # Launch the interface
    try:
        interface.queue(
            max_size=20,
            default_concurrency_limit=1
        ).launch(
            share=args.share,
            server_name="0.0.0.0" if args.share else "127.0.0.1",
            show_error=True,
            show_api=False
        )
    except KeyboardInterrupt:
        print("\n🛑 Shutting down gracefully...")
    except Exception as e:
        print(f"❌ Server error: {e}")
        raise


if __name__ == "__main__":
    main()