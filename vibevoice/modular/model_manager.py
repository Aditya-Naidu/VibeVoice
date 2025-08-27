"""
Model Manager for VibeVoice - Handles dynamic LLM model switching and management
"""

import os
import json
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
import torch
from transformers import AutoConfig, AutoModel
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.mistral.configuration_mistral import MistralConfig
from transformers.models.gemma.configuration_gemma import GemmaConfig
from transformers.utils import logging

from .configuration_vibevoice import VibeVoiceConfig

logger = logging.get_logger(__name__)

@dataclass
class LLMModelInfo:
    """Information about a supported LLM model"""
    name: str
    model_type: str
    config_class: type
    description: str
    recommended_hidden_size: int
    context_length: int
    supported: bool = True

class LLMModelManager:
    """Manages different LLM models for VibeVoice"""
    
    SUPPORTED_MODELS = {
        "qwen2": LLMModelInfo(
            name="Qwen2", 
            model_type="qwen2",
            config_class=Qwen2Config,
            description="Alibaba's Qwen2 model family (default)",
            recommended_hidden_size=1536,
            context_length=32768
        ),
        "llama": LLMModelInfo(
            name="Llama", 
            model_type="llama",
            config_class=LlamaConfig,
            description="Meta's Llama model family",
            recommended_hidden_size=4096,
            context_length=8192
        ),
        "mistral": LLMModelInfo(
            name="Mistral", 
            model_type="mistral",
            config_class=MistralConfig,
            description="Mistral AI's model family",
            recommended_hidden_size=4096,
            context_length=8192
        ),
        "gemma": LLMModelInfo(
            name="Gemma", 
            model_type="gemma",
            config_class=GemmaConfig,
            description="Google's Gemma model family",
            recommended_hidden_size=3072,
            context_length=8192
        ),
    }
    
    def __init__(self):
        self.current_model_type = "qwen2"  # Default
        self.model_configs = {}
        
    def get_supported_models(self) -> Dict[str, LLMModelInfo]:
        """Get list of supported LLM models"""
        return self.SUPPORTED_MODELS.copy()
    
    def get_model_info(self, model_type: str) -> Optional[LLMModelInfo]:
        """Get information about a specific model type"""
        return self.SUPPORTED_MODELS.get(model_type.lower())
    
    def validate_model_compatibility(self, model_type: str, hidden_size: int) -> bool:
        """Validate if model configuration is compatible with VibeVoice"""
        model_info = self.get_model_info(model_type)
        if not model_info:
            return False
            
        # Check if hidden size is reasonable (should be at least 512)
        if hidden_size < 512:
            logger.warning(f"Hidden size {hidden_size} might be too small for good performance")
            return False
            
        return True
    
    def create_llm_config(
        self, 
        model_type: str, 
        hidden_size: int = None,
        num_hidden_layers: int = None,
        num_attention_heads: int = None,
        vocab_size: int = 32000,
        max_position_embeddings: int = None,
        **kwargs
    ) -> Union[Qwen2Config, LlamaConfig, MistralConfig, GemmaConfig]:
        """Create LLM configuration for the specified model type"""
        
        model_info = self.get_model_info(model_type)
        if not model_info:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        # Use recommended defaults if not specified
        if hidden_size is None:
            hidden_size = model_info.recommended_hidden_size
        
        if max_position_embeddings is None:
            max_position_embeddings = model_info.context_length
            
        # Set sensible defaults based on hidden size
        if num_hidden_layers is None:
            if hidden_size <= 1024:
                num_hidden_layers = 12
            elif hidden_size <= 2048:
                num_hidden_layers = 16
            elif hidden_size <= 4096:
                num_hidden_layers = 24
            else:
                num_hidden_layers = 32
                
        if num_attention_heads is None:
            # Standard ratio: hidden_size // 64
            num_attention_heads = max(8, hidden_size // 64)
        
        # Create base config parameters
        config_params = {
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "vocab_size": vocab_size,
            "max_position_embeddings": max_position_embeddings,
            **kwargs
        }
        
        # Model-specific adjustments
        if model_type == "qwen2":
            config_params.update({
                "intermediate_size": hidden_size * 4,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
                "rope_theta": 1000000.0,
                "use_sliding_window": False,
            })
        elif model_type == "llama":
            config_params.update({
                "intermediate_size": hidden_size * 4,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "tie_word_embeddings": False,
            })
        elif model_type == "mistral":
            config_params.update({
                "intermediate_size": hidden_size * 4,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "sliding_window": 4096,
                "tie_word_embeddings": False,
            })
        elif model_type == "gemma":
            config_params.update({
                "intermediate_size": hidden_size * 4,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "tie_word_embeddings": True,
            })
        
        # Validate configuration
        if not self.validate_model_compatibility(model_type, hidden_size):
            logger.warning(f"Model configuration may not be optimal for VibeVoice")
        
        return model_info.config_class(**config_params)
    
    def create_vibevoice_config_with_llm(
        self,
        model_type: str,
        hidden_size: int = None,
        acoustic_tokenizer_config: dict = None,
        semantic_tokenizer_config: dict = None,
        diffusion_head_config: dict = None,
        **llm_kwargs
    ) -> VibeVoiceConfig:
        """Create a complete VibeVoice configuration with specified LLM"""
        
        # Create LLM config
        decoder_config = self.create_llm_config(
            model_type=model_type,
            hidden_size=hidden_size,
            **llm_kwargs
        )
        
        # Update diffusion head config to match LLM hidden size
        if diffusion_head_config is None:
            diffusion_head_config = {}
        diffusion_head_config["hidden_size"] = decoder_config.hidden_size
        
        # Create VibeVoice config
        vibevoice_config = VibeVoiceConfig(
            acoustic_tokenizer_config=acoustic_tokenizer_config,
            semantic_tokenizer_config=semantic_tokenizer_config,
            decoder_config=decoder_config.to_dict(),
            diffusion_head_config=diffusion_head_config,
        )
        
        return vibevoice_config
    
    def load_model_from_config_file(self, config_path: str) -> VibeVoiceConfig:
        """Load model configuration from a JSON file"""
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        model_type = config_dict.get("decoder_config", {}).get("model_type", "qwen2")
        return self.create_vibevoice_config_with_llm(
            model_type=model_type,
            **config_dict
        )
    
    def save_config_template(self, model_type: str, output_path: str):
        """Save a configuration template for the specified model type"""
        config = self.create_vibevoice_config_with_llm(model_type=model_type)
        
        template = {
            "model_type": "vibevoice",
            "model_description": f"VibeVoice with {self.get_model_info(model_type).name} backend",
            "acoustic_tokenizer_config": config.acoustic_tokenizer_config.to_dict(),
            "semantic_tokenizer_config": config.semantic_tokenizer_config.to_dict(),
            "decoder_config": config.decoder_config.to_dict(),
            "diffusion_head_config": config.diffusion_head_config.to_dict(),
        }
        
        with open(output_path, 'w') as f:
            json.dump(template, f, indent=2)
        
        logger.info(f"Saved {model_type} configuration template to {output_path}")
    
    def get_model_recommendations(self, use_case: str = "general") -> List[str]:
        """Get model recommendations based on use case"""
        if use_case == "fast":
            return ["qwen2", "gemma"]  # Smaller, faster models
        elif use_case == "quality":
            return ["llama", "mistral"]  # Larger, higher quality models
        elif use_case == "multilingual":
            return ["qwen2", "llama"]  # Better multilingual support
        else:
            return ["qwen2", "llama", "mistral", "gemma"]  # All models

# Global instance
model_manager = LLMModelManager()

__all__ = ["LLMModelManager", "LLMModelInfo", "model_manager"]