#!/usr/bin/env python3
"""
Example script demonstrating how to change the LLM backend in VibeVoice
"""

import torch
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.mistral.configuration_mistral import MistralConfig
from vibevoice.modular.configuration_vibevoice import VibeVoiceConfig

def create_llama_vibevoice_config():
    """Create a VibeVoice configuration using LLaMA as the backend LLM"""
    
    print("Creating VibeVoice configuration with LLaMA backend...")
    
    # Configure LLaMA parameters
    llama_config = LlamaConfig(
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        max_position_embeddings=32768,
        rope_theta=10000.0,
        torch_dtype=torch.bfloat16,
        use_cache=True,
    )
    
    # Create VibeVoice config with LLaMA
    vibevoice_config = VibeVoiceConfig(
        decoder_config=llama_config,
        # Keep other components the same
        acoustic_tokenizer_config=None,  # Will use defaults
        semantic_tokenizer_config=None,  # Will use defaults
        diffusion_head_config=None,      # Will use defaults
        torch_dtype=torch.bfloat16,
    )
    
    print(f"Created config with LLM type: {vibevoice_config.decoder_config.model_type}")
    print(f"LLM hidden size: {vibevoice_config.decoder_config.hidden_size}")
    print(f"LLM layers: {vibevoice_config.decoder_config.num_hidden_layers}")
    
    return vibevoice_config

def create_mistral_vibevoice_config():
    """Create a VibeVoice configuration using Mistral as the backend LLM"""
    
    print("Creating VibeVoice configuration with Mistral backend...")
    
    # Configure Mistral parameters
    mistral_config = MistralConfig(
        vocab_size=32000,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,  # Mistral uses grouped-query attention
        max_position_embeddings=32768,
        rope_theta=10000.0,
        torch_dtype=torch.bfloat16,
        use_cache=True,
    )
    
    # Create VibeVoice config with Mistral
    vibevoice_config = VibeVoiceConfig(
        decoder_config=mistral_config,
        torch_dtype=torch.bfloat16,
    )
    
    print(f"Created config with LLM type: {vibevoice_config.decoder_config.model_type}")
    print(f"LLM hidden size: {vibevoice_config.decoder_config.hidden_size}")
    print(f"LLM layers: {vibevoice_config.decoder_config.num_hidden_layers}")
    print(f"KV heads: {vibevoice_config.decoder_config.num_key_value_heads}")
    
    return vibevoice_config

def demonstrate_config_modification():
    """Demonstrate how to modify existing configurations"""
    
    print("\nDemonstrating configuration modification...")
    
    # Start with default config
    default_config = VibeVoiceConfig()
    print(f"Default LLM: {default_config.decoder_config.model_type}")
    
    # Modify specific parameters
    default_config.decoder_config.hidden_size = 2048  # Smaller model
    default_config.decoder_config.num_hidden_layers = 16
    
    print(f"Modified hidden size: {default_config.decoder_config.hidden_size}")
    print(f"Modified layers: {default_config.decoder_config.num_hidden_layers}")
    
    return default_config

def save_custom_config(config, filename):
    """Save a custom configuration to file"""
    
    print(f"\nSaving configuration to {filename}...")
    
    # Save the configuration
    config.save_pretrained(filename)
    print(f"Configuration saved to {filename}/config.json")
    
    # Load it back to verify
    loaded_config = VibeVoiceConfig.from_pretrained(filename)
    print(f"Loaded config LLM type: {loaded_config.decoder_config.model_type}")

def main():
    """Main demonstration function"""
    
    print("VibeVoice LLM Backend Customization Demo")
    print("=" * 45)
    
    # Example 1: LLaMA backend
    llama_config = create_llama_vibevoice_config()
    
    print("\n" + "=" * 45)
    
    # Example 2: Mistral backend  
    mistral_config = create_mistral_vibevoice_config()
    
    print("\n" + "=" * 45)
    
    # Example 3: Configuration modification
    modified_config = demonstrate_config_modification()
    
    print("\n" + "=" * 45)
    
    # Example 4: Save custom configurations
    save_custom_config(llama_config, "./custom_configs/vibevoice_llama")
    save_custom_config(mistral_config, "./custom_configs/vibevoice_mistral")
    
    print("\n" + "=" * 45)
    print("Demo completed!")
    print("\nKey Points:")
    print("- Any HuggingFace transformer model can be used as the LLM backend")
    print("- Configuration is modular - you can change just the LLM component") 
    print("- Configurations can be saved and loaded for reuse")
    print("- The acoustic and semantic tokenizers remain the same")
    print("- Speech generation quality depends on LLM language understanding")

if __name__ == "__main__":
    main()