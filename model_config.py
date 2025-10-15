#!/usr/bin/env python3
"""
Model Configuration for PCA Batch Processing
Allows easy switching between different transcription models
"""

import os
import logging
from typing import Dict, Any, Optional
from enum import Enum

logger = logging.getLogger(__name__)

class ModelType(Enum):
    """Supported model types"""
    WHISPERX = "whisperx"
    SARVAM_AI = "sarvam_ai"
    AI4BHARAT = "ai4bharat"
    THEAINERD = "theainerd"

class ModelConfig:
    """Configuration for transcription models"""
    
    def __init__(self):
        self.active_model = self._get_active_model()
        self.model_configs = self._get_model_configs()
    
    def _get_active_model(self) -> str:
        """Get the active model from environment variable"""
        return os.environ.get('TRANSCRIPTION_MODEL', 'sarvam_ai').lower()
    
    def _get_model_configs(self) -> Dict[str, Dict[str, Any]]:
        """Get configuration for all supported models"""
        return {
            ModelType.WHISPERX.value: {
                "name": "WhisperX",
                "model_id": "large-v2",
                "requires_gpu": True,
                "requires_hf_token": True,
                "supports_speaker_diarization": True,
                "language_detection": True,
                "batch_processing": True
            },
            ModelType.SARVAM_AI.value: {
                "name": "Sarvam AI",
                "model_id": "saarika:v2.5",  # Default Sarvam model
                "requires_gpu": False,
                "requires_hf_token": False,
                "requires_api_key": True,
                "supports_speaker_diarization": True,
                "language_detection": True,
                "batch_processing": True,
                "api_endpoint": "https://api.sarvam.ai/speech-to-text/job/v1"
            },
            ModelType.AI4BHARAT.value: {
                "name": "AI4Bharat",
                "model_id": "ai4bharat/indicwav2vec-hindi",
                "requires_gpu": True,
                "requires_hf_token": True,
                "supports_speaker_diarization": False,
                "language_detection": False,
                "batch_processing": True
            },
            ModelType.THEAINERD.value: {
                "name": "TheAINerd",
                "model_id": "theainerd/Wav2Vec2-large-xlsr-hindi",
                "requires_gpu": True,
                "requires_hf_token": True,
                "supports_speaker_diarization": False,
                "language_detection": False,
                "batch_processing": True
            }
        }
    
    def get_active_model_config(self) -> Dict[str, Any]:
        """Get configuration for the active model"""
        if self.active_model not in self.model_configs:
            logger.warning(f"Unknown model '{self.active_model}', falling back to whisperx")
            self.active_model = ModelType.WHISPERX.value
        
        return self.model_configs[self.active_model]
    
    def is_model_enabled(self, model_type: str) -> bool:
        """Check if a specific model is enabled"""
        return self.active_model == model_type.lower()
    
    def get_required_credentials(self) -> Dict[str, bool]:
        """Get required credentials for the active model"""
        config = self.get_active_model_config()
        return {
            "hf_token": config.get("requires_hf_token", False),
            "api_key": config.get("requires_api_key", False),
            "gpu": config.get("requires_gpu", False)
        }
    
    def validate_environment(self) -> bool:
        """Validate that required environment variables are set"""
        config = self.get_active_model_config()
        credentials = self.get_required_credentials()
        
        if credentials["hf_token"]:
            if not os.environ.get('HF_TOKEN_SECRET_NAME'):
                logger.error("HF_TOKEN_SECRET_NAME required for HuggingFace models")
                return False
        
        if credentials["api_key"]:
            if not os.environ.get('SARVAM_API_KEY_SECRET_NAME'):
                logger.error("SARVAM_API_KEY_SECRET_NAME required for Sarvam AI")
                return False
        
        if credentials["gpu"]:
            try:
                import torch
                if not torch.cuda.is_available():
                    logger.warning("GPU required but not available")
                    return False
            except ImportError:
                logger.error("PyTorch not available for GPU models")
                return False
        
        return True
    
    def get_ensemble_models(self) -> Dict[str, str]:
        """Get ensemble models configuration based on active model"""
        if self.active_model == ModelType.SARVAM_AI.value:
            return {
                "sarvam_ai": self.model_configs[ModelType.SARVAM_AI.value]["model_id"]
            }
        elif self.active_model == ModelType.WHISPERX.value:
            return {
                "whisperx": self.model_configs[ModelType.WHISPERX.value]["model_id"]
            }
        else:
            # For other models, return single model config
            return {
                self.active_model: self.model_configs[self.active_model]["model_id"]
            }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the active model"""
        config = self.get_active_model_config()
        return {
            "active_model": self.active_model,
            "model_name": config["name"],
            "model_id": config["model_id"],
            "supports_speaker_diarization": config.get("supports_speaker_diarization", False),
            "language_detection": config.get("language_detection", False),
            "batch_processing": config.get("batch_processing", False)
        }

# Global configuration instance
model_config = ModelConfig()

def get_model_config() -> ModelConfig:
    """Get the global model configuration instance"""
    return model_config

