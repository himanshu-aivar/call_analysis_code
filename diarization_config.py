#!/usr/bin/env python3
"""
Diarization Configuration Module
Allows switching between different diarization strategies based on audio characteristics
"""

import os
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

class DiarizationConfig:
    """Configuration for diarization strategies"""
    
    # Default strategy priorities (higher number = higher priority)
    DEFAULT_STRATEGY_PRIORITIES = {
        "channel_based": 10,      # Highest priority for stereo with good separation
        "energy_based": 8,        # Good for stereo with moderate separation  
        "sarvam_ai": 6,          # Reliable ML-based approach
        "whisperx": 5,           # Good but requires HF token
        "llm_correction": 3       # Post-processing enhancement
    }
    
    # Confidence thresholds for strategy selection
    CONFIDENCE_THRESHOLDS = {
        "excellent": 0.9,
        "good": 0.7,
        "acceptable": 0.5,
        "poor": 0.3
    }
    
    def __init__(self):
        self.strategy_priorities = self.DEFAULT_STRATEGY_PRIORITIES.copy()
        self.confidence_thresholds = self.CONFIDENCE_THRESHOLDS.copy()
        self.load_from_environment()
    
    def load_from_environment(self):
        """Load configuration from environment variables"""
        
        # Enable/disable specific strategies
        if os.getenv("DISABLE_CHANNEL_DIARIZATION", "false").lower() == "true":
            self.strategy_priorities["channel_based"] = 0
            logger.info("Channel-based diarization disabled via environment")
        
        if os.getenv("DISABLE_ENERGY_DIARIZATION", "false").lower() == "true":
            self.strategy_priorities["energy_based"] = 0
            logger.info("Energy-based diarization disabled via environment")
        
        if os.getenv("DISABLE_LLM_CORRECTION", "false").lower() == "true":
            self.strategy_priorities["llm_correction"] = 0
            logger.info("LLM correction disabled via environment")
        
        # Set preferred strategy
        preferred_strategy = os.getenv("PREFERRED_DIARIZATION_STRATEGY")
        if preferred_strategy and preferred_strategy in self.strategy_priorities:
            # Boost preferred strategy priority
            self.strategy_priorities[preferred_strategy] = 15
            logger.info(f"Preferred diarization strategy set to: {preferred_strategy}")
        
        # Set confidence thresholds
        min_confidence = os.getenv("MIN_DIARIZATION_CONFIDENCE")
        if min_confidence:
            try:
                self.confidence_thresholds["acceptable"] = float(min_confidence)
                logger.info(f"Minimum diarization confidence set to: {min_confidence}")
            except ValueError:
                logger.warning(f"Invalid MIN_DIARIZATION_CONFIDENCE value: {min_confidence}")
    
    def get_recommended_strategies(self, audio_characteristics: Dict[str, Any]) -> List[str]:
        """
        Get recommended strategies based on audio characteristics
        
        Args:
            audio_characteristics: Audio analysis results
            
        Returns:
            List of strategy names in priority order
        """
        strategies = []
        
        is_stereo = audio_characteristics.get("is_stereo", False)
        energy_ratio = audio_characteristics.get("energy_ratio", 1.0)
        cross_correlation = audio_characteristics.get("cross_correlation", 1.0)
        duration = audio_characteristics.get("duration", 0)
        
        # Channel-based strategy
        if (is_stereo and 
            energy_ratio > 1.5 and 
            cross_correlation < 0.8 and 
            self.strategy_priorities.get("channel_based", 0) > 0):
            strategies.append(("channel_based", self.strategy_priorities["channel_based"] + 5))
        
        # Energy-based strategy
        if (is_stereo and 
            energy_ratio > 1.2 and 
            self.strategy_priorities.get("energy_based", 0) > 0):
            strategies.append(("energy_based", self.strategy_priorities["energy_based"]))
        
        # ML-based strategies
        if self.strategy_priorities.get("sarvam_ai", 0) > 0:
            strategies.append(("sarvam_ai", self.strategy_priorities["sarvam_ai"]))
        
        if (os.getenv("HF_TOKEN") and 
            self.strategy_priorities.get("whisperx", 0) > 0):
            strategies.append(("whisperx", self.strategy_priorities["whisperx"]))
        
        # LLM correction (always add if enabled)
        if self.strategy_priorities.get("llm_correction", 0) > 0:
            strategies.append(("llm_correction", self.strategy_priorities["llm_correction"]))
        
        # Sort by priority (descending)
        strategies.sort(key=lambda x: x[1], reverse=True)
        
        # Return strategy names only
        strategy_names = [s[0] for s in strategies]
        
        logger.info(f"Recommended strategies for audio (stereo={is_stereo}, ratio={energy_ratio:.2f}): {strategy_names}")
        return strategy_names
    
    def should_apply_llm_correction(self, confidence: float) -> bool:
        """Determine if LLM correction should be applied based on confidence"""
        return (confidence < self.confidence_thresholds["excellent"] and 
                self.strategy_priorities.get("llm_correction", 0) > 0)
    
    def is_confidence_acceptable(self, confidence: float) -> bool:
        """Check if confidence level is acceptable"""
        return confidence >= self.confidence_thresholds["acceptable"]
    
    def get_fallback_strategy(self) -> str:
        """Get fallback strategy when all others fail"""
        # Return the highest priority available strategy
        available_strategies = {k: v for k, v in self.strategy_priorities.items() if v > 0}
        if available_strategies:
            return max(available_strategies, key=available_strategies.get)
        else:
            return "sarvam_ai"  # Ultimate fallback

# Global configuration instance
diarization_config = DiarizationConfig()

def get_diarization_config() -> DiarizationConfig:
    """Get the global diarization configuration"""
    return diarization_config

def set_preferred_strategy(strategy: str):
    """Set preferred diarization strategy"""
    if strategy in diarization_config.strategy_priorities:
        diarization_config.strategy_priorities[strategy] = 15
        logger.info(f"Preferred diarization strategy set to: {strategy}")
    else:
        logger.warning(f"Unknown diarization strategy: {strategy}")

def disable_strategy(strategy: str):
    """Disable a specific diarization strategy"""
    if strategy in diarization_config.strategy_priorities:
        diarization_config.strategy_priorities[strategy] = 0
        logger.info(f"Diarization strategy disabled: {strategy}")
    else:
        logger.warning(f"Unknown diarization strategy: {strategy}")

# Example usage and testing
if __name__ == "__main__":
    import json
    
    # Test configuration
    config = get_diarization_config()
    
    # Test with different audio characteristics
    test_cases = [
        {
            "name": "Good stereo separation",
            "characteristics": {
                "is_stereo": True,
                "energy_ratio": 2.5,
                "cross_correlation": 0.3,
                "duration": 120
            }
        },
        {
            "name": "Poor stereo separation", 
            "characteristics": {
                "is_stereo": True,
                "energy_ratio": 1.1,
                "cross_correlation": 0.9,
                "duration": 180
            }
        },
        {
            "name": "Mono audio",
            "characteristics": {
                "is_stereo": False,
                "energy_ratio": 1.0,
                "cross_correlation": 1.0,
                "duration": 90
            }
        }
    ]
    
    print("=== Diarization Configuration Test ===")
    print(f"Strategy priorities: {config.strategy_priorities}")
    print(f"Confidence thresholds: {config.confidence_thresholds}")
    print()
    
    for test_case in test_cases:
        print(f"Test case: {test_case['name']}")
        print(f"Characteristics: {test_case['characteristics']}")
        
        strategies = config.get_recommended_strategies(test_case['characteristics'])
        print(f"Recommended strategies: {strategies}")
        
        print(f"Should apply LLM correction at 0.6 confidence: {config.should_apply_llm_correction(0.6)}")
        print(f"Is 0.6 confidence acceptable: {config.is_confidence_acceptable(0.6)}")
        print(f"Fallback strategy: {config.get_fallback_strategy()}")
        print("-" * 50)