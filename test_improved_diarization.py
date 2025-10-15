#!/usr/bin/env python3
"""
Test Script for Improved Diarization System
"""

import os
import sys
import logging
import json
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

def test_improved_diarization(audio_file: str):
    """Test the improved diarization system"""
    
    print(f"=== Testing Improved Diarization System ===")
    print(f"Audio file: {audio_file}")
    
    if not os.path.exists(audio_file):
        print(f"❌ Error: Audio file not found: {audio_file}")
        return False
    
    try:
        # Import the improved diarization system
        from improved_diarization import improve_diarization_accuracy
        
        # Get HF token from environment (optional)
        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            print(f"✅ HF Token available for WhisperX fallback")
        else:
            print(f"⚠️ No HF Token - WhisperX strategy will be skipped")
        
        # Run improved diarization
        print(f"\n🔄 Running improved diarization...")
        result = improve_diarization_accuracy(audio_file, hf_token)
        
        # Display results
        if result.get("success"):
            print(f"\n✅ SUCCESS!")
            print(f"Strategy used: {result.get('strategy')}")
            print(f"Confidence: {result.get('confidence', 0):.2f}")
            print(f"Audio characteristics: {result.get('audio_characteristics', {})}")
            print(f"Attempted strategies: {result.get('attempted_strategies', [])}")
            
            # Show transcription preview
            transcription = result.get("transcription", "")
            print(f"\nTranscription preview: {transcription[:200]}...")
            
            # Show segments with speaker labels
            segments = result.get("segments", [])
            print(f"\nSegments ({len(segments)} total):")
            
            # Group by speaker
            speakers = {}
            for seg in segments:
                speaker = seg.get("speaker", "Unknown")
                if speaker not in speakers:
                    speakers[speaker] = []
                speakers[speaker].append(seg.get("text", ""))
            
            for speaker, texts in speakers.items():
                total_text = " ".join(texts)
                print(f"  {speaker}: {len(texts)} segments, {len(total_text)} chars")
                print(f"    Sample: {total_text[:100]}...")
            
            # Show strategy results
            all_results = result.get("all_results", {})
            if all_results:
                print(f"\nStrategy Results:")
                for strategy, strategy_result in all_results.items():
                    success = strategy_result.get("success", False)
                    confidence = strategy_result.get("confidence", 0)
                    status = "✅" if success else "❌"
                    print(f"  {status} {strategy}: confidence={confidence:.2f}")
            
            # Check for LLM correction
            if result.get("llm_corrected"):
                print(f"\n🤖 LLM correction was applied")
                llm_analysis = result.get("llm_analysis", {})
                if llm_analysis:
                    call_summary = llm_analysis.get("call_summary", {})
                    print(f"  Primary issue: {call_summary.get('primary_issue', 'N/A')}")
                    print(f"  Resolution: {call_summary.get('resolution_status', 'N/A')}")
                    print(f"  Customer satisfaction: {call_summary.get('customer_satisfaction', 'N/A')}")
            
            return True
            
        else:
            print(f"\n❌ FAILED!")
            print(f"Reason: {result.get('reason')}")
            print(f"Attempted strategies: {result.get('attempted_strategies', [])}")
            
            # Show individual strategy failures
            all_results = result.get("all_results", {})
            if all_results:
                print(f"\nStrategy Failures:")
                for strategy, strategy_result in all_results.items():
                    if not strategy_result.get("success", False):
                        reason = strategy_result.get("reason", "Unknown")
                        print(f"  ❌ {strategy}: {reason}")
            
            return False
            
    except Exception as e:
        print(f"\n💥 Exception occurred: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_configuration():
    """Test diarization configuration"""
    print(f"\n=== Testing Diarization Configuration ===")
    
    try:
        from diarization_config import get_diarization_config
        
        config = get_diarization_config()
        print(f"✅ Configuration loaded successfully")
        print(f"Strategy priorities: {config.strategy_priorities}")
        print(f"Confidence thresholds: {config.confidence_thresholds}")
        
        # Test with sample audio characteristics
        test_characteristics = {
            "is_stereo": True,
            "energy_ratio": 2.0,
            "cross_correlation": 0.4,
            "duration": 120
        }
        
        strategies = config.get_recommended_strategies(test_characteristics)
        print(f"Recommended strategies for test audio: {strategies}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False

def main():
    """Main test function"""
    if len(sys.argv) < 2:
        print("Usage: python test_improved_diarization.py <audio_file>")
        print("Example: python test_improved_diarization.py data_1/sample.wav")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    
    # Test configuration first
    config_success = test_configuration()
    
    # Test improved diarization
    diarization_success = test_improved_diarization(audio_file)
    
    # Summary
    print(f"\n=== Test Summary ===")
    print(f"Configuration test: {'✅ PASS' if config_success else '❌ FAIL'}")
    print(f"Diarization test: {'✅ PASS' if diarization_success else '❌ FAIL'}")
    
    if config_success and diarization_success:
        print(f"\n🎉 All tests passed! The improved diarization system is working.")
        print(f"\nNext steps:")
        print(f"1. Update your main pipeline to use improved_diarization.py")
        print(f"2. Set environment variables to configure strategies:")
        print(f"   - PREFERRED_DIARIZATION_STRATEGY=channel_based")
        print(f"   - MIN_DIARIZATION_CONFIDENCE=0.7")
        print(f"   - DISABLE_LLM_CORRECTION=false")
        print(f"3. Test with your actual call recordings")
    else:
        print(f"\n⚠️ Some tests failed. Check the errors above and fix issues.")
        sys.exit(1)

if __name__ == "__main__":
    main()