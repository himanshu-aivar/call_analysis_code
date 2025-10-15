#!/usr/bin/env python3
"""
LLM Processor for Post-Call Analysis - Channel-Based Speaker Identification

This script takes WhisperX + Pyannote transcription data and processes it through an LLM
using channel-based speaker identification for stereo call recordings.

Updated to use AWS Bedrock inference profile ONLY with channel-based speaker roles.
"""

import json
import os
import sys
import re
from typing import Dict, List, Any
import boto3
from pathlib import Path
from datetime import datetime

# Import retry utilities
from retry_utils import AWSRetryUtils, LambdaRetryUtils, retry_with_circuit_breaker

class LLMProcessor:
    def __init__(self, region: str = "us-east-1",
                 inference_profile_arn: str = None):
        """
        Initialize the LLM processor with AWS Bedrock inference profile ONLY.
        Uses channel-based speaker identification for stereo recordings.
        
        Args:
            region: AWS region for Bedrock
            inference_profile_arn: Specific inference profile ARN to use
        """
        if not inference_profile_arn:
            raise ValueError("Inference profile ARN is required - no on-demand models allowed")
        
        self.inference_profile_arn = inference_profile_arn
        self.region = region
        
        # Dynamic channel-based role mapping - will be populated from Sarvam AI output
        self.CHANNEL_ROLES = {}
        
        print(f"Initializing LLM Processor with channel-based speaker identification")
        print(f"Channel mapping: {self.CHANNEL_ROLES}")
        print(f"Using inference profile: {inference_profile_arn}")
        
        # Initialize Bedrock client for the specific region
        try:
            print(f"Initializing AWS Bedrock client for region: {region}...")
            self.bedrock = boto3.client(
                service_name='bedrock-runtime',
                region_name=region
            )
            print("✓ Bedrock client initialized successfully")
        except Exception as e:
            print(f"✗ Failed to initialize Bedrock client: {str(e)}")
            raise Exception(f"Failed to initialize Bedrock client in {region}: {str(e)}")
        
        # Load the PCA prompt
        print("Loading channel-based PCA prompt...")
        self.pca_prompt = self._load_pca_prompt()
        print(f"✓ Channel-based PCA prompt loaded successfully ({len(self.pca_prompt)} characters)")
    
    def _invoke_model_with_profile(self, request_body: dict) -> dict:
        """Invoke Bedrock model using ONLY the inference profile ARN."""
        try:
            print(f"Invoking model using inference profile: {self.inference_profile_arn}")
            
            # Use invoke_model for inference profiles (not invoke_model_with_response_stream)
            response = self.bedrock.invoke_model(
                modelId=self.inference_profile_arn,
                body=json.dumps(request_body)
            )
            
            # Parse the response body
            response_body = json.loads(response.get('body').read())
            return response_body
                
        except Exception as e:
            print(f"✗ Error invoking inference profile: {str(e)}")
            # Don't fall back to on-demand - fail fast
            raise Exception(f"Inference profile failed: {str(e)}. No on-demand fallback available.")
    
    def _load_pca_prompt(self) -> str:
        """Load the PCA prompt optimized for channel-based speaker identification."""
        print("Loading PCA prompt for channel-based analysis")
        prompt_content = """# Post-Call Analysis Instructions - Channel-Based Speaker Identification

You are an expert in analyzing customer service call transcripts where speaker roles are PRE-IDENTIFIED based on audio channels from stereo recordings.


## YOUR ANALYSIS TASK

Focus exclusively on analyzing the conversation content:

### 1. SENTIMENT ANALYSIS
For each speaker turn, determine sentiment:
- **Positive:** Satisfaction, gratitude, enthusiasm, agreement, positive resolution
- **Negative:** Frustration, anger, disappointment, complaints, dissatisfaction  
- **Neutral:** Factual statements, routine exchanges, procedural responses

### 2. KPI DETECTION
Identify these key performance indicators:
- **Complaint:** Direct expressions of dissatisfaction
- **Disinterest:** Lack of engagement, dismissive responses
- **Cancellation:** Requests to cancel services, accounts, or orders
- **Escalation:** Requests for supervisors, managers, or higher-level support
- **Resolution:** Successful problem-solving, issue closure
- **Acknowledgement:** Recognition of issues, empathy statements

### 3. KEY POINTS IDENTIFICATION
Identify important moments:
- **Complaint:** Customer complaints or issues raised
- **Resolution:** Problem resolution or positive outcomes
- **Escalation:** Requests for escalation or supervisor involvement
- **Other:** Other significant conversation moments

### 4. CALL SUMMARY
Provide comprehensive assessment:
- **Primary Issue:** Main topic or problem discussed
- **Resolution Status:** Whether and how the issue was resolved
- **Customer Satisfaction:** Overall customer satisfaction level
- **Agent Performance:** Quality of agent's service delivery
- **Customer Problem:** Detailed description of the customer's specific issue
- **Solution Provided:** Specific actions or solutions the agent provided

## ANALYSIS PROCESS

1. **Review the pre-labeled transcript** with Agent/Customer roles already assigned
2. **Analyze conversation flow** and content for insights
3. **Identify sentiment patterns** for each speaker throughout the call
4. **Detect KPIs and key moments** in the conversation
5. **Assess overall call outcome** and satisfaction levels
6. **Provide comprehensive summary** with actionable insights

## QUALITY STANDARDS

- **Content Focus:** Analyze what is said, not who is speaking (roles are pre-determined)
- **Accuracy:** Prioritize accurate sentiment and KPI detection
- **Consistency:** Apply the same analysis criteria throughout the conversation
- **Context Awareness:** Consider the full conversation context for better insights
- **Business Relevance:** Focus on metrics that matter for call center operations

## REQUIRED JSON OUTPUT FORMAT

After analyzing the transcript, provide your analysis in the following JSON format:

```json
{
  "call_summary": {
    "primary_issue": "string - main issue or topic discussed",
    "resolution_status": "Resolved|Partially_Resolved|Unresolved|Escalated",
    "customer_satisfaction": "Satisfied|Neutral|Dissatisfied",
    "agent_performance": "Excellent|Good|Fair|Poor", 
    "customer_problem": "string - What specific problem or issue did the customer contact support about? Be detailed and specific.",
    "solution_provided": "string - What solution, assistance, or action did the agent provide to address the customer's problem? Include specific steps taken.",
    "customer_satisfaction_kpi": "Satisfied|Escalated|Unresolved"
  },
  "key_points": [
    {
      "summary": "string - summary of the key point",
      "category": "Complaint|Resolution|Escalation|Other",
      "impact": "High|Medium|Low"
    }
  ],
  "analysis_notes": "string - general analysis notes about the conversation and any notable patterns or insights"
}
```

**IMPORTANT:** 
- Ensure the JSON is properly formatted with no syntax errors
- Use the exact field names and valid enum values as specified above
- Focus on content analysis since speaker roles are already determined by channel separation
- For `customer_problem`, be detailed and specific about what the customer contacted support about
- For `solution_provided`, include specific steps the agent took to address the problem
- For `customer_satisfaction_kpi`, use: Satisfied = customer accepted solution, Escalated = requested supervisor/higher level, Unresolved = problem not resolved to customer's satisfaction"""
        
        print(f"✓ Channel-based PCA prompt loaded successfully ({len(prompt_content)} characters)")
        return prompt_content
    
    def _create_dynamic_channel_mapping(self, segments: List[Dict]) -> Dict[str, str]:
        """
        Create intelligent channel mapping using LLM analysis of conversation content.
        Falls back to heuristic mapping if LLM analysis fails.
        
        Args:
            segments: List of segments with speaker information
            
        Returns:
            Dict mapping speaker IDs to roles
        """
        # Extract unique speakers from segments
        speakers = set()
        for segment in segments:
            speaker = segment.get("speaker", "Unknown")
            if speaker and speaker != "Unknown":
                speakers.add(speaker)
        
        # Sort speakers to ensure consistent mapping
        sorted_speakers = sorted(list(speakers))
        
        print(f"Found {len(sorted_speakers)} unique speakers: {sorted_speakers}")
        
        # Try LLM-based mapping first
        try:
            llm_mapping = self._llm_based_speaker_mapping(segments, sorted_speakers)
            if llm_mapping:
                print(f"✅ LLM-based mapping successful: {llm_mapping}")
                return llm_mapping
            else:
                print("⚠️ LLM mapping returned empty, falling back to heuristic mapping")
        except Exception as e:
            print(f"⚠️ LLM mapping failed: {str(e)}, falling back to heuristic mapping")
        
        # Fallback to heuristic mapping
        channel_mapping = self._heuristic_speaker_mapping(sorted_speakers)
        
        # Add fallback mappings
        channel_mapping["unknown"] = "Unknown"
        channel_mapping["Unknown"] = "Unknown"
        
        print(f"Created heuristic channel mapping: {channel_mapping}")
        return channel_mapping
    
    def _llm_based_speaker_mapping(self, segments: List[Dict], speakers: List[str]) -> Dict[str, str]:
        """
        Use LLM to intelligently map speakers to Agent/Customer roles based on conversation content.
        
        Args:
            segments: List of segments with speaker information
            speakers: List of unique speaker IDs
            
        Returns:
            Dict mapping speaker IDs to roles, or None if failed
        """
        print("🤖 Starting LLM-based speaker mapping analysis...")
        
        # Create conversation sample for analysis (first 10 segments or all if less)
        sample_segments = segments[:10] if len(segments) > 10 else segments
        
        # Build conversation context
        conversation_context = []
        for segment in sample_segments:
            speaker = segment.get("speaker", "Unknown")
            text = segment.get("text", "").strip()
            if text and speaker in speakers:
                conversation_context.append(f"{speaker}: {text}")
        
        if not conversation_context:
            print("❌ No valid conversation context found for LLM analysis")
            return None
        
        conversation_text = "\n".join(conversation_context)
        
        # Create LLM prompt for speaker role identification
        speaker_mapping_prompt = f"""# Speaker Role Identification Task

You are an expert at analyzing customer service call transcripts to identify speaker roles.

## CONVERSATION CONTEXT
Here are the first few segments of a customer service call:

{conversation_text}

## SPEAKERS TO ANALYZE
The speakers in this conversation are: {', '.join(speakers)}

## YOUR TASK
Analyze the conversation content and determine which speakers are:
- **Agent**: Customer service representatives, support staff, company employees
- **Customer**: People calling for help, making requests, or seeking assistance

## ANALYSIS CRITERIA
Look for these indicators:

**Agent Indicators:**
- Greeting customers ("Hello", "How can I help", "Thank you for calling")
- Asking for account information ("Can I get your account number", "What's your name")
- Providing solutions ("Let me help you with that", "I can assist you")
- Company-specific language ("Our system", "Let me check your account")
- Professional, helpful tone
- Asking clarifying questions about problems

**Customer Indicators:**
- Stating problems or issues ("I'm having trouble", "My account is not working")
- Asking for help ("Can you help me", "I need assistance")
- Providing personal information when asked
- Expressing frustration or satisfaction
- Making requests or complaints

## OUTPUT FORMAT
Provide your analysis in this exact JSON format:

```json
{{
  "speaker_roles": {{
    "SPEAKER_XX": "Agent|Customer",
    "SPEAKER_YY": "Agent|Customer"
  }},
  "reasoning": "Brief explanation of your role assignments based on conversation content",
  "confidence": "High|Medium|Low"
}}
```

**IMPORTANT:**
- Use only "Agent" or "Customer" as role values
- Include ALL speakers from the list in your mapping
- Base decisions on conversation content, not speaker names or order
- If uncertain, use "Customer" as default (customers are more variable in behavior)"""

        try:
            # Prepare Bedrock request
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "temperature": 0.1,
                "top_p": 0.9,
                "messages": [
                    {
                        "role": "user",
                        "content": speaker_mapping_prompt
                    }
                ]
            }
            
            print("🔄 Calling Bedrock for speaker role analysis...")
            
            # Call Bedrock
            response_body = self._invoke_model_with_profile(request_body)
            
            # Extract JSON from response
            llm_response = ""
            if 'content' in response_body and len(response_body['content']) > 0:
                content = response_body['content'][0]
                if content.get('type') == 'text':
                    llm_response = content.get('text', '')
            
            if not llm_response:
                print("❌ No text response from LLM")
                return None
            
            # Parse JSON from LLM response
            mapping_data = self._extract_json_from_text(llm_response)
            
            if not mapping_data or 'speaker_roles' not in mapping_data:
                print("❌ Invalid JSON structure from LLM")
                return None
            
            speaker_roles = mapping_data.get('speaker_roles', {})
            reasoning = mapping_data.get('reasoning', 'No reasoning provided')
            confidence = mapping_data.get('confidence', 'Low')
            
            print(f"✅ LLM Analysis Results:")
            print(f"   Reasoning: {reasoning}")
            print(f"   Confidence: {confidence}")
            print(f"   Mapping: {speaker_roles}")
            
            # Validate that all speakers are mapped
            mapped_speakers = set(speaker_roles.keys())
            expected_speakers = set(speakers)
            
            if mapped_speakers != expected_speakers:
                print(f"⚠️ Speaker mismatch - Expected: {expected_speakers}, Got: {mapped_speakers}")
                # Fill in missing speakers with fallback
                for speaker in expected_speakers - mapped_speakers:
                    speaker_roles[speaker] = "Customer"  # Default to customer
                    print(f"   Added fallback mapping: {speaker} -> Customer")
            
            # Validate role values
            valid_roles = {"Agent", "Customer"}
            for speaker, role in speaker_roles.items():
                if role not in valid_roles:
                    print(f"⚠️ Invalid role '{role}' for {speaker}, defaulting to Customer")
                    speaker_roles[speaker] = "Customer"
            
            return speaker_roles
            
        except Exception as e:
            print(f"❌ LLM-based mapping failed: {str(e)}")
            return None
    
    def _heuristic_speaker_mapping(self, sorted_speakers: List[str]) -> Dict[str, str]:
        """
        Fallback heuristic mapping when LLM analysis fails.
        
        Args:
            sorted_speakers: List of sorted speaker IDs
            
        Returns:
            Dict mapping speaker IDs to roles
        """
        print("🔄 Using heuristic fallback mapping...")
        
        channel_mapping = {}
        
        if len(sorted_speakers) == 1:
            # Single speaker - likely agent
            channel_mapping[sorted_speakers[0]] = "Agent"
        elif len(sorted_speakers) == 2:
            # Two speakers - typically agent and customer
            channel_mapping[sorted_speakers[0]] = "Agent"
            channel_mapping[sorted_speakers[1]] = "Customer"
        elif len(sorted_speakers) >= 3:
            # Multiple speakers - assign roles based on common patterns
            # SPEAKER_00, SPEAKER_01 typically agents, SPEAKER_02+ typically customers
            for i, speaker in enumerate(sorted_speakers):
                if "SPEAKER_00" in speaker or "SPEAKER_01" in speaker:
                    channel_mapping[speaker] = "Agent"
                elif "SPEAKER_02" in speaker or i >= 2:
                    channel_mapping[speaker] = "Customer"
                else:
                    channel_mapping[speaker] = "Agent"  # Default to agent for unclear cases
        
        return channel_mapping
    
    def format_transcript_for_llm(self, whisperx_data: Dict[str, Any]) -> str:
        """
        Format WhisperX + Pyannote data with channel-based speaker roles.
        Assigns Agent/Customer roles based on audio channel mapping.
        
        Args:
            whisperx_data: The WhisperX + Pyannote JSON data or Ensemble JSON data
            
        Returns:
            Formatted transcript string with channel-based role assignments
        """
        print("Formatting transcript with channel-based speaker identification...")
        transcript_lines = []
        
        # Detect data format and extract segments accordingly
        segments = []
        call_id = whisperx_data.get("call_id", "Unknown")
        language = whisperx_data.get("language", "Unknown")
        language_prob = whisperx_data.get("language_prob", 0.0)
        
        # Check if this is ensemble format
        if "ensemble_transcription" in whisperx_data:
            print("Detected Ensemble format")
            # Check for sarvam_segments first (new format)
            if "sarvam_segments" in whisperx_data:
                print("Using sarvam_segments from ensemble data")
                segments = whisperx_data.get("sarvam_segments", [])
            # Check for detailed_results (legacy format)
            elif "detailed_results" in whisperx_data:
                print("Using detailed_results from ensemble data")
                detailed_results = whisperx_data.get("detailed_results", [])
                if detailed_results and len(detailed_results) > 0:
                    segments = detailed_results[0].get("segments", [])
            # Use ensemble transcription as fallback if no segments
            if not segments:
                ensemble_text = whisperx_data.get("ensemble_transcription", "")
                if ensemble_text:
                    segments = [{"start": 0, "end": 0, "text": ensemble_text, "speaker": "Unknown"}]
        else:
            print("Detected WhisperX-Pyannote format")
            # Standard WhisperX format
            segments = whisperx_data.get("segments", [])
        
        print(f"Processing call ID: {call_id}, Language: {language} (confidence: {language_prob:.2f})")
        print(f"Found {len(segments)} segments to process with dynamic channel-based roles")
        
        # Create dynamic channel mapping based on actual speakers from Sarvam AI
        self.CHANNEL_ROLES = self._create_dynamic_channel_mapping(segments)
        
        transcript_lines.append(f"Call ID: {call_id}")
        transcript_lines.append(f"Language: {language} (confidence: {language_prob:.2f})")
        transcript_lines.append(f"Speaker Identification: Dynamic Channel-based (from Sarvam AI output)")
        transcript_lines.append("=" * 50)
        transcript_lines.append("")
        
        # Process segments with dynamic channel-based role assignment
        role_assignments = {}
        for i, segment in enumerate(segments):
            speaker = segment.get("speaker", "Unknown")
            text = segment.get("text", "")
            start = segment.get("start", 0)
            end = segment.get("end", 0)
            
            # Assign role based on channel mapping
            role = self.CHANNEL_ROLES.get(speaker, "Unknown")
            
            # Track role assignments for summary
            if speaker not in role_assignments:
                role_assignments[speaker] = role
            
            # Preserve confidence scores and other metadata
            confidence = segment.get("confidence", 0.0)
            avg_logprob = segment.get("avg_logprob", 0.0)
            no_speech_prob = segment.get("no_speech_prob", 0.0)
            
            # Format timestamp as MM:SS
            start_time = self._format_timestamp(start)
            end_time = self._format_timestamp(end)
            
            # Enhanced transcript line with channel-based role
            transcript_line = f"[{start_time}-{end_time}] {speaker} ({role}): {text}"
            if confidence > 0:
                transcript_line += f" [confidence: {confidence:.2f}]"
            if avg_logprob > 0:
                transcript_line += f" [logprob: {avg_logprob:.2f}]"
            if no_speech_prob > 0:
                transcript_line += f" [no_speech: {no_speech_prob:.2f}]"
            
            transcript_lines.append(transcript_line)
            
            # Print progress every 10 segments
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(segments)} segments...")
        
        # Add role assignment summary
        transcript_lines.append("")
        transcript_lines.append("=== CHANNEL-BASED ROLE ASSIGNMENTS ===")
        for speaker, role in role_assignments.items():
            transcript_lines.append(f"{speaker} -> {role}")
        transcript_lines.append("=" * 50)
        
        transcript = "\n".join(transcript_lines)
        print(f"✓ Transcript formatted with channel-based roles ({len(transcript)} characters)")
        print(f"Role assignments: {role_assignments}")
        return transcript
    
    def _format_timestamp(self, seconds: float) -> str:
        """Convert seconds to MM:SS format."""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def process_transcript(self, whisperx_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process transcript using channel-based speaker identification."""
        print("\n=== Starting Channel-Based LLM Processing ===")
        
        # Format the transcript with channel-based roles
        transcript = self.format_transcript_for_llm(whisperx_data)
        
        # Print transcription for debugging (simplified)
        print("\n=== CHANNEL-BASED TRANSCRIPTION ===")
        
        # Extract and print conversation lines with roles
        segments = []
        if "ensemble_transcription" in whisperx_data:
            # Check for sarvam_segments first (new format)
            if "sarvam_segments" in whisperx_data:
                segments = whisperx_data.get("sarvam_segments", [])
            # Check for detailed_results (legacy format)
            elif "detailed_results" in whisperx_data:
                detailed_results = whisperx_data.get("detailed_results", [])
                if detailed_results and len(detailed_results) > 0:
                    segments = detailed_results[0].get("segments", [])
        else:
            segments = whisperx_data.get("segments", [])
        
        for segment in segments:
            speaker = segment.get("speaker", "Unknown")
            text = segment.get("text", "")
            start = segment.get("start", 0)
            end = segment.get("end", 0)
            role = self.CHANNEL_ROLES.get(speaker, "Unknown")
            
            # Format timestamp as MM:SS
            start_time = self._format_timestamp(start)
            end_time = self._format_timestamp(end)
            
            print(f"[{start_time}-{end_time}] {speaker} ({role}): {text}")
        
        print("=== END CHANNEL-BASED TRANSCRIPTION ===\n")
        
        try:
            # Prepare the request body for Claude 3.5 with JSON format in prompt
            print("Preparing Bedrock request for Claude 3.5 with channel-based analysis...")
            
            # Create the full prompt with transcript
            full_prompt = f"{self.pca_prompt}\n\n## TRANSCRIPT TO ANALYZE\n\n{transcript}"
            
            request_body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 4000,
                "temperature": 0.1,
                "top_p": 0.9,
                "messages": [
                    {
                        "role": "user",
                        "content": full_prompt
                    }
                ]
            }
            
            print(f"🤖 Claude 3.5 AI processing with channel-based approach...")
            
            # Use ONLY the inference profile - no fallback
            response_body = self._invoke_model_with_profile(request_body)
            
            print("✓ Bedrock inference profile call completed successfully")
            
            # Extract JSON data from response
            extracted_data = self._extract_json_from_response(response_body)
            
            if extracted_data:
                print(f"✅ Claude 3.5 AI processing completed successfully: {len(extracted_data)} fields extracted")
                print(f"🏷️ Extracted field names: {list(extracted_data.keys())}")
                
                # Convert response to our expected format with channel-based roles
                converted_data = self._convert_tool_response_to_analysis(extracted_data, whisperx_data)
                
                print("=== Channel-Based LLM Processing Completed ===\n")
                return converted_data
            else:
                print("🔍 No JSON data extracted from inference profile")
                # Create minimal structure since we can't use on-demand
                return self._create_minimal_structure_from_inference_failure(whisperx_data)
                
        except Exception as e:
            print(f"✗ Error during inference profile processing: {str(e)}")
            # No on-demand fallback - create minimal structure
            return self._create_minimal_structure_from_inference_failure(whisperx_data)
    
    def _extract_json_from_response(self, response_body: Dict[str, Any]) -> Dict[str, Any]:
        """Extract JSON data from Claude 3.5 text response."""
        try:
            print("Extracting JSON from response...")
            
            # Get the text response from Claude 3.5
            llm_response = ""
            if 'content' in response_body and len(response_body['content']) > 0:
                content = response_body['content'][0]
                if content.get('type') == 'text':
                    llm_response = content.get('text', '')
            
            if not llm_response:
                print("✗ No text response found")
                return {}
            
            print(f"✓ Text response extracted ({len(llm_response)} characters)")
            
            # Extract JSON from the text response
            json_data = self._extract_json_from_text(llm_response)
            
            if json_data:
                print(f"✓ JSON data extracted successfully")
                return json_data
            else:
                print("✗ No valid JSON found in response")
                return {}
            
        except Exception as e:
            print(f"✗ Error extracting JSON from response: {str(e)}")
            return {}
    
    def _extract_json_from_text(self, text: str) -> Dict[str, Any]:
        """Extract JSON from text response with robust parsing."""
        try:
            print("  Looking for JSON in text response...")
            
            # Look for JSON code blocks first
            json_start_markers = ['```json', '```JSON', '```']
            json_end_markers = ['```']
            
            for start_marker in json_start_markers:
                start_idx = text.find(start_marker)
                if start_idx != -1:
                    # Find the start of JSON content after the marker
                    content_start = start_idx + len(start_marker)
                    # Find the next newline and start after it
                    newline_idx = text.find('\n', content_start)
                    if newline_idx != -1:
                        content_start = newline_idx + 1
                    
                    # Find the end marker
                    end_marker_pos = text.find('```', content_start)
                    if end_marker_pos != -1:
                        # Find the last } before the end marker
                        end_idx = text.rfind('}', content_start, end_marker_pos)
                        if end_idx != -1:
                            json_str = text[content_start:end_idx + 1].strip()
                            try:
                                parsed_json = json.loads(json_str)
                                print(f"  ✓ JSON extracted from code block")
                                return parsed_json
                            except json.JSONDecodeError:
                                continue
            
            # If no code block found, look for JSON directly
            start_idx = text.find('{')
            end_idx = text.rfind('}')
            
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                json_str = text[start_idx:end_idx + 1]
                try:
                    parsed_json = json.loads(json_str)
                    print(f"  ✓ JSON extracted directly from text")
                    return parsed_json
                except json.JSONDecodeError:
                    pass
            
            print("  ✗ No valid JSON found in text")
            return {}
            
        except Exception as e:
            print(f"  ✗ Error extracting JSON from text: {str(e)}")
            return {}
    
    def _convert_tool_response_to_analysis(self, extracted_data: Dict[str, Any], original_data: Dict[str, Any]) -> Dict[str, Any]:
        """Convert tool response to analysis format using channel-based speaker roles."""
        print("Converting tool response with dynamic channel-based speaker roles...")
        
        # Detect data format and extract segments accordingly
        original_segments = []
        if "ensemble_transcription" in original_data:
            print("Detected Ensemble format for channel-based analysis conversion")
            # Check for sarvam_segments first (new format)
            if "sarvam_segments" in original_data:
                print("Using sarvam_segments from ensemble data for analysis conversion")
                original_segments = original_data.get("sarvam_segments", [])
            # Check for detailed_results (legacy format)
            elif "detailed_results" in original_data:
                print("Using detailed_results from ensemble data for analysis conversion")
                detailed_results = original_data.get("detailed_results", [])
                if detailed_results and len(detailed_results) > 0:
                    original_segments = detailed_results[0].get("segments", [])
            # Use ensemble transcription as fallback if no segments
            if not original_segments:
                ensemble_text = original_data.get("ensemble_transcription", "")
                if ensemble_text:
                    original_segments = [{"start": 0, "end": 0, "text": ensemble_text, "speaker": "Unknown"}]
        else:
            print("Detected WhisperX-Pyannote format for channel-based analysis conversion")
            original_segments = original_data.get("segments", [])
        
        lines = []
        role_assignments = {}
        
        for segment in original_segments:
            speaker = segment.get("speaker", "Unknown")
            
            # Assign role based on predefined channel mapping
            role = self.CHANNEL_ROLES.get(speaker, "Unknown")
            role_assignments[speaker] = role
            
            # Preserve original WhisperX metadata
            confidence = segment.get("confidence", 0.0)
            avg_logprob = segment.get("avg_logprob", 0.0)
            no_speech_prob = segment.get("no_speech_prob", 0.0)
            
            line = {
                "speaker": speaker,
                "text": segment.get("text", ""),
                "timestamp": [segment.get("start", 0), segment.get("end", 0)],
                "role": role,  # Pre-determined by channel mapping
                "sentiment": "Neutral",  # Will be filled by LLM analysis if available
                "kpi": [],
                "confidence": self._calculate_confidence_level(confidence, avg_logprob, no_speech_prob),
                # Preserve original metadata
                "whisper_confidence": confidence,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob
            }
            lines.append(line)
        
        # Extract tool response data
        call_summary = extracted_data.get("call_summary", {})
        key_points = extracted_data.get("key_points", [])
        analysis_notes = extracted_data.get("analysis_notes", "")
        
        print(f"Applied channel-based roles: {role_assignments}")
        mapped_speakers = len([l for l in lines if l["role"] != "Unknown"])
        unmapped_speakers = len([l for l in lines if l["role"] == "Unknown"])
        
        # Create final result with enhanced metadata
        converted_data = {
            "lines": lines,
            "key_points": key_points,
            "call_summary": call_summary,
            "analysis_notes": analysis_notes,
            "metadata": {
                "total_segments": len(lines),
                "mapped_speakers": mapped_speakers,
                "unmapped_speakers": unmapped_speakers,
                "processing_quality": "High" if unmapped_speakers == 0 else "Medium",
                "speaker_identification_method": "dynamic_channel_based",
                "channel_role_mapping": self.CHANNEL_ROLES,
                "role_assignments": role_assignments
            }
        }
        
        print(f"Final converted data contains {len(lines)} lines, {len(key_points)} key points")
        print(f"Processing quality: {converted_data['metadata']['processing_quality']}")
        print(f"Speaker identification method: channel_based")
        return converted_data
    
    def _calculate_confidence_level(self, confidence: float, avg_logprob: float, no_speech_prob: float) -> str:
        """Calculate confidence level based on WhisperX metadata."""
        if confidence > 0.9 and avg_logprob > -0.5 and no_speech_prob < 0.1:
            return "High"
        elif confidence > 0.7 and avg_logprob > -1.0 and no_speech_prob < 0.3:
            return "Medium"
        elif confidence > 0.5:
            return "Low"
        else:
            return "Very Low"
    
    def _create_minimal_structure_from_inference_failure(self, whisperx_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a minimal structure when inference profile processing fails."""
        print("Creating minimal structure from inference failure with dynamic channel-based roles...")
        
        # Detect data format and extract segments accordingly
        original_segments = []
        if "ensemble_transcription" in whisperx_data:
            print("Detected Ensemble format for minimal structure from failure")
            # Check for sarvam_segments first (new format)
            if "sarvam_segments" in whisperx_data:
                print("Using sarvam_segments from ensemble data for minimal structure")
                original_segments = whisperx_data.get("sarvam_segments", [])
            # Check for detailed_results (legacy format)
            elif "detailed_results" in whisperx_data:
                print("Using detailed_results from ensemble data for minimal structure")
                detailed_results = whisperx_data.get("detailed_results", [])
                if detailed_results and len(detailed_results) > 0:
                    original_segments = detailed_results[0].get("segments", [])
            # Use ensemble transcription as fallback if no segments
            if not original_segments:
                ensemble_text = whisperx_data.get("ensemble_transcription", "")
                if ensemble_text:
                    original_segments = [{"start": 0, "end": 0, "text": ensemble_text, "speaker": "Unknown"}]
        else:
            print("Detected WhisperX-Pyannote format for minimal structure from failure")
            original_segments = whisperx_data.get("segments", [])
        
        # Create dynamic channel mapping for minimal structure as well
        if original_segments:
            self.CHANNEL_ROLES = self._create_dynamic_channel_mapping(original_segments)
        
        lines = []
        role_assignments = {}
        
        for segment in original_segments:
            speaker = segment.get("speaker", "Unknown")
            
            # Assign role based on channel mapping even in failure case
            role = self.CHANNEL_ROLES.get(speaker, "Unknown")
            role_assignments[speaker] = role
            
            # Preserve original WhisperX metadata
            confidence = segment.get("confidence", 0.0)
            avg_logprob = segment.get("avg_logprob", 0.0)
            no_speech_prob = segment.get("no_speech_prob", 0.0)
            
            line = {
                "speaker": speaker,
                "text": segment.get("text", ""),
                "timestamp": [segment.get("start", 0), segment.get("end", 0)],
                "role": role,  # Still use channel-based role assignment
                "sentiment": "Neutral",
                "kpi": [],
                "confidence": self._calculate_confidence_level(confidence, avg_logprob, no_speech_prob),
                # Preserve original metadata
                "whisper_confidence": confidence,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob
            }
            lines.append(line)
        
        # Create minimal structure with channel-based info
        minimal_structure = {
            "lines": lines,
            "key_points": [],
            "call_summary": {
                "primary_issue": "Analysis failed - using minimal structure with channel-based roles",
                "resolution_status": "Unknown",
                "customer_satisfaction": "Unknown",
                "agent_performance": "Unknown",
                "processing_note": "LLM processing failed, using fallback structure with channel-based speaker identification"
            },
            "analysis_notes": "Processing failed - minimal analysis structure used. Channel-based speaker roles preserved from original WhisperX data.",
            "metadata": {
                "total_segments": len(lines),
                "mapped_speakers": len([l for l in lines if l["role"] != "Unknown"]),
                "unmapped_speakers": len([l for l in lines if l["role"] == "Unknown"]),
                "processing_quality": "Low",
                "processing_status": "Failed",
                "preserved_whisper_metadata": True,
                "speaker_identification_method": "dynamic_channel_based",
                "channel_role_mapping": self.CHANNEL_ROLES,
                "role_assignments": role_assignments
            }
        }
        
        print(f"Created minimal structure from inference failure with {len(lines)} lines")
        print(f"Channel-based roles preserved: {role_assignments}")
        return minimal_structure
    
    def save_analysis(self, analysis: Dict[str, Any], output_path: str):
        """
        Save the analysis results to a JSON file.
        
        Args:
            analysis: The analysis results
            output_path: Path to save the JSON file
        """
        print(f"Saving analysis to: {output_path}")
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(analysis, f, indent=2, ensure_ascii=False)
            print(f"✓ Analysis saved successfully to: {output_path}")
        except Exception as e:
            print(f"✗ Error saving analysis: {str(e)}")
            raise


def update_analysis_status(call_id: str, analysis_metadata: Dict[str, Any], status: str = 'completed'):
    """Update unified DynamoDB table with analysis status"""
    try:
        import boto3
        from datetime import datetime
        
        table_name = os.environ.get('DYNAMODB_TABLE')
        if not table_name:
            print("DYNAMODB_TABLE environment variable is required")
            return False

        dynamodb = boto3.resource('dynamodb')
        table = dynamodb.Table(table_name)

        # Use update_item to preserve existing fields and only update specific ones
        current_timestamp = datetime.utcnow().isoformat()
        
        if status == 'completed':
            # First, get the current item to preserve upload_status
            try:
                current_item = table.get_item(Key={'jobid': call_id})
                current_upload_status = current_item.get('Item', {}).get('upload_status', 'completed')
            except:
                current_upload_status = 'completed'  # Default fallback
            
            response = table.update_item(
                Key={'jobid': call_id},
                UpdateExpression='SET processing_stage = :stage, updated_at = :updated, analysis_status = :status, analysis_location = :location, analysis_metadata = :metadata, upload_status = :upload_status',
                ExpressionAttributeValues={
                    ':stage': 'analysis',
                    ':updated': current_timestamp,
                    ':status': 'completed',
                    ':location': analysis_metadata.get('output_path'),
                    ':metadata': analysis_metadata,
                    ':upload_status': current_upload_status
                }
            )
        elif status == 'failed':
            response = table.update_item(
                Key={'jobid': call_id},
                UpdateExpression='SET processing_stage = :stage, updated_at = :updated, analysis_status = :status, analysis_error = :error',
                ExpressionAttributeValues={
                    ':stage': 'analysis',
                    ':updated': current_timestamp,
                    ':status': 'failed',
                    ':error': analysis_metadata.get('error', 'Unknown error')
                }
            )

        print(f"Updated unified DynamoDB analysis status for call_id: {call_id} with status: {status}")
        return True
    except Exception as e:
        print(f"Failed to update unified DynamoDB analysis status: {e}")
        return False

@retry_with_circuit_breaker(max_attempts=3, base_delay=1.0, max_delay=30.0)
def update_analysis_status_with_retry(call_id: str, analysis_metadata: Dict[str, Any], status: str = 'completed'):
    """Update unified DynamoDB table with analysis status with retry mechanism"""
    table_name = os.environ.get('DYNAMODB_TABLE')
    if not table_name:
        print("DYNAMODB_TABLE environment variable is required")
        return False

    dynamodb = boto3.resource('dynamodb')
    table = dynamodb.Table(table_name)

    # Use update_item to preserve existing fields and only update specific ones
    current_timestamp = datetime.utcnow().isoformat()
    
    if status == 'completed':
        # First, get the current item to preserve upload_status
        try:
            current_item = AWSRetryUtils.dynamodb_operation(table.get_item, Key={'jobid': call_id})
            current_upload_status = current_item.get('Item', {}).get('upload_status', 'completed')
        except:
            current_upload_status = 'completed'  # Default fallback
        
        AWSRetryUtils.dynamodb_operation(
            table.update_item,
            Key={'jobid': call_id},
            UpdateExpression='SET processing_stage = :stage, updated_at = :updated, analysis_status = :status, analysis_location = :location, analysis_metadata = :metadata, upload_status = :upload_status',
            ExpressionAttributeValues={
                ':stage': 'analysis',
                ':updated': current_timestamp,
                ':status': 'completed',
                ':location': analysis_metadata.get('output_path'),
                ':metadata': analysis_metadata,
                ':upload_status': current_upload_status
            }
        )
    elif status == 'failed':
        AWSRetryUtils.dynamodb_operation(
            table.update_item,
            Key={'jobid': call_id},
            UpdateExpression='SET processing_stage = :stage, updated_at = :updated, analysis_status = :status, analysis_error = :error',
            ExpressionAttributeValues={
                ':stage': 'analysis',
                ':updated': current_timestamp,
                ':status': 'failed',
                ':error': analysis_metadata.get('error', 'Unknown error')
            }
        )
    
    print(f"Updated unified DynamoDB analysis status with retry for call_id: {call_id} with status: {status}")
    return True


@LambdaRetryUtils.with_dead_letter_queue
@LambdaRetryUtils.with_graceful_degradation
def lambda_handler(event, context):
    """
    AWS Lambda handler function for channel-based LLM processing with retry mechanisms.
    
    Args:
        event: Lambda event containing the input data
        context: Lambda context
        
    Returns:
        Dictionary with processing results
    """
    print("=== Channel-Based LLM Lambda Handler Started ===")
    print(f"Event type: {type(event)}")
    print(f"Event keys: {list(event.keys()) if isinstance(event, dict) else 'Not a dict'}")
    # Remove detailed JSON dump to prevent data leakage
    print(f"Event received with {len(str(event))} characters")
    
    try:
        # Extract input data from event - handle multiple formats
        body = None
        
        # Check if it's an API Gateway event
        if isinstance(event, dict) and 'body' in event:
            print("Detected API Gateway event format")
            body = json.loads(event['body']) if isinstance(event['body'], str) else event['body']
        # Check if it's a direct Lambda invocation with the data at root level
        elif isinstance(event, dict):
            print("Detected direct Lambda invocation format")
            body = event
        # Check if it's a string that needs to be parsed
        elif isinstance(event, str):
            print("Detected string event, attempting to parse as JSON")
            body = json.loads(event)
        else:
            print(f"Unexpected event format: {type(event)}")
            raise ValueError(f"Unsupported event format: {type(event)}")
        
        print(f"Parsed body type: {type(body)}")
        print(f"Parsed body keys: {list(body.keys()) if isinstance(body, dict) else 'Not a dict'}")
        # Remove detailed JSON dump to prevent data leakage
        print(f"Parsed body contains {len(str(body))} characters")
        
        # Check if this is an S3 event
        if isinstance(body, dict) and 'Records' in body:
            print("Detected S3 event notification")
            records = body['Records']
            if not records:
                raise ValueError("No records found in S3 event")
            
            # Process the first record (assuming single file upload)
            record = records[0]
            s3_info = record.get('s3', {})
            bucket_name = s3_info.get('bucket', {}).get('name')
            object_key = s3_info.get('object', {}).get('key')
            
            if not bucket_name or not object_key:
                raise ValueError("Missing bucket name or object key in S3 event")
            
            print(f"S3 Event - Bucket: {bucket_name}, Key: {object_key}")
            
            # Prevent recursive loops by checking if this is an analysis file
            if object_key.startswith('analysis/'):
                print(f"⚠️ Skipping analysis file to prevent recursive loop: {object_key}")
                return {
                    'statusCode': 200,
                    'body': json.dumps({
                        'status': 'skipped',
                        'reason': 'Analysis file detected - preventing recursive loop',
                        'object_key': object_key
                    }),
                    'headers': {'Content-Type': 'application/json'}
                }
            
            # Download the WhisperX data from S3
            print(f"Downloading WhisperX data from s3://{bucket_name}/{object_key}")
            s3_client = boto3.client('s3')
            
            try:
                response = s3_client.get_object(Bucket=bucket_name, Key=object_key)
                whisperx_data = json.loads(response['Body'].read().decode('utf-8'))
                print(f"✓ Successfully downloaded and parsed WhisperX data")
                
                # Extract filename and construct analysis filename
                filename = object_key.split('/')[-1]
                # Remove .json extension and add _analysis.json
                base_filename = filename.replace('.json', '')
                analysis_filename = f"{base_filename}.json"
                
                # Get output bucket from environment variable (different from input bucket)
                output_bucket = os.environ.get('S3_BUCKET_OUTPUT')
                if not output_bucket:
                    raise ValueError("S3_BUCKET_OUTPUT environment variable is required")
                
                # Construct output path using the output bucket (not the input bucket)
                output_s3_path = f"s3://{output_bucket}/analysis/{analysis_filename}"
                print(f"Constructed output path: {output_s3_path}")
                print(f"Input bucket: {bucket_name}, Output bucket: {output_bucket}")
                
            except Exception as e:
                print(f"✗ Error downloading from S3: {str(e)}")
                raise ValueError(f"Failed to download WhisperX data from S3: {str(e)}")
        
        else:
            # Handle direct data input (for testing or other triggers)
            print("Processing direct data input")
            whisperx_data = body.get('whisperx_data') if isinstance(body, dict) else None
            output_s3_path = body.get('output_s3_path') if isinstance(body, dict) else None
            
            print(f"Extracted whisperx_data type: {type(whisperx_data)}")
            print(f"Extracted output_s3_path: {output_s3_path}")
            
            if not whisperx_data:
                print("Available keys in body:")
                if isinstance(body, dict):
                    for key, value in body.items():
                        print(f"  {key}: {type(value)} - {str(value)[:50]}...")
                
                # Try to find data in alternative locations
                if isinstance(body, dict):
                    # Check if the entire body is the whisperx_data
                    if 'call_id' in body and 'segments' in body:
                        print("Found whisperx_data structure in root body")
                        whisperx_data = body
                    # Check if it's nested under 'data' or 'input'
                    elif 'data' in body and isinstance(body['data'], dict):
                        print("Found data in 'data' field")
                        whisperx_data = body['data']
                    elif 'input' in body and isinstance(body['input'], dict):
                        print("Found data in 'input' field")
                        whisperx_data = body['input']
                
                if not whisperx_data:
                    raise ValueError("Missing required field: whisperx_data")
            
            # Always construct output path based on transcription file name pattern
            if not output_s3_path:
                # Try to get filename from the input data or construct from call_id
                if 'call_id' in whisperx_data:
                    call_id = whisperx_data['call_id']
                    # Get S3 bucket from environment variable
                    s3_bucket = os.environ.get('S3_BUCKET_OUTPUT')
                    if not s3_bucket:
                        raise ValueError("S3_BUCKET_OUTPUT environment variable is required")
                    # For direct data input, use call_id as base filename
                    constructed_output_path = f"s3://{s3_bucket}/analysis/{call_id}_analysis.json"
                    output_s3_path = constructed_output_path
                    print(f"Constructed output_s3_path: {output_s3_path}")
                else:
                    raise ValueError("Missing call_id in whisperx_data and no output_s3_path provided")
            else:
                print(f"Using provided output_s3_path: {output_s3_path}")
        
        print(f"Processing call_id: {whisperx_data.get('call_id', 'Unknown')}")
        print(f"Output S3 path: {output_s3_path}")
        
        # Initialize processor with channel-based approach and inference profile ONLY
        print("Initializing channel-based LLM processor with inference profile ONLY...")
        
        # Get inference profile ARN from environment or use the provided one
        inference_profile_arn = os.environ.get(
            'BEDROCK_INFERENCE_PROFILE_ARN',
            'arn:aws:bedrock:ap-south-1:302263040839:inference-profile/apac.anthropic.claude-3-5-sonnet-20240620-v1:0'
        )
        
        # Validate inference profile ARN
        if not inference_profile_arn or 'inference-profile' not in inference_profile_arn:
            raise ValueError("Valid inference profile ARN is required")
        
        # Get region from the ARN (format: arn:aws:bedrock:REGION:ACCOUNT:inference-profile/NAME)
        region = inference_profile_arn.split(':')[3]  # Extract region from ARN
        
        # Override region if BEDROCK_REGION environment variable is set (optional)
        bedrock_region = os.environ.get('BEDROCK_REGION')
        if bedrock_region:
            region = bedrock_region
            print(f"Using BEDROCK_REGION override: {region}")
        
        print(f"Using inference profile: {inference_profile_arn}")
        print(f"Region: {region}")
        print("Channel mapping: Dynamic (based on Sarvam AI output)")
        
        processor = LLMProcessor(
            region=region,
            inference_profile_arn=inference_profile_arn
        )
        
        # Process the transcript with channel-based speaker identification
        print("Starting channel-based transcript processing...")
        analysis = processor.process_transcript(whisperx_data)
        
        # Save to S3 if path provided
        if output_s3_path and output_s3_path.startswith('s3://'):
            print(f"Saving channel-based analysis to S3: {output_s3_path}")
            
            # Print final analysis text content for debugging
            print("\n=== FINAL CHANNEL-BASED ANALYSIS ===")
            
            # Extract and print only the conversation lines with channel-based roles
            lines = analysis.get('lines', [])
            for line in lines:
                speaker = line.get('speaker', 'Unknown')
                text = line.get('text', '')
                role = line.get('role', 'Unknown')
                sentiment = line.get('sentiment', 'Neutral')
                print(f"[{speaker} -> {role} - {sentiment}]: {text}")
            
            print("=== END FINAL CHANNEL-BASED ANALYSIS ===\n")
            
            try:
                # Parse S3 path
                s3_path = output_s3_path.replace('s3://', '')
                bucket, key = s3_path.split('/', 1)
                
                # Upload to S3
                s3_client = boto3.client('s3')
                analysis_json = json.dumps(analysis, indent=2, ensure_ascii=False)
                s3_client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=analysis_json,
                    ContentType='application/json'
                )
                print(f"✓ Channel-based analysis saved to S3: {output_s3_path}")
            except Exception as e:
                print(f"✗ Error saving to S3: {str(e)}")
                raise
        
        # Update analysis status in unified DynamoDB table
        analysis_metadata = {
            'output_path': output_s3_path,
            'total_segments': len(analysis.get('lines', [])),
            'key_points_count': len(analysis.get('key_points', [])),
            'call_summary': analysis.get('call_summary', {}),
            'processing_quality': analysis.get('metadata', {}).get('processing_quality', 'Unknown'),
            'processing_status': analysis.get('metadata', {}).get('processing_status', 'Unknown'),
            'speaker_identification_method': 'channel_based',
            'processing_time': datetime.utcnow().isoformat()
        }
        
        update_analysis_status_with_retry(whisperx_data.get('call_id', 'Unknown'), analysis_metadata, 'completed')
        
        # Prepare response
        call_summary = analysis.get('call_summary', {})
        lines = analysis.get('lines', [])
        key_points = analysis.get('key_points', [])
        metadata = analysis.get('metadata', {})
        
        response = {
            'status': 'success',
            'call_id': whisperx_data.get('call_id', 'Unknown'),
            'analysis': {
                'total_segments': len(lines),
                'key_points_count': len(key_points),
                'call_summary': call_summary,
                'processing_quality': metadata.get('processing_quality', 'Unknown'),
                'processing_status': metadata.get('processing_status', 'Unknown'),
                'speaker_identification_method': 'channel_based'
            },
            'output_path': output_s3_path,
            'processing_time': datetime.utcnow().isoformat()
        }
        
        print("=== Channel-Based LLM Lambda Handler Completed Successfully ===")
        return {
            'statusCode': 200,
            'body': json.dumps(response, indent=2),
            'headers': {
                'Content-Type': 'application/json'
            }
        }
        
    except Exception as e:
        # Update analysis status as failed
        try:
            error_metadata = {
                'error': str(e),
                'speaker_identification_method': 'channel_based',
                'processing_time': datetime.utcnow().isoformat()
            }
            update_analysis_status_with_retry(whisperx_data.get('call_id', 'Unknown') if 'whisperx_data' in locals() else 'Unknown', error_metadata, 'failed')
        except:
            pass  # Don't let analysis status update failure affect the main error response
        
        error_response = {
            'status': 'error',
            'error': str(e),
            'speaker_identification_method': 'channel_based',
            'processing_time': datetime.utcnow().isoformat()
        }
        
        print(f"✗ Channel-Based LLM Lambda Handler Error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps(error_response, indent=2),
            'headers': {
                'Content-Type': 'application/json'
            }
        }


def main():
    """Main function to demonstrate channel-based usage."""
    print("=== Channel-Based LLM Processor for Post-Call Analysis ===")
    
    if len(sys.argv) < 2:
        # Require input file to be provided
        print("Error: Input file must be provided as first argument")
        print("Usage: python lambda_llm_processor.py <input_file> [output_file]")
        sys.exit(1)
    else:
        input_file = sys.argv[1]
        print(f"Using input file: {input_file}")
    
    output_file = sys.argv[2] if len(sys.argv) > 2 else input_file.replace('.json', '_channel_analysis.json')
    print(f"Output will be saved to: {output_file}")
    
    try:
        # Load WhisperX data
        print(f"\nLoading WhisperX data from: {input_file}")
        with open(input_file, 'r', encoding='utf-8') as f:
            whisperx_data = json.load(f)
        print(f"✓ WhisperX data loaded successfully")
        
        # Initialize processor with channel-based approach
        print("\nInitializing channel-based LLM processor...")
        processor = LLMProcessor(
            region="ap-south-1",
            inference_profile_arn="arn:aws:bedrock:ap-south-1:302263040839:inference-profile/apac.anthropic.claude-3-5-sonnet-20240620-v1:0"
        )
        
        # Process the transcript with channel-based speaker identification
        print("\nStarting channel-based transcript processing...")
        analysis = processor.process_transcript(whisperx_data)
        
        # Save results
        print("\nSaving channel-based analysis results...")
        processor.save_analysis(analysis, output_file)
        
        # Print summary
        call_summary = analysis.get('call_summary', {})
        metadata = analysis.get('metadata', {})
        print(f"\n=== Channel-Based Call Analysis Summary ===")
        print(f"Primary Issue: {call_summary.get('primary_issue', 'N/A')}")
        print(f"Resolution Status: {call_summary.get('resolution_status', 'N/A')}")
        print(f"Customer Satisfaction: {call_summary.get('customer_satisfaction', 'N/A')}")
        print(f"Agent Performance: {call_summary.get('agent_performance', 'N/A')}")
        print(f"Speaker Identification: {metadata.get('speaker_identification_method', 'N/A')}")
        
        # Print additional stats
        lines = analysis.get('lines', [])
        key_points = analysis.get('key_points', [])
        print(f"\n=== Processing Statistics ===")
        print(f"Total segments processed: {len(lines)}")
        print(f"Key points identified: {len(key_points)}")
        print(f"Mapped speakers: {metadata.get('mapped_speakers', 0)}")
        print(f"Unmapped speakers: {metadata.get('unmapped_speakers', 0)}")
        print(f"Processing quality: {metadata.get('processing_quality', 'N/A')}")
        
        # Print role assignments
        role_assignments = metadata.get('role_assignments', {})
        if role_assignments:
            print(f"\n=== Channel-Based Role Assignments ===")
            for speaker, role in role_assignments.items():
                print(f"{speaker} -> {role}")
        
        print("\n=== Channel-Based Processing Complete ===")
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()