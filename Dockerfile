# PCA Multi-Model Batch Container - AWS Batch Job
# Supports WhisperX (GPU) and Sarvam AI (API) models
# Set TRANSCRIPTION_MODEL environment variable to switch models:
# - whisperx (default): Local GPU-based transcription with speaker diarization
# - sarvam_ai: Cloud-based API transcription optimized for Hindi
FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
# Default model configuration (can be overridden at runtime)
ENV TRANSCRIPTION_MODEL=sarvam_ai

# Required environment variables for different models:
# For WhisperX: HF_TOKEN_SECRET_NAME (HuggingFace token in AWS Secrets Manager)
# For Sarvam AI: SARVAM_API_KEY_SECRET_NAME (Sarvam API key in AWS Secrets Manager)
# Common: BATCH_FILES_S3_URI, TRANSCRIPT_OUTPUT_S3, DYNAMODB_TABLE
# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    ffmpeg \
    libsndfile1 \
    build-essential \
    cmake \
    pkg-config \
    libffi-dev \
    libssl-dev \
    libopenblas-dev \
    liblapack-dev \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*
# Create symbolic link for python and pip
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip
WORKDIR /app
# Copy requirements
COPY requirements.txt .
# Install Python dependencies (ensure pip is for python3.10)
RUN python3.10 -m pip install --upgrade pip
RUN python3.10 -m pip install --no-cache-dir --timeout=300 --retries=3 -r requirements.txt
# (Optional) If torchmetrics is NOT in requirements.txt, uncomment the line below
# RUN python3.10 -m pip install --no-cache-dir torchmetrics
# Copy application code
COPY batch_entrypoint.py .
COPY helpers.py .
COPY audio_process.py .
COPY model_config.py .
COPY sarvam_integration.py .
#COPY test_model_config.py .
#COPY setup_test_env.sh .
#COPY optimal_config.py .
COPY data/ ./data/


# Create cache and models directori
RUN mkdir -p /app/cache /app/models
# Make entrypoint and scripts executable
RUN chmod +x batch_entrypoint.py 
# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
# Health check - supports both WhisperX (GPU) and Sarvam AI (API) models
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python3.10 -c "from model_config import get_model_config; config = get_model_config(); print(f'Model: {config.active_model}, GPU: {config.get_required_credentials().get(\"gpu\", False)}')" || exit 1
USER appuser
# Set the entrypoint for batch processing
ENTRYPOINT ["python3.10", "batch_entrypoint.py"]
