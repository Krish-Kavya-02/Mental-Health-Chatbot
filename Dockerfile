FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    nodejs \
    npm \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Set environment variables for Hugging Face and transformers cache
ENV HF_HOME=/app/hf_cache
ENV TRANSFORMERS_CACHE=/app/hf_cache
ENV SENTENCE_TRANSFORMERS_HOME=/app/hf_cache

# Copy requirements and install Python packages.
COPY requirements-backend.txt requirements.txt
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Install and build the optimized Next.js client.
COPY frontend/package*.json frontend/
RUN npm ci --prefix frontend

# Copy your application files
COPY . .
RUN npm run build --prefix frontend


RUN chmod +x /app/entrypoint.sh

# Ensure cache folder exists and is writable
RUN mkdir -p /app/hf_cache && chmod -R 777 /app/hf_cache

# Expose the web client, JSON API, and media transport.
EXPOSE 3000 8000 8503

# Entrypoint
ENTRYPOINT ["/app/entrypoint.sh"]
