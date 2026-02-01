# Use a lightweight Python base image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install system dependencies (needed for some ML libraries)
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source code and the TRAINED MODEL
# Note: Ensure you have run src/trainer.py locally so models/model.joblib exists!
COPY src/ src/
COPY app/ app/
COPY models/ models/

# Expose the port (informative only, Render ignores this)
EXPOSE 8000

# Command to run the application
# We use shell form to properly expand the $PORT variable provided by Render
CMD sh -c "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"