# Use the slim image as a base
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Install the few system dependencies needed by the headless packages
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*


# Copy and install minimal Python requirements for inference
COPY requirements-infer.txt ./
RUN pip install --no-cache-dir -r requirements-infer.txt

# Copy the rest of the application code
COPY . .

# Command to run the application
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

