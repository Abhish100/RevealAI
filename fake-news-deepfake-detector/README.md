# Fake News & Deepfake Detector

A multi-modal system for detecting fake news and deepfakes using text, image, audio, and video analysis. 

## MVP Quickstart

1. Clone the repo and enter the directory:
   ```bash
   git clone <repo-url>
   cd fake-news-deepfake-detector
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Download and preprocess data:
   ```bash
   python scripts/download_datasets.py
   python scripts/preprocess_text.py
   ```
4. Train the baseline text model:
   ```bash
   python src/training/train_text.py --config configs/text_model_config.yaml
   ```
5. Run the API:
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   ```
6. (Optional) Run the full stack with Docker Compose:
   ```bash
   docker-compose up --build
   ```

## Project Structure
- `src/` - Source code for data, models, training, inference, and API
- `scripts/` - Data download and preprocessing scripts
- `configs/` - Model and API config files
- `notebooks/` - Prototyping and experiments
- `frontend/` - Minimal UI (static or React)
- `tests/` - Unit tests

See the checklist in the main README for step-by-step progress.
