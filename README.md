# RecipeForge

An end-to-end deep-learning-based conditional recipe generation system built with PyTorch, Jupyter Notebooks, FastAPI, and Streamlit.

## Project Objective

RecipeForge models conditional recipe generation as a sequence-to-sequence problem:
- **Inputs**: Available ingredients, optional cuisine preference, and optional dietary restrictions (where supported by dataset metadata).
- **Outputs**: Recipe title, structured ingredients, ordered cooking instructions, and estimated preparation time.

### Planned Model Architectures
1. **GRU Encoder-Decoder** (baseline)
2. **LSTM Encoder-Decoder** (baseline)
3. **BiLSTM Encoder + GRU Decoder + Bahdanau Attention** (proposed primary model)

## Directory Structure

```text
RecipeForge/
├── notebooks/       # Exploratory analysis, preprocessing, training, evaluation, error analysis
├── data/            # raw/ (immutable), interim/, processed/, splits/
├── artifacts/       # Saved PyTorch checkpoints, tokenizers, configs per model
├── src/recipeforge/ # Modular Python package (config, data, preprocessing, models, training, evaluation)
├── backend/         # FastAPI inference service (future phase)
├── frontend/        # Streamlit UI (future phase)
├── configs/         # Centralized YAML experiment configuration
├── tests/           # Unit and integration tests
└── reports/         # Generated figures and evaluation reports
```

## Setup

```bash
pip install -r requirements.txt
```

## Phases
- **Phase 1 (Current)**: Project scaffolding & dataset exploration (`notebooks/01_dataset_analysis.ipynb`)
- **Phase 2**: Preprocessing, tokenization, and deterministic train/val/test splitting (`notebooks/02_preprocessing_tokenization.ipynb`)
- **Phase 3+**: Baseline GRU/LSTM models, BiLSTM+GRU+Bahdanau Attention, quantitative evaluation, error analysis, and FastAPI/Streamlit serving.
