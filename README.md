# Text Simplification: LSTM Seq2Seq vs. LLM

Custom-built LSTM encoder-decoder with attention, trained on WikiLarge and
evaluated against an LLM baseline on ASSET.


## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing results

```bash
# Training the LSTM model
python -m src.train --subset_size 8000 --epochs 3 --batch_size 32 --hidden_dim 256 --embed_dim 128 --seed 42

# Evaluating on the test set (SARI) -- coming in Section 4.3
python -m src.evaluate --checkpoint checkpoints/model.pt

# Runing the LLM baseline -- coming in Section 4.2
python -m src.llm_baseline --prompt_variant zero_shot
python -m src.llm_baseline --prompt_variant few_shot
```

## Data

- **Training**: WikiLarge (eilamc14/wikilarge-clean on Hugging Face), 123,862 pairs available; trained on a subset of 8,000 due to CPU-only hardware constraints
- **Validation/Test**: ASSET (facebook/asset on Hugging Face), 2,000 validation / 359 test, 10 references each
- Licenses: [document here once confirmed]

## Model details

- **Architecture**: Bidirectional LSTM encoder, Luong-style attention, LSTM decoder with attention-augmented output projection
- **Parameters**: 8,059,456
- **Training data**: 8,000 examples from WikiLarge (subset, due to CPU-only hardware)
- **Training time**: 22.4 minutes (3 epochs)
- **Hardware**: CPU

## Reproducibility

All experiments use `set_seed(42)` (see `src/utils/seed.py`), called before
model construction and data loading in every script.