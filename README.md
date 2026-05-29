# Tabular Deep Learning

Deep learning architectures for tabular data: TabNet, FT-Transformer, NODE (Neural Oblivious Decision Ensembles), and MLP baselines.

## Models

| Model | Year | Key Feature |
|---|---|---|
| TabNet | 2019 | Sparse attention feature selection |
| FT-Transformer | 2021 | Feature tokenization + Transformer |
| NODE | 2019 | Differentiable oblivious decision trees |
| MLP Baseline | — | Residual MLP with embeddings |

## Quick Start

```bash
pip install -r requirements.txt

# Train TabNet on Adult Income
python train.py --model tabnet --dataset adult --epochs 100

# Train FT-Transformer
python train.py --model ft-transformer --dataset adult --epochs 50

# Train NODE
python train.py --model node --dataset adult --epochs 100

# Custom dataset
python train.py --model tabnet --data my_data.csv --target column_name
```

## Features

- Automatic preprocessing pipeline
- Categorical feature embeddings
- Feature importance visualization
- TensorBoard + WandB logging
- Model checkpointing
- Early stopping with LR scheduling

## GPU Support

NVIDIA CUDA ✅, AMD ROCm ✅, CPU ✅

## License

MIT
