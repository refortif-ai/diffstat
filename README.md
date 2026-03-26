# diff-qwen

Side-by-side safetensor model comparison webapp. Compare any two safetensor models layer-by-layer with interactive visualizations.

## Install

```bash
pip install -e .
```

## Usage

```bash
python -m diff_qwen /path/to/model_a /path/to/model_b
```

Then open `http://localhost:8787` in your browser.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--port` | 8787 | Server port |
| `--host` | 0.0.0.0 | Server host |

## Features

- **Memory-safe**: Only loads one tensor at a time. Never loads full model into RAM.
- **Lazy header parsing**: Instant startup - reads safetensor headers only (~KB).
- **Sharded model support**: Auto-detects `model.safetensors.index.json` for multi-shard models.
- **BF16/FP16/FP32**: Handles all dtypes natively via PyTorch backend.
- **No build step**: Vanilla JS + Plotly.js from CDN. Just `pip install` and run.

### Per-Layer Statistics
- Min, max, mean, std, norm, zero count
- Value distribution histogram
- Box plot (quartiles, whiskers)
- Weight heatmap (subsampled for large tensors)
- Sparsity pattern
- Row/column statistics (means, stds, norms)

### Comparison View
- Cosine similarity, max/mean absolute difference, norm ratio
- Overlaid distributions (A vs B on same axes)
- Q-Q plot (quantile comparison)
- Difference heatmap
- Per-row cosine similarity
- Overlaid row/column norms

### Overview
- Progressive SSE stream computing cosine similarity across all shared layers
- Color-coded layer list (green = identical, red = divergent)

## Requirements

- Python 3.10+
- PyTorch >= 2.0
- safetensors >= 0.4
- FastAPI >= 0.100
- uvicorn >= 0.20
