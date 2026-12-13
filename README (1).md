# RepViT-ExCTC OCR

Text recognition with a RepViT backbone and the ExCTC head from [Implicit Feature Alignment](https://arxiv.org/abs/2106.05920) (Wang et al., 2021), trained on MJSynth and served with FastAPI in Docker.

> **Status:** work in progress. The 1D CTC branch is served. 2D (detection-free) multi-line reading is experimental.

## How it works

```mermaid
flowchart LR
    I[Image] --> B[RepViT-M1.0]
    B --> F[2D feature map]
    F --> S[Column attention]
    S --> C1[Shared classifier] --> T[CTC: 1D text]
    F --> C2[Shared classifier] --> D[2D grid: WH-ACE]
```

## Differences from the paper

| | Paper | This repo |
|---|---|---|
| Backbone | ResNet-18 | RepViT-M1.0 (ImageNet pretrained) |
| Data | IAM and other handwriting sets | MJSynth synthetic words |
| Input height | 80 px (IAM) | 64 px, width ×2 |
| Grid stride | not stated | 16 px wide × 32 px high |
| Squeeze module | two conv layers | one 3×3 conv |
| Loss | CTC + WH-ACE | CTC + WH-ACE + 0.05 × concentration |

## Training

Open the training notebook in Google Colab with a GPU runtime. It streams 50,000 MJSynth samples (about 49k train, 1k validation).

| Setting | Value |
|---|---|
| Epochs | 8 |
| Batch size | 32 |
| Optimizer | AdamW, lr 5e-4, cosine schedule |
| Tracking | MLflow on DagsHub |

## Run the API

1. Put the checkpoint at `models/best_exctc_model.pt`, and mount it in `docker-compose.yml`:

```yaml
services:
  ocr:
    volumes:
      - ./models:/models:ro
```

2. Start the service:

```bash
docker compose up -d --build
docker compose logs -f
```

3. Open `http://localhost:8000/docs` to try it. `GET /health` checks that it is up.

Without a local checkpoint, the service downloads the model from DagsHub. Create a `.env` file (never commit it) and add `env_file: .env` to the service:

```
MLFLOW_TRACKING_USERNAME=your_username
MLFLOW_TRACKING_PASSWORD=your_token
```

Only load model files you trust: loading them can execute code.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `/models/best_exctc_model.pt` | Local checkpoint |
| `HEIGHT` | `64` | Input height |
| `WIDTH_SCALE` | `2.0` | Horizontal stretch |
| `MAX_WIDTH` | `2048` | Width limit |
| `SPACE_GAP` | `6` | Column gap treated as a space |
| `TORCH_THREADS` | half the CPUs | Inference threads |
| `MAX_UPLOAD_MB` | `10` | Upload limit |
| `MAX_LINES` | `100` | Line limit |

## Results

1D CTC branch only.

| Test | Samples | CER | Accuracy |
|---|---|---|---|
| MJSynth held-out words | 1,000 | 6.92% | 80.2% (82.7% case-insensitive) |
| Synthetic multi-line pages, line boxes given | 100 pages | 22.66% | 16.25% of lines |

The multi-line test uses given line boxes, so it does not measure detection or grouping.

## Known limitations

- Trained on single synthetic words, so handwriting and full pages are likely to work poorly.
- Spaces are guessed from gaps between characters.
- In the 2D grid, characters can spread across cells, which makes grouping into lines hard.

## Roadmap

- [ ] Find out why multi-line line accuracy is low
- [ ] Visualize the 2D prediction grid
- [ ] Group cells using detected boxes or segmentation
- [ ] Compare with the paper's linking algorithm
