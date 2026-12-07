# Bahr_Meter

Arabic Classical Poetry Prosody (`التقطيع العروضي والبحور`), Diacritization (`التشكيل`), and ASR-Grounding Pipeline.

## Datasets (Hosted on Hugging Face)

All `.parquet` datasets are ignored from Git via `.gitignore` and hosted cleanly on Hugging Face:
- **Hugging Face Dataset:** [AmrMaarouf/Bahr_Meter](https://huggingface.co/datasets/AmrMaarouf/Bahr_Meter)

### Sync Locally (Team / Colab / Kaggle)

Install dependency (`pip install huggingface_hub`) and download `Final_Data/` + `First_Phase/Amr/no_lookup_dataset.parquet` into the exact local folder structure:

```bash
python hf_sync.py download
```

To also include individual teammate datasets (`First_Phase/{Layla,Roaa,Jana}/dataset.parquet`):

```bash
python hf_sync.py download --include-team
```

To upload updated datasets and refresh the Hugging Face Dataset Viewer configs (requires a write token via `hf auth login` or `HF_TOKEN` in `.env`):

```bash
python hf_sync.py upload
```

## Main Subsets

- `Final_Data/Ashaar_lookup.parquet`: Unified deduplicated 3-source lookup (`2,371,254` bayts, 16 classical meters, `Grounding.py` cleaned, strict meter-conflict removal)
- `First_Phase/Amr/no_lookup_dataset.parquet`: Pure poetry outside lookup (`eff_cov >= 0.80`, `12,747` bayts)
- `Final_Data/Ashaar_tafeelah_clean.parquet`: Binary bit sequences & tafeelah patterns (`885` rows)
- `Final_Data/Ashaar_ardui.parquet`: Arudi writing & pattern samples (`100` rows)
- `Final_Data/Guides/`: Unified shared encodings (`meters_guide`, `foot_to_bits`, `theme_guide`, `era_guide`)

## Docker Deployment

### Architecture

The available components are packaged as independent Docker containers.
Docker Compose provides a consistent execution environment for local
development and registry-based deployment.

### Container Registry

| Component | Image | Status |
|---|---|---|
| ASR Grounding | `janamahmoudelh/bahr-meter:asr-v1` | Validated |
| Poetry Lookup | `janamahmoudelh/bahr-meter:lookup-v1` | Validated |
| Text-to-Speech | `janamahmoudelh/bahr-meter:tts-v1` | Unit tested |

### Prerequisites

- Docker Engine or Docker Desktop
- Docker Compose V2
- Authorized access to the private Docker Hub repository

### Environment Configuration

Copy `.env.example` to `.env` and configure the required credentials.

- `HF_TOKEN`: Optional Hugging Face authentication.
- `GEMINI_API_KEY`: Required for live Gemini TTS.
- `TTS_VOICE`: Configurable TTS voice.

Never commit credentials or access tokens.

### Local Development

Build containers directly from the source code:

```bash
docker compose build
```

### Registry-Based Deployment

Pull the published images without rebuilding:

```bash
docker login
docker compose -f compose.prod.yaml pull
```

### Component Execution and Validation

Validate the Compose configuration:

```bash
docker compose -f compose.prod.yaml config --quiet
```

Run ASR grounding tests:

```bash
docker compose -f compose.prod.yaml run --rm grounding
```

Run lookup tests:

```bash
docker compose -f compose.prod.yaml run --rm lookup python -m unittest discover -s tests -v
```

Run TTS tests:

```bash
docker compose -f compose.prod.yaml run --rm tts python -m unittest discover -s tests -v
```

Run the lookup smoke test:

```bash
docker compose -f compose.prod.yaml run --rm lookup
```

### Validation Results

| Component | Passed | Skipped | Failed |
|---|---:|---:|---:|
| ASR Grounding | 9 | 0 | 0 |
| Poetry Lookup | 7 | 1 | 0 |
| Text-to-Speech | 6 | 1 | 0 |
| Total | 22 | 2 | 0 |

Lookup smoke test results:

- 885 unique tafeelah sequences.
- 100% normalization agreement across 1,000 samples.
- Zero tafeelah round-trip failures.
- 100% Arudi pattern coverage in the smoke test.
- Successful exact lookup and near-miss detection.
- Successful structured JSON output.

The live Hugging Face test passed separately during local validation.
Live Gemini TTS validation remains pending.

### Current Limitations

- Full ASR implementation is pending.
- Layla component containerization is pending.
- End-to-end pipeline integration is pending.
- Live Gemini TTS validation is pending.
- Cloud deployment has not yet been performed.

The current release supports independent component execution.
It does not yet expose a unified persistent API.
