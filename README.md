# Bahr_Meter

Arabic classical poetry prosody (`التقطيع العروضي والبحور`), diacritization (`التشكيل`), ASR grounding, broken-verse repair, and bilingual Arabic TTS ("Burai").

## Paper
- Project Paper: [paper/Bahr_Meter_Paper.pdf](./paper/Bahr_Meter_Paper.pdf)

## Pipeline Overview
1. **ASR & Grounding (`Second_Phase/ASR`)**: Speech-to-text, phonetic cleanup (`Grounding.py`), and deterministic Arabic morphological/I'rab rules (`irab_analyzer.py`, `rules.py`).
2. **Dataset Lookup (`Final_Data/Ashaar_lookup.parquet`)**: Checks if the verse exists in the 2.37M-verse corpus; if found, asks the user to confirm and returns poet, era, meter, and tafeelah.
3. **Unseen Verse Prosody (`Second_Phase/Layla`, `Second_Phase/Roaa`)**: Rule-based + ML diacritization -> Arudi writing -> binary bit sequence -> length-bucketed lookup against the 885 tafeelah patterns:
   - Single exact meter match -> returns meter and tafeelah.
   - Multi-meter ambiguity -> asks for a second verse and intersects candidates.
   - Single broken tafeelah -> calls LLM for 3-5 word-boundary replacement suggestions.
   - Multiple breaks -> reports the verse as broken.
4. **TTS & Dual-Screen WebApp (`Second_Phase/TTS`, `WebApp/`)**: Speaks commentary in Egyptian Arabic and recites poetry in Classical Arabic, with a dual-screen interface (phone Pepper's Ghost 45° hologram + laptop live pipeline dashboard).
5. **Hardware (`Hardware/`)**: 3D-printed POV watch CAD script (`fusion_bahr_meter.py`), 5 STL parts, and a browser 3D simulator (`watch_3d_simulator.html`).

## Datasets (Hugging Face)
All `.parquet` datasets are hosted on Hugging Face:
- **Dataset:** [AmrMaarouf/Bahr_Meter](https://huggingface.co/datasets/AmrMaarouf/Bahr_Meter)

### Sync Locally
```bash
pip install huggingface_hub
python hf_sync.py download                 # Final_Data/ + First_Phase/Amr/no_lookup_dataset.parquet
python hf_sync.py download --include-team  # Also include First_Phase/{Layla,Roaa,Jana}
python hf_sync.py upload                   # Upload updated datasets & refresh HF Viewer
```

### Main Subsets
- `Final_Data/Ashaar_lookup.parquet`: Deduplicated 3-source lookup (2,371,254 bayts, 16 classical meters, `Grounding.py` cleaned, strict meter-conflict removal).
- `First_Phase/Amr/no_lookup_dataset.parquet`: Pure poetry outside lookup (`eff_cov >= 0.80`, 12,747 bayts).
- `Final_Data/Ashaar_tafeelah_clean.parquet`: Binary bit sequences & tafeelah patterns (885 rows).
- `Final_Data/Ashaar_ardui.parquet`: Arudi writing & pattern samples (100 rows).
- `Final_Data/Guides/`: Shared encodings (`meters_guide`, `foot_to_bits`, `theme_guide`, `era_guide`).

## Docker Deployment
Core components are containerized with Docker Compose (see `DEPLOYMENT.md`):

| Component | Image |
| :--- | :--- |
| ASR Grounding | `janamahmoudelh/bahr-meter:asr-v1` |
| Poetry Lookup | `janamahmoudelh/bahr-meter:lookup-v1` |
| Text-to-Speech | `janamahmoudelh/bahr-meter:tts-v1` |

```bash
cp .env.example .env
docker compose build
docker compose -f compose.prod.yaml run --rm grounding
docker compose -f compose.prod.yaml run --rm lookup python -m unittest discover -s tests -v
docker compose -f compose.prod.yaml run --rm tts python -m unittest discover -s tests -v
```
