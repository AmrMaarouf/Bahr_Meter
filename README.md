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
