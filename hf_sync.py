"""
Synchronize Bahr_Meter datasets between this workspace and Hugging Face Hub:
https://huggingface.co/datasets/AmrMaarouf/Bahr_Meter

Usage:
  python hf_sync.py upload                 # Upload Final_Data + First_Phase/Amr/no_lookup_dataset.parquet + HF Dataset Card
  python hf_sync.py upload --include-team  # Also include First_Phase/{Layla,Roaa,Jana}/dataset.parquet
  python hf_sync.py upload --dry-run       # Preview files & HF YAML configs without uploading
  python hf_sync.py download               # Download datasets from HF into local workspace structure

Authentication (pick one, never commit tokens):
  1. Set HF_TOKEN=<your_write_token> in environment or in .env (gitignored)
  2. Or run: huggingface-cli login / hf auth login
"""

import argparse
import os
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

REPO_ID = "AmrMaarouf/Bahr_Meter"
GITHUB_URL = "https://github.com/AmrMaarouf/Bahr_Meter"
ROOT = Path(__file__).resolve().parent

CORE_DATASET_CONFIGS = [
    ("lookup", "Final_Data/Ashaar_lookup.parquet", True),
    ("no_lookup", "First_Phase/Amr/no_lookup_dataset.parquet", False),
    ("training_dataset", "Final_Data/training_dataset.parquet", False),
    ("tafeelah", "Final_Data/Ashaar_tafeelah_clean.parquet", False),
    ("ardui", "Final_Data/Ashaar_ardui.parquet", False),
    ("meters_guide", "Final_Data/Guides/meters_guide.parquet", False),
    ("foot_to_bits", "Final_Data/Guides/foot_to_bits.parquet", False),
    ("theme_guide", "Final_Data/Guides/theme_guide.parquet", False),
    ("era_guide", "Final_Data/Guides/era_guide.parquet", False),
]

TEAM_DATASET_CONFIGS = [
    ("layla", "First_Phase/Layla/dataset.parquet", False),
    ("roaa", "First_Phase/Roaa/dataset.parquet", False),
    ("jana", "First_Phase/Jana/dataset.parquet", False),
]


def load_token_from_env() -> str | None:
    """Read HF_TOKEN from process env or local .env without printing it."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "HF_TOKEN":
                return v.strip().strip('"').strip("'")
    return None


def build_hf_readme(active_configs: list[tuple[str, str, bool]]) -> str:
    """Build Hugging Face Dataset Card with valid YAML configs for the Viewer."""
    yaml_lines = ["---", "language:", "- ar", "pretty_name: Bahr_Meter", "configs:"]
    for cfg_name, rel_path, is_default in active_configs:
        yaml_lines.append(f"- config_name: {cfg_name}")
        if is_default:
            yaml_lines.append("  default: true")
        yaml_lines.extend([
            "  data_files:",
            "  - split: train",
            f"    path: {rel_path}",
        ])
    yaml_lines.append("---")

    team_rows = ""
    if any(c[0] in {"layla", "roaa", "jana"} for c in active_configs):
        team_rows = (
            "| `layla` | `First_Phase/Layla/dataset.parquet` | Layla unified cleaned dataset (`2,393,438` bayts) |\n"
            "| `roaa` | `First_Phase/Roaa/dataset.parquet` | Roaa unified cleaned dataset (`1,690,497` bayts) |\n"
            "| `jana` | `First_Phase/Jana/dataset.parquet` | Jana unified cleaned dataset (`1,690,705` bayts) |\n"
        )

    body = f"""
# Bahr_Meter — Arabic Classical Poetry Datasets & Prosody Guides

Official dataset repository linked with [{GITHUB_URL}]({GITHUB_URL}).

## Subsets (Viewer Configs)

| Config Name | File Path | Description |
|---|---|---|
| `lookup` *(default)* | `Final_Data/Ashaar_lookup.parquet` | Unified deduplicated 3-source classical poetry lookup (`2,371,254` bayts, 16 classical meters `1..16`, `Grounding.py` normalized, `eff_cov`, `all_words_marked`, zero meter conflicts) |
| `no_lookup` | `First_Phase/Amr/no_lookup_dataset.parquet` | Pure poetry outside lookup with `eff_cov >= 0.80` & `all_words_marked=True` (`12,747` bayts from no-meter, non-16-meter Fusha & meter-conflicting verses) |
| `training_dataset` | `Final_Data/training_dataset.parquet` | 6-column diacritization training dataset (`79,865` bayts from `no_lookup` + `lookup` with `eff_cov > 0.85`): raw, Salah rule-based diacritized, and final diacritized hemistichs |
| `tafeelah` | `Final_Data/Ashaar_tafeelah_clean.parquet` | Binary prosodic bit sequences mapped to meters, feet (`tafeelah`), and tam/majzou indicator (`885` sequences) |
| `ardui` | `Final_Data/Ashaar_ardui.parquet` | Arudi writing & 0/1 scansion pattern alignment samples (`100` rows) |
| `meters_guide` | `Final_Data/Guides/meters_guide.parquet` | Canonical 16 classical meters (`meter_id: 1..16`, `meter_en`, `meter_ar`) |
| `foot_to_bits` | `Final_Data/Guides/foot_to_bits.parquet` | 63 tafeelah feet mapped to binary 0/1 bit patterns |
| `theme_guide` | `Final_Data/Guides/theme_guide.parquet` | Canonical poem theme IDs (`0 = غير معروف` + `1..18`) |
| `era_guide` | `Final_Data/Guides/era_guide.parquet` | Canonical poet era IDs (`0 = غير معروف` + `1..14`) |
{team_rows}
## Quick Usage

```python
from datasets import load_dataset

# Load default lookup subset or any config by name
lookup_ds = load_dataset("{REPO_ID}", "lookup")
no_lookup_ds = load_dataset("{REPO_ID}", "no_lookup")
```

Or download the entire local folder structure into the GitHub project:

```bash
python hf_sync.py download
```
"""
    return "\n".join(yaml_lines) + "\n" + body.lstrip()


def cmd_upload(include_team: bool, dry_run: bool) -> None:
    configs = list(CORE_DATASET_CONFIGS)
    if include_team:
        configs.extend(TEAM_DATASET_CONFIGS)

    active = []
    for cfg_name, rel_path, is_default in configs:
        p = ROOT / rel_path
        if p.exists():
            active.append((cfg_name, rel_path, is_default))
        else:
            print(f"[SKIP missing] {rel_path}")

    if not active:
        raise FileNotFoundError("No dataset files found to upload.")

    readme_text = build_hf_readme(active)
    total_mb = sum((ROOT / rel).stat().st_size for _, rel, _ in active) / (1024 * 1024)
    print(f"Prepared {len(active)} configs ({total_mb:.2f} MB total) for {REPO_ID}:")
    for cfg_name, rel_path, is_default in active:
        mb = (ROOT / rel_path).stat().st_size / (1024 * 1024)
        tag = " [default]" if is_default else ""
        print(f"  - {cfg_name:14s} <- {rel_path} ({mb:.2f} MB){tag}")

    if dry_run:
        print("\n--- Preview HF README.md ---")
        print(readme_text[:900])
        return

    token = load_token_from_env()
    api = HfApi(token=token)
    who = api.whoami()
    print(f"\nAuthenticated on HF as: {who.get('name')}")
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", exist_ok=True)

    operations = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme_text.encode("utf-8")),
    ]
    for _, rel_path, _ in active:
        operations.append(CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=str(ROOT / rel_path)))

    print("Uploading commit to Hugging Face Hub...")
    commit = api.create_commit(
        repo_id=REPO_ID,
        repo_type="dataset",
        operations=operations,
        commit_message="Upload organized Bahr_Meter datasets and configure Viewer",
    )
    print(f"Upload complete! Commit URL: {commit.commit_url}")


def cmd_download(include_team: bool) -> None:
    token = load_token_from_env()
    allow = ["Final_Data/**", "First_Phase/Amr/no_lookup_dataset.parquet"]
    if include_team:
        allow.extend(["First_Phase/Layla/dataset.parquet", "First_Phase/Roaa/dataset.parquet", "First_Phase/Jana/dataset.parquet"])

    out = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(ROOT),
        allow_patterns=allow,
        token=token,
    )
    print(f"Downloaded datasets to: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Bahr_Meter datasets with Hugging Face Hub")
    sub = parser.add_subparsers(dest="action", required=True)

    up = sub.add_parser("upload", help="Upload datasets and configure HF Viewer")
    up.add_argument("--include-team", action="store_true", help="Also upload Layla/Roaa/Jana dataset.parquet files")
    up.add_argument("--dry-run", action="store_true", help="Preview upload plan without touching HF")

    dl = sub.add_parser("download", help="Download datasets from HF into workspace folders")
    dl.add_argument("--include-team", action="store_true", help="Also download Layla/Roaa/Jana dataset.parquet files")

    args = parser.parse_args()
    if args.action == "upload":
        cmd_upload(include_team=args.include_team, dry_run=args.dry_run)
    else:
        cmd_download(include_team=args.include_team)


if __name__ == "__main__":
    main()
