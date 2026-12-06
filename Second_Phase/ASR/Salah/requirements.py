"""
requirements.py -- writes requirements.txt with the EXACT versions installed on this computer.

Run it with the Run button in PyCharm (use the same interpreter as the project:
E:\\py\\python\\python.exe). It creates requirements.txt next to this file.
Anyone on the team can then install the same versions with:

    python -m pip install -r requirements.txt
"""
import sys
from importlib import metadata
from pathlib import Path

# libraries our files import directly (pip name -> where it is used)
DIRECT = {
    "faster-whisper": "ASR.py, ASR_batch.py (speech to text)",
    "rapidfuzz": "fuzzy_lookup.py (fuzzy matching)",
    "pandas": "rules.py, look_up.py, fuzzy_lookup.py, run_build.py (tables)",
    "numpy": "look_up.py, fuzzy_lookup.py",
    "pyarrow": "reads / writes the .parquet files (used by pandas)",
    "huggingface-hub": "hf_sync.py (download / upload data)",
}
# installed automatically by faster-whisper; listed so the whole team runs the same versions
SUPPORT = {
    "av": "decodes the audio files for faster-whisper",
    "ctranslate2": "the engine that runs Whisper",
}

OUT = Path(__file__).resolve().parent / "requirements.txt"


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


if __name__ == "__main__":
    lines = [f"# python {sys.version.split()[0]}", "# direct libraries"]
    missing = []
    for name, why in DIRECT.items():
        v = version(name)
        if v:
            lines.append(f"{name}=={v}    # {why}")
        else:
            missing.append(name)
            lines.append(f"# {name}    # NOT INSTALLED here: {why}")
    lines.append("# installed automatically with faster-whisper")
    for name, why in SUPPORT.items():
        v = version(name)
        lines.append(f"{name}=={v}    # {why}" if v else f"# {name}    # not installed")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten to {OUT}")
    if missing:
        print("not installed in this interpreter:", ", ".join(missing))