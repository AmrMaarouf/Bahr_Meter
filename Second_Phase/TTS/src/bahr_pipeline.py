"""
bahr_pipeline.py -- Amr's End-to-End Interactive Orchestrator for Bahr_Meter.

Connects:
  1. Optional Audio ASR (Second_Phase/ASR/Salah/ASR.py + cleanup.py) OR text (shatr_1, shatr_2)
  2. Dataset Lookup & Confirmation (Second_Phase/Roaa `use_lookup=True`)
  3. Salah Rules + Rule-Based I'rab (Second_Phase/ASR/Salah/irab_analyzer.py)
  4. Layla BiLSTM Diacritizer + Arudi + Binary Sequence + Word Boundaries
     (Second_Phase/Layla/pipeline.py `predict_from_salah`)
  5. Roaa Tafeelah Index + Multi-Bayt Intersection + Gemini LLM Repair (near_miss only)
     (Second_Phase/Roaa/src/pipeline.py + llm_analyzer.py)
  6. Cairo Egyptian + Fusha Gemini TTS Engine (Second_Phase/TTS/src/tts_engine.py)

Handles all 5 interactive flows cleanly:
  - Case 1: Found in dataset -> confirm verse with user -> on Yes reveal full info + tafeelah + audio;
            on No fall back to scansion (Cases 2-5).
  - Case 2: Unseen valid single-meter -> report meter + tafeelah + recitation audio.
  - Case 3: Unseen valid multi-meter -> state candidate meters & tafeelah, request another bayt
            from the same poem, intersect meters across bayts iteratively until 1 meter remains.
  - Case 4: Unseen single-tafeelah break (1 or 2 candidate meters) -> call Gemini LLM for
            3-5 whole-word meaning-preserving suggestions per meter, verify prosodically,
            explain broken word + tafeelah + options + before/after bayts + audio.
  - Case 5: Broken in >1 tafeelah -> reject cleanly ("خلاص مش هينفع، البيت ده مكسور...") + audio.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
_SALAH_DIR = REPO_ROOT / "Second_Phase" / "ASR" / "Salah"
_ASR_DIR = REPO_ROOT / "Second_Phase" / "ASR"
_ROAA_SRC = REPO_ROOT / "Second_Phase" / "Roaa" / "src"
_TTS_SRC = REPO_ROOT / "Second_Phase" / "TTS" / "src"

for _p in (str(REPO_ROOT), str(_SALAH_DIR), str(_ASR_DIR), str(_ROAA_SRC), str(_TTS_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import irab_analyzer  # noqa: E402
import llm_analyzer  # noqa: E402
import tts_engine  # noqa: E402
from Second_Phase.Layla import rules as layla_rules  # noqa: E402
from Second_Phase.Layla.pipeline import ProsodyPipeline  # noqa: E402


def _load_roaa_pipeline_module():
    """Load Second_Phase/Roaa/src/pipeline.py under an isolated module name to avoid colliding with Layla/Salah."""
    mod_name = "roaa_pipeline"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(_ROAA_SRC / "pipeline.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


roaa_pipeline = _load_roaa_pipeline_module()

_YES_TOKENS = {
    "اه", "آه", "ايوة", "أيوة", "ايوه", "أيوه", "نعم", "صح", "تمام",
    "مظبوط", "مضبوط", "ايه", "هو", "ده", "بالظبط", "yes", "y", "yeah", "yep", "ok",
}
_NO_TOKENS = {
    "لا", "لأ", "لاء", "لأه", "مش", "غلط", "خطأ", "no", "n", "nope", "not",
}


def strip_diacritics(text: str) -> str:
    """Strip Arabic diacritic marks and collapse whitespace."""
    if not text:
        return ""
    return " ".join(layla_rules.TASHKEEL.sub("", str(text)).split())


def parse_yes_no(answer: str) -> Optional[bool]:
    """Parse an Egyptian/Classical Arabic or English yes/no confirmation string."""
    cleaned = strip_diacritics(answer).strip().lower()
    if not cleaned:
        return None
    for tok in ("مش هو", "مش ده", "لا مش"):
        if tok in cleaned:
            return False
    words = cleaned.replace("،", " ").replace(".", " ").replace("؟", " ").split()
    for w in words:
        if w in _NO_TOKENS:
            return False
    for w in words:
        if w in _YES_TOKENS:
            return True
    return None


def split_bayt_text(text: str) -> tuple[str, str]:
    """Split a single text string containing a bayt (separated by newline, '/', or '...') into two shatrs."""
    raw = str(text or "").strip()
    for sep in ("\n", "|", "/", "—", "..."):
        if sep in raw:
            parts = [p.strip() for p in raw.split(sep, 1)]
            if len(parts) == 2 and parts[0] and parts[1]:
                return parts[0], parts[1]
    words = raw.split()
    if len(words) >= 4:
        mid = len(words) // 2
        return " ".join(words[:mid]), " ".join(words[mid:])
    return raw, ""


def format_tafeelah_text(tafeelah: Optional[dict[str, Any]]) -> str:
    """Render a `tafeelah` schema dict cleanly into readable Arabic feet."""
    if not tafeelah:
        return "غير محددة"
    s1 = tafeelah.get("shatr_1_feet") or []
    s2 = tafeelah.get("shatr_2_feet") or []
    if s1 and s2:
        if s1 == s2:
            return " ".join(s1) + " (في كل شطر)"
        return f"الشطر الأول: {' '.join(s1)}، والشطر التاني: {' '.join(s2)}"
    feet = tafeelah.get("expected_feet") or tafeelah.get("feet") or s1 or s2
    if feet:
        return " ".join(feet)
    by_m = tafeelah.get("by_meter") or []
    if by_m:
        parts = []
        for entry in by_m[:2]:
            name = entry.get("meter_ar") or ""
            f_txt = " ".join(entry.get("shatr_1_feet") or entry.get("shatr_2_feet") or [])
            if f_txt:
                parts.append(f"على {name}: {f_txt}" if name else f_txt)
        if parts:
            return " | ".join(parts)
    return "غير محددة"


@dataclass
class ScanResult:
    """Outputs of Salah I'rab + Layla prosodic scansion for one bayt."""

    input_shatr_1: str
    input_shatr_2: str
    diacritized_1: str
    diacritized_2: str
    arudi_1: str
    arudi_2: str
    seq_1: str
    seq_2: str
    word_bits_1: list[tuple[str, str]]
    word_bits_2: list[tuple[str, str]]


class BahrEngine:
    """Shared loaded models & clients backing `BahrSession`."""

    def __init__(
        self,
        roaa_pipe,
        layla_pipe: ProsodyPipeline,
        llm_client=None,
        tts_client=None,
        asr_model=None,
    ):
        self.roaa = roaa_pipe
        self.layla = layla_pipe
        self.llm_client = llm_client
        self.tts_client = tts_client
        self.asr_model = asr_model

    @classmethod
    def from_local(
        cls,
        repo_root: str | Path = REPO_ROOT,
        *,
        max_rows: Optional[int] = None,
        with_asr: bool = False,
        device: Optional[str] = None,
    ) -> "BahrEngine":
        """Load full local Roaa tables + Layla BiLSTM model (+ optional Whisper ASR)."""
        root = Path(repo_root)
        roaa_pipe = roaa_pipeline.LookupPipeline.from_sources(
            local_dir=root,
            max_rows=max_rows,
        )
        layla_pipe = ProsodyPipeline.from_pretrained(device=device)
        asr_model = None
        if with_asr:
            import ASR as salah_asr
            from faster_whisper import WhisperModel

            asr_model = WhisperModel(
                salah_asr.MODEL_SIZE,
                device=salah_asr.DEVICE,
                compute_type=salah_asr.COMPUTE_TYPE,
            )
        return cls(roaa_pipe=roaa_pipe, layla_pipe=layla_pipe, asr_model=asr_model)

    def _get_llm_client(self):
        if self.llm_client is None:
            self.llm_client = llm_analyzer.create_llm_client()
        return self.llm_client

    def _get_tts_client(self):
        # Pass an injected mock client if provided; otherwise let respond_with_tts_sync create a fresh
        # loop-bound genai.Client so repeated asyncio.run() calls on Windows don't reuse a closed loop.
        return self.tts_client

    def transcribe_audio(self, audio_path: str | Path) -> tuple[str, str]:
        """Run Salah's Whisper ASR + repeat cleanup to extract two shatrs from an audio file."""
        if self.asr_model is None:
            import ASR as salah_asr
            from faster_whisper import WhisperModel

            self.asr_model = WhisperModel(
                salah_asr.MODEL_SIZE,
                device=salah_asr.DEVICE,
                compute_type=salah_asr.COMPUTE_TYPE,
            )
        import ASR as salah_asr
        from cleanup import resolve_repeats

        asr_result = salah_asr.transcribe_shatrs(
            self.asr_model, str(audio_path)
        )

        raw_shatrs = asr_result[0]

        cleaned_shatrs = [
            str(item.get("text", "") if isinstance(item, dict) else item).strip()
            for item in raw_shatrs
        ]

        cleaned_shatrs = [
            text for text in cleaned_shatrs if text
        ]
        if len(cleaned_shatrs) >= 2:
            return cleaned_shatrs[0], cleaned_shatrs[1]
        if len(cleaned_shatrs) == 1:
            return split_bayt_text(cleaned_shatrs[0])
        return "", ""

    def scan_bayt(
        self,
        shatr_1: str,
        shatr_2: str,
        *,
        use_salah: bool = True,
        preserve_input_diacritics: bool = False,
    ) -> ScanResult:
        """Diacritize with Salah Rules/I'rab + Layla BiLSTM and convert both shatrs to 0/1 sequences + word_bits."""
        def _scan_one(text: str):
            raw = " ".join(str(text or "").split())
            if not raw:
                return "", "", "", "", []
            if preserve_input_diacritics or not use_salah:
                res = self.layla.predict(raw)
            else:
                plain = strip_diacritics(raw)
                salah_res = irab_analyzer.prepare_shatr_with_irab(plain)
                res = self.layla.predict_from_salah(salah_res)
            return res.diacritized, res.arudi, res.sequence, res.word_bits or []

        d1, a1, q1, wb1 = _scan_one(shatr_1)
        d2, a2, q2, wb2 = _scan_one(shatr_2)
        return ScanResult(
            input_shatr_1=shatr_1,
            input_shatr_2=shatr_2,
            diacritized_1=d1,
            diacritized_2=d2,
            arudi_1=a1,
            arudi_2=a2,
            seq_1=q1,
            seq_2=q2,
            word_bits_1=wb1,
            word_bits_2=wb2,
        )

    def verify_suggested_repairs(self, llm_out: dict[str, Any]) -> dict[str, Any]:
        """Check each LLM word suggestion prosodically with Layla + TafeelahIndex, ranking exact matches first."""
        repairs = llm_out.get("repairs_by_meter") or []
        if not repairs or self.layla is None:
            return llm_out

        verified_list = []
        for entry in repairs[:2]:
            mid = entry.get("meter_id")
            meter_seqs = self.roaa.tindex.sequences_for_meter(mid) if mid is not None else set()
            sugs = list(entry.get("suggested_words") or [])
            reps = list(entry.get("repaired_shatrs") or [])
            verified_pairs = []
            unverified_pairs = []
            for word, rep_shatr in zip(sugs, reps):
                try:
                    scan_res = self.layla.predict(rep_shatr)
                    is_ok = scan_res.sequence in meter_seqs
                except Exception:
                    is_ok = False
                if is_ok:
                    verified_pairs.append((word, rep_shatr))
                else:
                    unverified_pairs.append((word, rep_shatr))

            ordered = verified_pairs + unverified_pairs
            verified_entry = {
                **entry,
                "suggested_words": [w for w, _ in ordered] or sugs,
                "repaired_shatrs": [s for _, s in ordered] or reps,
                "prosody_verified_words": [w for w, _ in verified_pairs],
            }
            verified_list.append(verified_entry)

        out = {**llm_out, "repairs_by_meter": verified_list}
        if verified_list:
            out["suggested_words"] = verified_list[0]["suggested_words"]
        return out

    def synthesize_tts(
        self,
        schema: dict[str, Any],
        out_dir: str | Path,
        *,
        filename: Optional[str] = None,
        recite_if_broken: bool = False,
        output_format: str = "wav",
    ) -> Path:
        """Call Gemini TTS (`tts_engine.respond_with_tts_sync`) with automatic WAV fallback if ffmpeg is blocked."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        fmt = output_format.lower().lstrip(".")
        if filename and filename.lower().endswith(".wav"):
            fmt = "wav"
        try:
            generated = tts_engine.respond_with_tts_sync(
                schema=schema,
                out_dir=out_path,
                client=self._get_tts_client(),
                recite_if_broken=recite_if_broken,
                output_format=fmt,
            )
        except (OSError, FileNotFoundError):
            if fmt == "wav":
                raise
            fmt = "wav"
            generated = tts_engine.respond_with_tts_sync(
                schema=schema,
                out_dir=out_path,
                client=self._get_tts_client(),
                recite_if_broken=recite_if_broken,
                output_format="wav",
            )
        if filename:
            target = out_path / filename
            if target.suffix.lower().lstrip(".") != fmt:
                target = target.with_suffix(f".{fmt}")
            if generated.resolve() != target.resolve():
                if target.exists():
                    target.unlink()
                generated.rename(target)
                return target
        return generated


@dataclass
class BahrSession:
    """Interactive multi-turn conversation state implementing Amr's 5 poetic analysis scenarios."""

    engine: BahrEngine
    state: str = "idle"
    pending_lookup: Optional[dict[str, Any]] = None
    original_input: tuple[str, str] = ("", "")
    bayts_history: list[dict[str, Any]] = field(default_factory=list)
    last_output: Optional[dict[str, Any]] = None
    use_salah: bool = True
    use_llm: bool = True

    def greet(
        self,
        *,
        generate_tts: bool = False,
        tts_out_dir: str | Path | None = None,
        audio_filename: Optional[str] = None,
    ) -> dict[str, Any]:
        """Emit Burai's watch-startup greeting (`tts_engine.build_greeting_schema()`)."""
        schema = tts_engine.build_greeting_schema()
        reply_ar = tts_engine.build_friendly_reply(schema)
        audio_file = self._maybe_tts(
            schema,
            generate_tts=generate_tts,
            tts_out_dir=tts_out_dir,
            audio_filename=audio_filename,
            recite_if_broken=False,
        )
        return {
            "case": "greeting",
            "state": self.state,
            "reply_ar": reply_ar,
            "schema": schema,
            "audio_path": str(audio_file) if audio_file else None,
        }

    def start(
        self,
        shatr_1: Optional[str] = None,
        shatr_2: Optional[str] = None,
        *,
        audio_path: Optional[str | Path] = None,
        use_fuzzy: bool = True,
        preserve_input_diacritics: bool = False,
        generate_tts: bool = False,
        tts_out_dir: str | Path | None = None,
        audio_filename: Optional[str] = None,
    ) -> dict[str, Any]:
        """Start a new verse analysis conversation from audio or text."""
        self.pending_lookup = None
        self.bayts_history = []
        self.state = "idle"

        if audio_path is not None and not (shatr_1 and shatr_2):
            shatr_1, shatr_2 = self.engine.transcribe_audio(audio_path)

        s1 = (shatr_1 or "").strip()
        s2 = (shatr_2 or "").strip()
        if s1 and not s2:
            s1, s2 = split_bayt_text(s1)
        self.original_input = (s1, s2)

        # Case 1 check: Dataset Lookup directly through Roaa (no LLM)
        lookup_analysis = self.engine.roaa.analyze(
            s1, s2, use_fuzzy=use_fuzzy, use_lookup=True
        )
        if lookup_analysis.get("status") == "found_in_dataset":
            llm_out = llm_analyzer.analyze_with_llm(lookup_analysis, use_llm=False)
            schema = {
                **llm_out["tts_schema"],
                "case": "case_1_dataset_confirm",
                "end_episode": False,
                "suppress_recitation": True,
            }
            confirm_reply = tts_engine.build_friendly_reply(schema)
            self.pending_lookup = {
                "analysis": lookup_analysis,
                "llm_out": llm_out,
                "schema": llm_out["tts_schema"],
            }
            self.state = "awaiting_dataset_confirmation"

            audio_file = self._maybe_tts(
                schema,
                generate_tts=generate_tts,
                tts_out_dir=tts_out_dir,
                audio_filename=audio_filename,
                recite_if_broken=False,
            )
            self.last_output = {
                "case": "case_1_dataset_confirm",
                "state": self.state,
                "reply_ar": confirm_reply,
                "schema": llm_out["tts_schema"],
                "analysis": lookup_analysis,
                "audio_path": str(audio_file) if audio_file else None,
            }
            return self.last_output

        # Not in dataset -> run Salah + Layla + Roaa scansion (Cases 2-5)
        return self._run_scansion_bayt(
            s1,
            s2,
            preserve_input_diacritics=preserve_input_diacritics,
            generate_tts=generate_tts,
            tts_out_dir=tts_out_dir,
            audio_filename=audio_filename,
        )

    def reply(
        self,
        user_input: str | tuple[str, str],
        *,
        preserve_input_diacritics: bool = False,
        generate_tts: bool = False,
        tts_out_dir: str | Path | None = None,
        audio_filename: Optional[str] = None,
    ) -> dict[str, Any]:
        """Continue an awaiting multi-turn conversation (confirmation Yes/No or next bayt)."""
        if self.state == "awaiting_dataset_confirmation":
            ans_str = user_input[0] if isinstance(user_input, tuple) else str(user_input)
            confirmed = parse_yes_no(ans_str)
            if confirmed is None:
                return {
                    "case": "case_1_clarify_yes_no",
                    "state": self.state,
                    "reply_ar": "مَعْلِشّ مِش وَاضِح، قُولِّي بَسّ آه لَوْ هُوَ نَفْسِ الْبَيْت، أَوْ لَأ لَوْ تَقْصُد بَيْت تَانِي.",
                    "schema": self.pending_lookup["schema"] if self.pending_lookup else None,
                    "audio_path": None,
                }
            if confirmed:
                assert self.pending_lookup is not None
                base_schema = self.pending_lookup["schema"]
                tts_schema = {
                    **base_schema,
                    "case": "case_1_dataset_confirmed",
                    "end_episode": True,
                }
                full_reply = f"{tts_engine.build_friendly_reply(tts_schema)} {tts_engine.EPISODE_OUTRO_TTS}"
                audio_file = self._maybe_tts(
                    tts_schema,
                    generate_tts=generate_tts,
                    tts_out_dir=tts_out_dir,
                    audio_filename=audio_filename,
                    recite_if_broken=False,
                )
                self.state = "resolved"
                self.pending_lookup = None
                self.last_output = {
                    "case": "case_1_dataset_confirmed",
                    "state": self.state,
                    "reply_ar": full_reply,
                    "schema": base_schema,
                    "audio_path": str(audio_file) if audio_file else None,
                }
                return self.last_output

            # User said NO -> scan user's actual bayt directly via Salah -> Layla -> Roaa
            self.pending_lookup = None
            s1, s2 = self.original_input
            return self._run_scansion_bayt(
                s1,
                s2,
                preserve_input_diacritics=preserve_input_diacritics,
                generate_tts=generate_tts,
                tts_out_dir=tts_out_dir,
                audio_filename=audio_filename,
            )

        if self.state == "awaiting_another_bayt":
            if isinstance(user_input, tuple):
                s1, s2 = user_input
            else:
                s1, s2 = split_bayt_text(user_input)
            return self._run_scansion_bayt(
                s1,
                s2,
                preserve_input_diacritics=preserve_input_diacritics,
                generate_tts=generate_tts,
                tts_out_dir=tts_out_dir,
                audio_filename=audio_filename,
            )

        raise RuntimeError(f"Cannot reply when session state is {self.state!r}; call `start(...)` first.")

    def _run_scansion_bayt(
        self,
        s1: str,
        s2: str,
        *,
        preserve_input_diacritics: bool = False,
        generate_tts: bool = False,
        tts_out_dir: str | Path | None = None,
        audio_filename: Optional[str] = None,
    ) -> dict[str, Any]:
        scan = self.engine.scan_bayt(
            s1,
            s2,
            use_salah=self.use_salah,
            preserve_input_diacritics=preserve_input_diacritics,
        )
        display_s1 = scan.diacritized_1 or s1
        display_s2 = scan.diacritized_2 or s2

        self.bayts_history.append({
            "shatr_1": display_s1,
            "shatr_2": display_s2,
            "orig_shatr_1": s1,
            "orig_shatr_2": s2,
            "seq_1": scan.seq_1,
            "seq_2": scan.seq_2,
            "word_bits_1": scan.word_bits_1,
            "word_bits_2": scan.word_bits_2,
        })

        if len(self.bayts_history) == 1:
            analysis = self.engine.roaa.analyze(
                display_s1,
                display_s2,
                seq1=scan.seq_1,
                seq2=scan.seq_2,
                word_bits1=scan.word_bits_1,
                word_bits2=scan.word_bits_2,
                use_fuzzy=False,
                use_lookup=False,
            )
        else:
            analysis = self.engine.roaa.analyze_poem(
                self.bayts_history,
                use_fuzzy=False,
                use_lookup=False,
            )

        status = analysis.get("status")
        meters = analysis.get("meters") or []

        # Case 2 & Case 3 resolved: exact single meter
        if status == "exact" and len(meters) == 1:
            llm_out = llm_analyzer.analyze_with_llm(analysis, use_llm=False)
            schema = llm_out["tts_schema"]
            is_multi = len(self.bayts_history) > 1
            case_name = "case_3_intersection_resolved" if is_multi else "case_2_unseen_single_meter"
            tts_schema = {
                **schema,
                "case": case_name,
                "end_episode": True,
            }
            if is_multi:
                tts_schema["verses"] = [
                    {"shatr_1": b["shatr_1"], "shatr_2": b["shatr_2"]}
                    for b in self.bayts_history
                ]
            reply_ar = f"{tts_engine.build_friendly_reply(tts_schema)} {tts_engine.EPISODE_OUTRO_TTS}"

            self.state = "resolved"
            audio_file = self._maybe_tts(
                tts_schema,
                generate_tts=generate_tts,
                tts_out_dir=tts_out_dir,
                audio_filename=audio_filename,
                recite_if_broken=False,
            )
            self.last_output = {
                "case": case_name,
                "state": self.state,
                "reply_ar": reply_ar,
                "schema": schema,
                "analysis": analysis,
                "scan": scan,
                "audio_path": str(audio_file) if audio_file else None,
            }
            return self.last_output

        # Case 3 ongoing: exact match fits >1 meters -> ask for another bayt
        if status == "exact" and len(meters) > 1:
            llm_out = llm_analyzer.analyze_with_llm(analysis, use_llm=False)
            schema = llm_out["tts_schema"]
            self.state = "awaiting_another_bayt"
            tts_schema = {
                **schema,
                "case": "case_3_multi_meter_ask_next",
                "end_episode": False,
                "suppress_recitation": True,
                "turn_index": len(self.bayts_history),
                "candidate_meters": [m.get("meter_id") or m.get("meter_ar") for m in meters],
            }
            reply_ar = tts_engine.build_friendly_reply(tts_schema)
            audio_file = self._maybe_tts(
                tts_schema,
                generate_tts=generate_tts,
                tts_out_dir=tts_out_dir,
                audio_filename=audio_filename,
                recite_if_broken=False,
            )
            self.last_output = {
                "case": "case_3_multi_meter_ask_next",
                "state": self.state,
                "reply_ar": reply_ar,
                "schema": schema,
                "analysis": analysis,
                "scan": scan,
                "audio_path": str(audio_file) if audio_file else None,
            }
            return self.last_output

        # Case 4: single-tafeelah break (1 or 2 closest meters) -> Gemini LLM word suggestion
        if status == "near_miss":
            trimmed_analysis = dict(analysis)
            uniq_details = llm_analyzer._unique_broken_details(analysis.get("broken_details") or [])[:2]
            trimmed_analysis["broken_details"] = uniq_details
            allowed_mids = {d.get("meter_id") for d in uniq_details if d.get("meter_id") is not None}
            if allowed_mids and analysis.get("meters"):
                trimmed_analysis["meters"] = [m for m in analysis["meters"] if m.get("meter_id") in allowed_mids]

            client = self.engine._get_llm_client() if self.use_llm else None
            llm_out = llm_analyzer.analyze_with_llm(
                trimmed_analysis,
                client=client,
                use_llm=self.use_llm,
            )
            llm_out = self.engine.verify_suggested_repairs(llm_out)
            repairs = llm_out.get("repairs_by_meter") or []
            schema = llm_analyzer.build_tts_schema(trimmed_analysis, llm_out)
            case_label = "case_4_near_miss_2_meters" if len(repairs) >= 2 else "case_4_near_miss_1_meter"
            schema["repairs_by_meter"] = repairs

            tts_schema = {
                **schema,
                "case": case_label,
                "end_episode": True,
                "shatr_1": s1 or display_s1,
                "shatr_2": s2 or display_s2,
            }
            reply_ar = f"{tts_engine.build_friendly_reply(tts_schema)} {tts_engine.EPISODE_OUTRO_TTS}"
            schema["broken_reason"] = reply_ar

            self.state = "resolved"
            audio_file = self._maybe_tts(
                tts_schema,
                generate_tts=generate_tts,
                tts_out_dir=tts_out_dir,
                audio_filename=audio_filename,
                recite_if_broken=False,
            )
            self.last_output = {
                "case": case_label,
                "state": self.state,
                "reply_ar": reply_ar,
                "schema": schema,
                "llm_result": llm_out,
                "analysis": trimmed_analysis,
                "scan": scan,
                "audio_path": str(audio_file) if audio_file else None,
            }
            return self.last_output

        # Case 5: Broken in >1 tafeelah or meter mismatch -> no LLM, reject directly
        llm_out = llm_analyzer.analyze_with_llm(analysis, use_llm=False)
        schema = llm_out["tts_schema"]
        case_name = (
            "case_5_meter_mismatch"
            if analysis.get("break_scope") == "meter_mismatch"
            else "case_5_broken_multi_tafeelah"
        )
        tts_schema = {
            **schema,
            "case": case_name,
            "end_episode": True,
        }
        reply_ar = f"{tts_engine.build_friendly_reply(tts_schema)} {tts_engine.EPISODE_OUTRO_TTS}"
        schema["broken_reason"] = reply_ar

        self.state = "resolved"
        audio_file = self._maybe_tts(
            tts_schema,
            generate_tts=generate_tts,
            tts_out_dir=tts_out_dir,
            audio_filename=audio_filename,
            recite_if_broken=False,
        )
        self.last_output = {
            "case": "case_5_broken_multi_tafeelah",
            "state": self.state,
            "reply_ar": reply_ar,
            "schema": schema,
            "analysis": analysis,
            "scan": scan,
            "audio_path": str(audio_file) if audio_file else None,
        }
        return self.last_output

    def _maybe_tts(
        self,
        schema: dict[str, Any],
        *,
        generate_tts: bool,
        tts_out_dir: str | Path | None,
        audio_filename: Optional[str],
        recite_if_broken: bool,
    ) -> Optional[Path]:
        if not generate_tts:
            return None
        out_dir = Path(tts_out_dir or (Path(__file__).resolve().parents[1] / "examples_audio"))
        return self.engine.synthesize_tts(
            schema=schema,
            out_dir=out_dir,
            filename=audio_filename,
            recite_if_broken=recite_if_broken,
        )


def _run_interactive_cli(engine: BahrEngine, out_dir: Path) -> None:
    session = BahrSession(engine=engine)
    print("\n=== Bahr_Meter Interactive Mode (بُرَعِي) ===")
    hello = session.greet(generate_tts=True, tts_out_dir=out_dir)
    print("\n[بُرَعِي]:", hello["reply_ar"])
    if hello.get("audio_path"):
        print("[الصوت]:", hello["audio_path"])
    while True:
        s1 = input("\nالشطر الأول (أو اكتب خروج): ").strip()
        if not s1 or s1 in ("خروج", "exit", "quit"):
            break
        s2 = input("الشطر التاني: ").strip()
        resp = session.start(s1, s2, generate_tts=True, tts_out_dir=out_dir)
        print("\n[الرد]:", resp["reply_ar"])
        if resp.get("audio_path"):
            print("[الصوت]:", resp["audio_path"])
        if resp.get("schema"):
            print("[Schema]:", json.dumps(resp["schema"], ensure_ascii=False, indent=2))

        turn = 2
        while session.state in ("awaiting_dataset_confirmation", "awaiting_another_bayt"):
            if session.state == "awaiting_dataset_confirmation":
                ans = input("\nإجابتك (آه / لأ): ").strip()
                resp = session.reply(ans, generate_tts=True, tts_out_dir=out_dir)
            else:
                print(f"\n--- بيت إضافي #{turn} ---")
                ns1 = input("الشطر الأول: ").strip()
                ns2 = input("الشطر التاني: ").strip()
                resp = session.reply((ns1, ns2), generate_tts=True, tts_out_dir=out_dir)
            print("\n[الرد]:", resp["reply_ar"])
            if resp.get("audio_path"):
                print("[الصوت]:", resp["audio_path"])
            if resp.get("schema"):
                print("[Schema]:", json.dumps(resp["schema"], ensure_ascii=False, indent=2))
            turn += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Amr's End-to-End Bahr_Meter Orchestrator")
    parser.add_argument("--shatr1", type=str, default=None, help="First shatr text")
    parser.add_argument("--shatr2", type=str, default=None, help="Second shatr text")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file for Whisper ASR")
    parser.add_argument("--tts-dir", type=str, default=str(Path(__file__).resolve().parents[1] / "examples_audio"))
    parser.add_argument("--no-tts", action="store_true", help="Disable Gemini TTS audio generation")
    parser.add_argument("--no-llm", action="store_true", help="Disable live Gemini LLM calls")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap on lookup rows")
    parser.add_argument("--interactive", action="store_true", help="Run interactive terminal loop")
    args = parser.parse_args()

    engine = BahrEngine.from_local(max_rows=args.max_rows, with_asr=bool(args.audio))
    out_dir = Path(args.tts_dir)

    if args.interactive or (not args.shatr1 and not args.audio):
        _run_interactive_cli(engine, out_dir)
        return

    session = BahrSession(engine=engine, use_llm=not args.no_llm)
    res = session.start(
        args.shatr1,
        args.shatr2,
        audio_path=args.audio,
        generate_tts=not args.no_tts,
        tts_out_dir=out_dir,
    )
    print(json.dumps({
        "case": res["case"],
        "state": res["state"],
        "reply_ar": res["reply_ar"],
        "schema": res["schema"],
        "audio_path": res["audio_path"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
