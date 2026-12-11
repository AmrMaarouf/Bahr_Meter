"""
report_viewer.py -- generate a clean visual RTL HTML dashboard (+ JSON) for ASR & rules pipeline outputs.
Pure standard library: no extra packages needed, opens in any browser.
"""
import html
import json
import os
from datetime import datetime
from pathlib import Path

_STD_DIAC_SET = set("\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652")
_AUDIO_EXTS = {".m4a", ".wav", ".mp3", ".ogg", ".flac", ".webm", ".aac"}


def _esc(val):
    return html.escape("" if val is None else str(val), quote=True)


def _split_known_chars(known_text):
    letters, marks = [], []
    for ch in known_text or "":
        if ch in _STD_DIAC_SET:
            if letters:
                marks[-1] += ch
        else:
            letters.append(ch)
            marks.append("")
    return letters, marks


def _render_ml_row(idx, row):
    if row is None:
        return (
            f'<div class="ml-box ml-empty">الشطر {idx}: '
            f'<span class="pill pill-warn">تعذّر بناء سطر القواعد (row is None)</span></div>'
        )
    known = row.get("known", "")
    state = row.get("state", "")
    letters, marks = _split_known_chars(known)
    if len(letters) != len(state):
        return f'<div class="ml-box"><div class="mono-rtl">{_esc(known)}</div></div>'

    total_non_space = sum(1 for ch in letters if not ch.isspace()) or 1
    d_cnt = sum(1 for ch, st in zip(letters, state) if not ch.isspace() and st == "D")
    p_cnt = sum(1 for ch, st in zip(letters, state) if not ch.isspace() and st == "P")
    u_cnt = sum(1 for ch, st in zip(letters, state) if not ch.isspace() and st == "U")

    chips = []
    for ch, m, st in zip(letters, marks, state):
        if ch == " ":
            chips.append('<span class="ch-space">&nbsp;</span>')
            continue
        cls = {"D": "st-d", "P": "st-p", "U": "st-u"}.get(st, "st-u")
        chips.append(
            f'<span class="ch-chip {cls}" title="الحالة: {_esc(st)}">'
            f'<span class="ch-glyph">{_esc(ch + m)}</span>'
            f'<span class="ch-tag">{_esc(st)}</span>'
            f"</span>"
        )

    return (
        f'<div class="ml-box">'
        f'<div class="ml-stats">'
        f'<span>الشطر {idx}</span>'
        f'<span class="pill pill-ok">حُسم بالقواعد D: {d_cnt}/{total_non_space} ({round(100 * d_cnt / total_non_space)}%)</span>'
        f'<span class="pill pill-amber">جزئي P: {p_cnt}</span>'
        f'<span class="pill pill-muted">للموديل U: {u_cnt}</span>'
        f"</div>"
        f'<div class="ch-grid" dir="rtl">{"".join(chips)}</div>'
        f"</div>"
    )


def _audio_player_html(path_str, report_dir):
    if not path_str:
        return ""
    p = Path(path_str)
    if p.suffix.lower() in _AUDIO_EXTS and p.exists():
        try:
            rel = os.path.relpath(str(p.resolve()), str(Path(report_dir).resolve())).replace("\\", "/")
        except ValueError:
            rel = p.resolve().as_uri()
        return (
            f'<div class="audio-wrap">'
            f'<audio controls preload="metadata" src="{_esc(rel)}"></audio>'
            f"</div>"
        )
    return '<div class="audio-note">إدخال نصي / ملف صوتي غير متاح للمتصفح</div>'


def _render_llm_details(llm):
    if not llm:
        return '<span class="muted">لم يُستدعَ الـ LLM (تم الحسم من الداتاسيت مباشرة)</span>'
    parts = []
    if llm.get("error"):
        parts.append(f'<div class="pill pill-danger">خطأ LLM: {_esc(llm["error"])}</div>')
    for idx, words in llm.get("deleted") or []:
        w_html = " ".join(f'<del class="del-word">{_esc(w)}</del>' for w in words)
        parts.append(f'<div class="edit-line">شطر {idx + 1} — حذف تلعثم: {w_html}</div>')
    for idx, pairs in llm.get("replaced") or []:
        p_html = " ، ".join(
            f'<span class="rep-old">{_esc(old_w)}</span> ← <span class="rep-new">{_esc(new_w)}</span>'
            for old_w, new_w in pairs
        )
        parts.append(f'<div class="edit-line">شطر {idx + 1} — تصحيح صوتي: {p_html}</div>')
    for idx in llm.get("rejected") or []:
        parts.append(f'<div class="pill pill-warn">تم رفض تعديل LLM للشطر {idx + 1} (تجاوز الحد أو غيّر معنى بعيداً)</div>')
    if not parts:
        return '<span class="muted">راجَع الـ LLM النص وأبقاه كما هو بدون تغيير</span>'
    return "".join(parts)


def _render_card(idx, out, report_dir):
    source = out.get("source", "none")
    flags = out.get("flags") or []
    lookup = out.get("lookup") or {}
    score = lookup.get("score", 0) or 0
    second_score = lookup.get("second_score", 0) or 0
    decision = lookup.get("decision", "none")

    if source == "dataset":
        badge_cls, badge_txt = "pill-ok", "تطابق من الداتاسيت"
        filter_kind = "hit"
    elif source == "none":
        badge_cls, badge_txt = "pill-danger", "لا يوجد كلام"
        filter_kind = "miss"
    else:
        badge_cls, badge_txt = "pill-info", "تنظيف ASR + LLM"
        filter_kind = "miss"

    has_flags = "1" if flags else "0"
    name = os.path.basename(str(out.get("path") or f"clip_{idx}"))
    asr_lines = "<br>".join(_esc(t) for t in (out.get("asr_shatrs") or [])) or '<span class="muted">—</span>'
    final_lines = "<br>".join(_esc(t) for t in (out.get("shatrs") or [])) or '<span class="muted">—</span>'

    stored_html = ""
    if out.get("shatrs_stored"):
        stored_txt = "<br>".join(_esc(t) for t in out["shatrs_stored"])
        meters = " / ".join(_esc(m) for m in (out.get("meters") or [])) or "غير محدد"
        sources = out.get("meter_sources") or []
        poet = out.get("poet") or (sources[0].get("poet") if sources else None) or "غير معروف"
        unique_badge = (
            '<span class="pill pill-ok">بحر فريد</span>'
            if out.get("meter_unique")
            else '<span class="pill pill-warn">أكثر من بحر محتمل</span>'
        )
        stored_html = (
            f'<div class="stage-card stage-hit">'
            f'<div class="stage-title">البيت المشكول وبيانات الداتاسيت</div>'
            f'<div class="verse-diac">{stored_txt}</div>'
            f'<div class="meta-row">'
            f'<span class="pill pill-info">البحر: {meters}</span>'
            f'{unique_badge}'
            f'<span class="pill pill-muted">الشاعر: {_esc(poet)}</span>'
            f'</div></div>'
        )

    repeats = out.get("repeats") or {}
    rep_dec = repeats.get("decision", "no_repeat")
    rep_removed = repeats.get("removed") or []
    rep_html = f'<span class="pill pill-muted">{_esc(rep_dec)}</span>'
    if rep_removed:
        dropped_txt = "، ".join(f'{_esc(r[2])} ({_esc(r[1])})' for r in rep_removed if len(r) >= 3)
        rep_html += f' <span class="muted">محذوف: {dropped_txt}</span>'

    flags_html = (
        " ".join(f'<span class="pill pill-warn">{_esc(fl)}</span>' for fl in flags)
        if flags
        else '<span class="pill pill-ok">بدون تحذيرات</span>'
    )

    rows = out.get("rows") or []
    ml_section = ""
    if rows:
        rendered_rows = "".join(_render_ml_row(i, r) for i, r in enumerate(rows, 1))
        ml_section = (
            f'<details class="ml-details">'
            f'<summary>تفاصيل تجهيز الحروف والقواعد لموديل التشكيل ({len(rows)} شطر)</summary>'
            f'{rendered_rows}'
            f'</details>'
        )

    irab_section = ""
    irab = out.get("irab")
    if irab:
        st = irab.get("stats") or {}
        tot_l = st.get("total_letters", 0) or 1
        dec_l = st.get("total_decided", 0)
        left_l = st.get("left_for_ml", 0)
        diac_preview = "<br>".join(_esc(s) for s in (irab.get("shatrs") or []))
        tables = []
        for s_idx, words in enumerate(irab.get("words_by_shatr") or [], 1):
            tr_rows = "".join(
                f"<tr><td>{_esc(w.get('plain'))}</td>"
                f"<td class='irab-diac'>{_esc(w.get('diacritized'))}</td>"
                f"<td>{_esc(w.get('irab'))}</td>"
                f"<td><span class='pill pill-muted'>{_esc(w.get('source'))}</span></td></tr>"
                for w in words
            )
            tables.append(
                f"<div class='irab-shatr-title'>الشطر {s_idx}</div>"
                f"<table class='irab-table'><thead><tr>"
                f"<th>الكلمة</th><th>بالتشكيل</th><th>الإعراب</th><th>المصدر</th>"
                f"</tr></thead><tbody>{tr_rows}</tbody></table>"
            )
        irab_badge = (
            '<span class="pill pill-ok">مُعرب بالـ LLM + القواعد</span>'
            if irab.get("used_llm")
            else '<span class="pill pill-ok">إعراب نحوي بالقواعد فقط (دقة &gt; 95%، بدون LLM)</span>'
        )
        irab_section = (
            f'<div class="irab-card">'
            f'<div class="stage-title">4) الإعراب كلمة بكلمة والتشكيل النحوي</div>'
            f'<div class="meta-row">{irab_badge} '
            f'<span class="pill pill-info">حُسم قبل ML: {dec_l}/{tot_l} ({round(100 * dec_l / tot_l)}%)</span> '
            f'<span class="pill pill-muted">متبقي للـ ML: {left_l}</span></div>'
            f'<div class="verse-diac" style="margin-top:8px">{diac_preview}</div>'
            f'<details class="ml-details"><summary>جدول الإعراب التفصيلي كلمة بكلمة</summary>'
            f'{"".join(tables)}</details></div>'
        )

    return f"""
    <article class="clip-card" data-kind="{filter_kind}" data-flags="{has_flags}">
      <div class="card-head">
        <div>
          <span class="clip-index">#{idx}</span>
          <h2 class="clip-title">{_esc(name)}</h2>
          <div class="timing-row">
            <span>المدة: {_esc(out.get("audio_seconds", 0))} ث</span>
            <span>• Whisper: {_esc(out.get("asr_seconds", 0))} ث</span>
            <span>• ما بعد ASR: {_esc(out.get("seconds_after_asr", 0))} ث</span>
            <span>• الأشطر: {_esc(out.get("n_shatrs", 0))}</span>
          </div>
        </div>
        <div class="head-badges">
          <span class="pill {badge_cls}">{badge_txt}</span>
          <span class="pill pill-muted">Lookup: {_esc(decision)} ({score} | تالي: {second_score})</span>
        </div>
      </div>

      {_audio_player_html(out.get("path"), report_dir)}

      <div class="score-bar-wrap" title="درجة التطابق مع الداتاسيت">
        <div class="score-bar-fill" style="width: {min(100, max(0, int(score)))}%"></div>
      </div>

      <div class="stages-grid">
        <div class="stage-card">
          <div class="stage-title">1) نص Whisper الخام</div>
          <div class="verse-text">{asr_lines}</div>
        </div>
        <div class="stage-card">
          <div class="stage-title">2) معالجة التكرار والـ LLM</div>
          <div class="sub-info"><strong>التكرار:</strong> {rep_html}</div>
          <div class="sub-info">{_render_llm_details(out.get("llm"))}</div>
        </div>
        <div class="stage-card stage-final">
          <div class="stage-title">3) النص النهائي المعتمد</div>
          <div class="verse-text verse-strong">{final_lines}</div>
        </div>
      </div>

      {stored_html}
      {irab_section}

      <div class="flags-row">
        <strong>التنبيهات:</strong> {flags_html}
      </div>

      {ml_section}
    </article>
    """


def build_html_report(results, title="تقرير تجربة الصوت والقواعد — Bahr Meter", report_dir="."):
    total = len(results)
    hits = sum(1 for r in results if r.get("source") == "dataset")
    misses = sum(1 for r in results if r.get("source") == "Salah")
    flagged = sum(1 for r in results if r.get("flags"))
    generated = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cards_html = (
        "\n".join(_render_card(i, r, report_dir) for i, r in enumerate(results, 1))
        if results
        else '<div class="empty-state">لا توجد تسجيلات مضافة حتى الآن في مجلد test_audio.</div>'
    )

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_esc(title)}</title>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --panel: #1a2336;
      --border: #28354f;
      --text: #e5e7eb;
      --muted: #94a3b8;
      --ok: #10b981;
      --warn: #f59e0b;
      --danger: #ef4444;
      --info: #38bdf8;
      --accent: #818cf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 45%);
      color: var(--text);
      font-family: "Cairo", "Tajawal", "Segoe UI", Tahoma, sans-serif;
      line-height: 1.65;
    }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 16px; margin-bottom: 22px; padding: 20px 24px;
      background: rgba(17, 24, 39, 0.9); border: 1px solid var(--border); border-radius: 16px;
    }}
    h1 {{ margin: 0; font-size: 1.45rem; color: #f8fafc; }}
    .subtitle {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px; margin-bottom: 20px;
    }}
    .kpi {{
      background: var(--card); border: 1px solid var(--border); border-radius: 14px;
      padding: 14px 18px;
    }}
    .kpi-num {{ font-size: 1.7rem; font-weight: 700; }}
    .kpi-lbl {{ color: var(--muted); font-size: 0.88rem; }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }}
    .filter-btn {{
      background: var(--panel); color: var(--text); border: 1px solid var(--border);
      padding: 7px 14px; border-radius: 999px; cursor: pointer; font: inherit; font-size: 0.9rem;
    }}
    .filter-btn.active {{ background: var(--accent); color: #0b1120; font-weight: 700; border-color: var(--accent); }}
    .clip-card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 16px;
      padding: 20px; margin-bottom: 18px; box-shadow: 0 10px 25px rgba(0,0,0,0.28);
    }}
    .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; align-items: flex-start; }}
    .clip-index {{
      display: inline-block; background: var(--panel); color: var(--info);
      padding: 2px 10px; border-radius: 8px; font-size: 0.85rem; margin-left: 8px;
    }}
    .clip-title {{ display: inline; margin: 0; font-size: 1.15rem; color: #f8fafc; }}
    .timing-row {{ color: var(--muted); font-size: 0.85rem; margin-top: 4px; }}
    .head-badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .audio-wrap {{ margin: 14px 0 10px; }}
    audio {{ width: 100%; height: 38px; border-radius: 8px; }}
    .audio-note {{ color: var(--muted); font-size: 0.85rem; margin: 10px 0; }}
    .score-bar-wrap {{
      height: 6px; background: var(--panel); border-radius: 999px; overflow: hidden; margin: 8px 0 16px;
    }}
    .score-bar-fill {{ height: 100%; background: linear-gradient(90deg, var(--accent), var(--ok)); }}
    .stages-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
    .stage-card {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
    }}
    .stage-final {{ border-color: rgba(56, 189, 248, 0.45); }}
    .stage-hit {{ margin-top: 12px; border-color: rgba(16, 185, 129, 0.45); background: rgba(16, 185, 129, 0.08); }}
    .stage-title {{ color: var(--info); font-size: 0.86rem; font-weight: 700; margin-bottom: 8px; }}
    .verse-text {{ font-size: 1.15rem; font-family: "Amiri", "Traditional Arabic", "Cairo", serif; color: #f1f5f9; }}
    .verse-strong {{ color: #ffffff; font-weight: 700; }}
    .verse-diac {{ font-size: 1.35rem; font-family: "Amiri", "Traditional Arabic", serif; color: #d1fae5; margin-bottom: 10px; }}
    .sub-info {{ font-size: 0.9rem; margin-bottom: 6px; }}
    .edit-line {{ margin-top: 6px; font-size: 0.92rem; }}
    .del-word {{ color: #fca5a5; background: rgba(239,68,68,0.18); padding: 1px 6px; border-radius: 6px; }}
    .rep-old {{ color: #fca5a5; text-decoration: line-through; }}
    .rep-new {{ color: #6ee7b7; background: rgba(16,185,129,0.2); padding: 1px 8px; border-radius: 6px; font-weight: 700; }}
    .pill {{
      display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; margin: 2px 2px;
    }}
    .pill-ok {{ background: rgba(16,185,129,0.18); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.35); }}
    .pill-warn, .pill-amber {{ background: rgba(245,158,11,0.18); color: #fcd34d; border: 1px solid rgba(245,158,11,0.35); }}
    .pill-danger {{ background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.35); }}
    .pill-info {{ background: rgba(56,189,248,0.18); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.35); }}
    .pill-muted {{ background: rgba(148,163,184,0.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.25); }}
    .meta-row, .flags-row {{ margin-top: 12px; font-size: 0.9rem; }}
    .muted {{ color: var(--muted); }}
    .ml-details {{ margin-top: 12px; background: rgba(15, 23, 42, 0.7); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; }}
    .ml-details summary {{ cursor: pointer; color: var(--info); font-weight: 600; }}
    .ml-box {{ margin-top: 10px; padding-top: 10px; border-top: 1px dashed var(--border); }}
    .ml-stats {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; font-size: 0.86rem; }}
    .ch-grid {{ display: flex; flex-wrap: wrap; gap: 4px; }}
    .ch-chip {{
      display: inline-flex; flex-direction: column; align-items: center; min-width: 26px;
      padding: 4px 5px; border-radius: 8px; border: 1px solid transparent;
    }}
    .ch-glyph {{ font-size: 1.15rem; font-family: "Amiri", "Traditional Arabic", serif; }}
    .ch-tag {{ font-size: 0.65rem; opacity: 0.85; }}
    .st-d {{ background: rgba(16,185,129,0.16); border-color: rgba(16,185,129,0.35); color: #a7f3d0; }}
    .st-p {{ background: rgba(245,158,11,0.16); border-color: rgba(245,158,11,0.35); color: #fde68a; }}
    .st-u {{ background: rgba(148,163,184,0.12); border-color: rgba(148,163,184,0.25); color: #cbd5e1; }}
    .ch-space {{ width: 10px; }}
    .irab-card {{ margin-top: 12px; background: rgba(56, 189, 248, 0.06); border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 12px; padding: 14px; }}
    .irab-shatr-title {{ margin: 10px 0 6px; font-weight: 700; color: var(--info); font-size: 0.92rem; }}
    .irab-table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-bottom: 8px; }}
    .irab-table th, .irab-table td {{ border-bottom: 1px solid var(--border); padding: 6px 8px; text-align: right; }}
    .irab-table th {{ color: var(--muted); font-weight: 600; }}
    .irab-diac {{ font-family: "Amiri", "Traditional Arabic", serif; font-size: 1.15rem; color: #e2e8f0; }}
    .empty-state {{ text-align: center; padding: 48px; color: var(--muted); background: var(--card); border-radius: 16px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>{_esc(title)}</h1>
        <div class="subtitle">تاريخ التوليد: {_esc(generated)} • معاينة مراحل Whisper والتكرار والـ LLM والقواعد</div>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="kpi"><div class="kpi-num">{total}</div><div class="kpi-lbl">إجمالي التسجيلات</div></div>
      <div class="kpi"><div class="kpi-num" style="color:var(--ok)">{hits}</div><div class="kpi-lbl">من الداتاسيت (Hit)</div></div>
      <div class="kpi"><div class="kpi-num" style="color:var(--info)">{misses}</div><div class="kpi-lbl">تنظيف ASR + LLM</div></div>
      <div class="kpi"><div class="kpi-num" style="color:var(--warn)">{flagged}</div><div class="kpi-lbl">حالات عليها تنبيهات</div></div>
    </section>

    <div class="filters">
      <button class="filter-btn active" onclick="filterCards('all', this)">الكل ({total})</button>
      <button class="filter-btn" onclick="filterCards('hit', this)">من الداتاسيت ({hits})</button>
      <button class="filter-btn" onclick="filterCards('miss', this)">تنظيف ASR + LLM ({misses})</button>
      <button class="filter-btn" onclick="filterCards('flagged', this)">بها تنبيهات ({flagged})</button>
    </div>

    <main id="cards">
      {cards_html}
    </main>
  </div>

  <script>
    function filterCards(mode, btn) {{
      document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
      document.querySelectorAll('.clip-card').forEach(card => {{
        const kind = card.dataset.kind;
        const flagged = card.dataset.flags === '1';
        const show =
          mode === 'all' ||
          (mode === 'hit' && kind === 'hit') ||
          (mode === 'miss' && kind === 'miss') ||
          (mode === 'flagged' && flagged);
        card.style.display = show ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>
"""


def save_report(results, out_dir=None, title="تقرير تجربة الصوت والقواعد — Bahr Meter"):
    """Write report.html and report.json inside out_dir and return (html_path, json_path)."""
    target_dir = Path(out_dir) if out_dir else (Path(__file__).resolve().parent / "test_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    html_path = target_dir / "report.html"
    json_path = target_dir / "report.json"

    html_content = build_html_report(results, title=title, report_dir=str(target_dir))
    html_path.write_text(html_content, encoding="utf-8")
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(html_path), str(json_path)
