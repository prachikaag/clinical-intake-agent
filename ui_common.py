"""Shared Streamlit helpers: secrets bootstrap, styling, sidebar and render functions.

`bootstrap()` must run before anything from `ctm` is imported: ctm.config reads the API key from the
environment at import time, and on Streamlit Cloud the key lives in st.secrets.
"""
import html
import os
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SECRET_KEYS = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "MAX_LIVE_RUNS_PER_SESSION", "CTM_OFFLINE",
               "CTM_PROFILE_MODEL", "CTM_SYMPTOM_MODEL", "CTM_DDX_MODEL", "CTM_CHECKER_MODEL"]

DISCLAIMER = ("Research demo on synthetic data. **Not medical advice and not a diagnosis.** "
              "Results are possible conditions to discuss with a doctor. In an emergency, call your local emergency number.")


def bootstrap() -> None:
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    try:
        for k in SECRET_KEYS:
            if k in st.secrets and not os.getenv(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:  # no secrets.toml locally: fall back to environment variables
        pass


CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1150px;}
.ctm-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;
            margin-right:6px; border:1px solid transparent; white-space:nowrap;}
.ctm-green {background:#e7f6ec; color:#166534; border-color:#bbe5c8;}
.ctm-red {background:#fdecec; color:#991b1b; border-color:#f5c2c2;}
.ctm-amber {background:#fff6e0; color:#92400e; border-color:#f6dc9c;}
.ctm-grey {background:#f1f3f5; color:#475569; border-color:#e2e8f0;}
.ctm-blue {background:#e8f0fe; color:#1e40af; border-color:#c7d7fb;}
.ctm-redacted {font-family: ui-monospace, Menlo, monospace; font-size:0.9rem; line-height:1.6;
               background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:14px 16px;}
.ctm-pii {background:#1e293b; color:#f8fafc; padding:1px 6px; border-radius:5px; font-size:0.8rem;}
.ctm-steps {display:flex; gap:8px; margin: 0 0 1.2rem 0; flex-wrap:wrap;}
.ctm-step {flex:1; min-width:120px; padding:8px 12px; border-radius:10px; background:#f1f5f9; color:#64748b;
           font-size:0.85rem; font-weight:600; border:1px solid #e2e8f0;}
.ctm-step.done {background:#e7f6ec; color:#166534; border-color:#bbe5c8;}
.ctm-step.active {background:#2563eb; color:white; border-color:#2563eb;}
.ctm-bar {height:8px; background:#e2e8f0; border-radius:99px; overflow:hidden; margin:4px 0 8px 0;}
.ctm-bar > div {height:100%; background:#2563eb; border-radius:99px;}
.ctm-quote {border-left:3px solid #cbd5e1; padding-left:10px; color:#475569; font-size:0.88rem; margin:2px 0 6px 0;}
@media (prefers-color-scheme: dark) {
  .ctm-redacted {background:#0f172a; border-color:#334155;}
  .ctm-step {background:#1e293b; border-color:#334155; color:#94a3b8;}
}
</style>
"""


def page_setup(title: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    sidebar()


def badge(text: str, color: str = "grey") -> str:
    return f'<span class="ctm-badge ctm-{color}">{html.escape(text)}</span>'


def bar(value: float) -> str:
    pct = max(0.0, min(1.0, float(value))) * 100
    return f'<div class="ctm-bar"><div style="width:{pct:.0f}%"></div></div>'


def steps(active: int) -> None:
    names = ["1 · Describe", "2 · Review", "3 · Follow-up", "4 · Results"]
    cells = "".join(
        f'<div class="ctm-step {"done" if i < active else "active" if i == active else ""}">{n}</div>'
        for i, n in enumerate(names))
    st.markdown(f'<div class="ctm-steps">{cells}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ session + limits

def live_mode() -> bool:
    from ctm.config import OFFLINE
    return not OFFLINE


def runs_left() -> int:
    from ctm.config import MAX_LIVE_RUNS_PER_SESSION
    return MAX_LIVE_RUNS_PER_SESSION - st.session_state.get("live_runs", 0)


def can_run_live() -> bool:
    return not live_mode() or runs_left() > 0


def count_live_run() -> None:
    if live_mode():
        st.session_state["live_runs"] = st.session_state.get("live_runs", 0) + 1


def reset_intake() -> None:
    for k in ("intake", "answers", "results", "draft", "demo_case", "round", "free_finish"):
        st.session_state.pop(k, None)


def sidebar() -> None:
    from ctm.config import CHECKER_MODEL, MAX_LIVE_RUNS_PER_SESSION, SYMPTOM_MODEL
    from ctm.intake import transcribe

    with st.sidebar:
        st.markdown("### Engine")
        if live_mode():
            st.markdown(badge("Live · Claude", "blue"), unsafe_allow_html=True)
            st.caption(f"Symptoms + conditions: `{SYMPTOM_MODEL}`  \nEligibility checks: `{CHECKER_MODEL}`")
            left = runs_left()
            st.progress(max(left, 0) / MAX_LIVE_RUNS_PER_SESSION,
                        text=f"{max(left, 0)} of {MAX_LIVE_RUNS_PER_SESSION} live runs left this session")
        else:
            st.markdown(badge("Offline rules", "amber"), unsafe_allow_html=True)
            st.caption("No `ANTHROPIC_API_KEY` found, so rule-based stand-ins run instead of Claude. "
                       "Demo cases and trial search still work.")
        st.caption("Voice input: " + ("on" if transcribe.available() else "off (no `OPENAI_API_KEY`)"))
        st.divider()
        if st.button("Start a new intake", use_container_width=True):
            reset_intake()
            st.switch_page("pages/1_Intake.py")
        st.caption(DISCLAIMER)


# ------------------------------------------------------------------ renderers

def redacted_html(text: str) -> str:
    esc = html.escape(text)
    return re.sub(r"&lt;([A-Z_]+)&gt;", r'<span class="ctm-pii">\1</span>', esc).replace("\n", "<br>")


def render_redaction(red: dict) -> None:
    ents = red.get("entities", [])
    st.markdown(f'<div class="ctm-redacted">{redacted_html(red["text"])}</div>', unsafe_allow_html=True)
    if ents:
        counts: dict[str, int] = {}
        for e in ents:
            counts[e["type"]] = counts.get(e["type"], 0) + 1
        chips = "".join(badge(f"{k} × {v}", "grey") for k, v in counts.items())
        st.markdown(f"<div style='margin-top:8px'>Removed before anything reached the AI: {chips}</div>",
                    unsafe_allow_html=True)
        st.caption(f"Engine: {red.get('engine', 'regex')}")
    else:
        st.caption("No personal details detected.")


SYSTEM_ICONS = {"cardiovascular": "🫀", "respiratory": "🫁", "ENT": "👂", "gastrointestinal": "🍽️",
                "neurological": "🧠", "musculoskeletal": "🦴", "skin": "🩹", "genitourinary": "💧",
                "psychological": "💭", "general": "🌡️"}


def render_groups(symptoms: dict) -> None:
    groups = symptoms.get("groups", [])
    meta = []
    if symptoms.get("age"):
        meta.append(f"{symptoms['age']} years")
    if symptoms.get("sex"):
        meta.append(symptoms["sex"])
    if symptoms.get("chief_complaint"):
        st.markdown(f"**Main concern:** {symptoms['chief_complaint']}")
    if meta:
        st.caption(" · ".join(meta))
    if not groups:
        st.info("No specific symptoms were recognised. The follow-up questions will help.")
        return
    cols = st.columns(min(3, len(groups)))
    for i, g in enumerate(groups):
        with cols[i % len(cols)].container(border=True):
            icon = SYSTEM_ICONS.get(g.get("system", ""), "•")
            head = f"{icon} **{str(g.get('system', '')).capitalize()}**"
            if g.get("outlier"):
                head += " " + badge("doesn't fit the main picture", "amber")
            st.markdown(head, unsafe_allow_html=True)
            st.markdown("\n".join(f"- {s}" for s in g.get("symptoms", [])))
            bits = []
            if g.get("severity"):
                bits.append(f"severity {g['severity']}/10")
            if g.get("duration"):
                bits.append(str(g["duration"]))
            if bits:
                st.caption(" · ".join(bits))


def render_red_flags(flags: list[dict]) -> None:
    msgs = list(dict.fromkeys(f["message"] for f in flags))
    st.error("### ⚠️ Please seek help now\n\n" + "\n\n".join(msgs))
    for f in flags:
        st.markdown(f"- **{f['name']}** — matched: “{f['matched']}”")
    st.caption("This tool stops here on purpose: these warning signs need a person, not a website.")


LABELS = {2: ("No blockers found", "green"), 1: ("Likely excluded", "red"), 0: ("Not a match", "grey")}
STATUS_ICON = {"met": "✅", "not_met": "❌", "unknown": "❔"}


def render_trial(t: dict) -> None:
    m, d = t["meta"], t.get("decision")
    with st.container(border=True):
        st.markdown(f"**[{t['title']}]({m['url']})**")
        chips = [badge(m["nct_id"], "blue")]
        if d:
            label, color = LABELS[d["label"]]
            chips.insert(0, badge(label, color))
        else:
            chips.insert(0, badge("Not screened", "grey"))
        if m.get("phases"):
            chips.append(badge(", ".join(p.replace("PHASE", "Phase ").replace("NA", "N/A") for p in m["phases"]), "grey"))
        ages = " – ".join(x for x in (m.get("min_age"), m.get("max_age")) if x)
        if ages:
            chips.append(badge(f"Ages {ages}", "grey"))
        st.markdown(" ".join(chips), unsafe_allow_html=True)
        if m.get("locations"):
            more = f" + {m['n_locations'] - len(m['locations'])} more" if m["n_locations"] > len(m["locations"]) else ""
            st.caption("📍 " + " · ".join(m["locations"][:3]) + more)
        if d:
            c = d["counts"]
            st.markdown(f"{STATUS_ICON['met']} {c['met']} met · {STATUS_ICON['not_met']} {c['not_met']} not met · "
                        f"{STATUS_ICON['unknown']} {c['unknown']} to confirm with the study team")
            with st.expander("Criterion-by-criterion checklist"):
                for kind in ("inclusion", "exclusion"):
                    items = [r for r in d["criteria"] if r["kind"] == kind]
                    if not items:
                        continue
                    st.markdown(f"**{kind.capitalize()} criteria**")
                    if kind == "exclusion":
                        st.caption("For exclusions, ✅ means the exclusion applies to you.")
                    for r in items:
                        st.markdown(f"{STATUS_ICON.get(r['status'], '❔')} {r['text']}")
                        if r.get("evidence"):
                            st.markdown(f'<div class="ctm-quote">“{html.escape(r["evidence"])}”</div>',
                                        unsafe_allow_html=True)
        if t.get("summary"):
            with st.expander("About this study"):
                st.write(t["summary"])
