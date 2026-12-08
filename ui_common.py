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

APP_URL = "https://clinical-intake-agent.streamlit.app"
REPO_URL = "https://github.com/prachikaag/clinical-intake-agent"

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
.ctm-redacted {color:#1d4ed8;}  /* text the AI reads: blue */
.ctm-pii {background:#ede9fe; color:#6d28d9; border:1px solid #c4b5fd; padding:1px 6px; border-radius:5px;
          font-size:0.8rem; font-weight:600;}  /* removed details: purple */
.ctm-purple {background:#ede9fe; color:#6d28d9; border-color:#c4b5fd;}
.ctm-legend {font-size:0.8rem; color:#64748b; margin:0 0 6px 0;}
.ctm-legend .sw {display:inline-block; width:10px; height:10px; border-radius:3px; margin:0 4px 0 10px; vertical-align:middle;}
.ctm-steps {display:flex; gap:8px; margin: 0 0 1.2rem 0; flex-wrap:wrap;}
.ctm-step {flex:1; min-width:120px; padding:8px 12px; border-radius:10px; background:#f1f5f9; color:#64748b;
           font-size:0.85rem; font-weight:600; border:1px solid #e2e8f0;}
.ctm-step.done {background:#e7f6ec; color:#166534; border-color:#bbe5c8;}
.ctm-step.active {background:#2563eb; color:white; border-color:#2563eb;}
.ctm-bar {height:8px; background:#e2e8f0; border-radius:99px; overflow:hidden; margin:4px 0 8px 0;}
.ctm-bar > div {height:100%; background:#2563eb; border-radius:99px;}
.ctm-quote {border-left:3px solid #cbd5e1; padding-left:10px; color:#475569; font-size:0.88rem; margin:2px 0 6px 0;}
@media (prefers-color-scheme: dark) {
  .ctm-redacted {background:#0f172a; border-color:#334155; color:#93c5fd;}
  .ctm-pii, .ctm-purple {background:#3b0764; color:#e9d5ff; border-color:#7e22ce;}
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
    for k in list(st.session_state.keys()):
        if k in ("intake", "answers", "results", "draft", "demo_case", "round", "pending_draft", "input_method",
                 "free_finish") or str(k).startswith("about_"):
            st.session_state.pop(k, None)


START_DEMO, START_NEW = "🧪 Walk through a demo", "✍️ New intake"


@st.dialog("Start a new intake")
def new_intake_dialog() -> None:
    st.markdown("How would you like to start?")
    a, b = st.columns(2)
    with a.container(border=True):
        st.markdown("#### 🧪 Demo intake")
        st.caption("Pick a scripted synthetic patient (e.g. multiple sclerosis) and walk through every step. "
                   "Precomputed, so it's free and instant.")
        demo = st.button("Walk through a demo", use_container_width=True, type="primary")
    with b.container(border=True):
        st.markdown("#### ✍️ New intake")
        st.caption("Describe your own symptoms by typing or speaking, with optional details that improve "
                   "trial matching.")
        new = st.button("Create a new intake", use_container_width=True)
    if demo or new:
        reset_intake()
        st.session_state["start_mode"] = START_DEMO if demo else START_NEW
        st.switch_page("pages/1_Intake.py")


def sidebar() -> None:
    from ctm.config import CHECKER_MODEL, DDX_MODEL, MAX_LIVE_RUNS_PER_SESSION, SYMPTOM_MODEL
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
            new_intake_dialog()
        st.caption(DISCLAIMER)
        st.caption(f"[Project on GitHub]({REPO_URL})")


# ------------------------------------------------------------------ renderers

def redacted_html(text: str) -> str:
    esc = html.escape(text)
    return re.sub(r"&lt;([A-Z_]+)&gt;", r'<span class="ctm-pii">\1</span>', esc).replace("\n", "<br>")


def render_redaction(red: dict) -> None:
    ents = red.get("entities", [])
    st.markdown('<div class="ctm-legend"><span class="sw" style="background:#2563eb;margin-left:0"></span>Text the AI reads'
                '<span class="sw" style="background:#7c3aed"></span>Personal details removed</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="ctm-redacted">{redacted_html(red["text"])}</div>', unsafe_allow_html=True)
    if ents:
        counts: dict[str, int] = {}
        for e in ents:
            counts[e["type"]] = counts.get(e["type"], 0) + 1
        chips = "".join(badge(f"{k} × {v}", "purple") for k, v in counts.items())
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


TIERS = {"likely": ("Likely match", "green"), "possible": ("Possible: needs more info", "amber"),
         "no": ("Not eligible", "red")}
STATUS_ICON = {"met": "✅", "not_met": "❌", "unknown": "❔"}


def trial_match(t: dict) -> dict:
    """Match tier for a screened trial (recomputed if the cached result predates tiers)."""
    from ctm.trials.checker import match_summary
    d = t["decision"]
    return d.get("match") or match_summary(d["criteria"], d["label"])


def render_profile(symptoms: dict) -> None:
    """The patient facts trials are matched against."""
    def chips(vals, color):
        return " ".join(badge(v, color) for v in vals) if vals else '<span style="color:#94a3b8">not given</span>'
    rows = [("Age", chips([f"{symptoms['age']} years"] if symptoms.get("age") else [], "blue")),
            ("Sex", chips([symptoms["sex"]] if symptoms.get("sex") else [], "blue")),
            ("Ethnicity", chips(symptoms.get("ethnicity"), "blue")),
            ("Diagnosis", chips([k[:1].upper() + k[1:] for k in symptoms.get("known_conditions") or []], "purple")),
            ("Pre-existing conditions", chips(symptoms.get("history"), "amber")),
            ("Says they don't have", chips(symptoms.get("denied"), "grey")),
            ("Medications", chips(symptoms.get("medications"), "grey"))]
    st.markdown("".join(f"<div style='margin:3px 0'><b style='display:inline-block;min-width:190px'>{k}</b>{v}</div>"
                        for k, v in rows), unsafe_allow_html=True)


PROFILE_CHECKS = [("age", "Age"), ("sex", "Sex"), ("ethnicity", "Ethnicity"), ("diagnosis", "Diagnosis"),
                  ("condition", "Conditions"), ("pregnancy", "Pregnancy"), ("medication", "Medications")]
BASIS_LABEL = dict(PROFILE_CHECKS) | {"lab": "Test result", "administrative": "Study team", "other": ""}


def _favourable(r: dict) -> bool | None:
    """True = good for the patient, False = rules them out, None = unknown."""
    if r["status"] == "unknown":
        return None
    return (r["status"] == "met") == (r["kind"] == "inclusion")


def profile_checks(criteria: list[dict]) -> str:
    """One line: Age ✅ · Sex ✅ · Ethnicity ❔ · Conditions ❌ (only for aspects the trial has criteria about)."""
    out = []
    for basis, label in PROFILE_CHECKS:
        rs = [r for r in criteria if r.get("basis") == basis]
        if not rs:
            continue
        fav = [_favourable(r) for r in rs]
        icon = "❌" if False in fav else ("❔" if None in fav else "✅")
        out.append(f"{label} {icon}")
    return " · ".join(out)


def _criterion_icon(r: dict) -> str:
    if r["kind"] == "exclusion":  # exclusion "met" means it applies: bad for the patient
        return {"met": "⛔", "not_met": "✅", "unknown": "❔"}.get(r["status"], "❔")
    return STATUS_ICON.get(r["status"], "❔")


def render_trial(t: dict) -> None:
    m, d = t["meta"], t.get("decision")
    with st.container(border=True):
        st.markdown(f"**[{t['title']}]({m['url']})**")
        chips = [badge(m["nct_id"], "blue")]
        if d:
            label, color = TIERS[trial_match(t)["tier"]]
            chips.insert(0, badge(label, color))
        else:
            chips.insert(0, badge("Not screened", "grey"))
        chips.append(badge(("Your diagnosis: " if t.get("known_condition") else "Possible condition: ") + t["condition"],
                           "purple" if t.get("known_condition") else "grey"))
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
            mt = trial_match(t)
            st.markdown(f"**Inclusion criteria met: {mt['inclusion_met']} of {mt['inclusion_total']} "
                        f"({mt['score']:.0%})**" + (f" · {mt['blockers']} blocker(s)" if mt["blockers"] else ""))
            st.markdown(bar(mt["score"]), unsafe_allow_html=True)
            checks = profile_checks(d["criteria"])
            if checks:
                st.markdown(f"<div style='font-size:0.9rem'>{checks}</div>", unsafe_allow_html=True)
            unknown = sum(r["status"] == "unknown" for r in d["criteria"])
            if unknown:
                st.caption(f"❔ {unknown} criteria to confirm with the study team")
            with st.expander("Criterion-by-criterion checklist"):
                for kind in ("inclusion", "exclusion"):
                    items = [r for r in d["criteria"] if r["kind"] == kind]
                    if not items:
                        continue
                    st.markdown(f"**{kind.capitalize()} criteria**")
                    if kind == "exclusion":
                        st.caption("⛔ the exclusion applies to you · ✅ it doesn't · ❔ not mentioned")
                    for r in items:
                        tag = BASIS_LABEL.get(r.get("basis") or "", "")
                        tag_html = f" {badge(tag, 'grey')}" if tag else ""
                        st.markdown(f"{_criterion_icon(r)} {html.escape(r['text'])}{tag_html}", unsafe_allow_html=True)
                        if r.get("evidence"):
                            st.markdown(f'<div class="ctm-quote">“{html.escape(r["evidence"])}”</div>',
                                        unsafe_allow_html=True)
        if t.get("summary"):
            with st.expander("About this study"):
                st.write(t["summary"])
