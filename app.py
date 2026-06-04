"""
app.py — MindReframer main Streamlit application.
Save this file in the ROOT of your project folder.
Run with: streamlit run app.py
"""

import streamlit as st
import streamlit.components.v1 as components
from backend import DistortionDetector
from database import (
    init_db, save_entry, get_all_entries,
    get_distortion_frequency, get_daily_entry_counts,
    get_daily_mood_averages, get_streak,
    get_sentence_results_for_entry, export_entries_csv,
    delete_all_data,
)
from analytics import (
    chart_distortion_frequency, chart_daily_activity,
    chart_distortion_pie, chart_mood_trend,
)

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="MindReframer — CBT Journal",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    background-color: #0F1117 !important;
    color: #E2E8F0;
    font-family: 'DM Sans', sans-serif;
}
section[data-testid="stSidebar"] {
    background-color: #141720 !important;
    border-right: 1px solid #2D3748;
}
.brand-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.2rem;
    color: #E2E8F0;
    letter-spacing: -0.5px;
    margin: 0;
    line-height: 1.1;
}
.brand-sub {
    font-size: 0.85rem;
    color: #718096;
    margin-top: 4px;
    letter-spacing: 0.4px;
}
.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #4A5568;
    margin-bottom: 10px;
}
.glass-card {
    background: linear-gradient(135deg, #1A1D27 0%, #151821 100%);
    border: 1px solid #2D3748;
    border-radius: 14px;
    padding: 24px 28px;
    margin-bottom: 18px;
}
.distortion-card {
    background: linear-gradient(135deg, #1A0A0A 0%, #2D1515 100%);
    border: 1px solid #742A2A;
    border-left: 5px solid #E53E3E;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 10px 0;
}
.distortion-label { color: #FC8181; font-size: 0.75rem; font-weight: 600; letter-spacing: 1.2px; text-transform: uppercase; }
.distortion-name  { color: #FEB2B2; font-size: 1.25rem; font-weight: 700; font-family: 'DM Serif Display', serif; margin: 4px 0; }
.confidence-pill  { display: inline-block; background-color: #742A2A; color: #FC8181; font-size: 0.72rem; font-weight: 600; padding: 2px 10px; border-radius: 20px; margin-top: 4px; }
.reframe-card {
    background: linear-gradient(135deg, #0A1A10 0%, #0D2015 100%);
    border: 1px solid #276749;
    border-left: 5px solid #38A169;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 10px 0;
}
.reframe-label { color: #68D391; font-size: 0.75rem; font-weight: 600; letter-spacing: 1.2px; text-transform: uppercase; }
.reframe-text  { color: #C6F6D5; font-size: 1rem; font-weight: 400; line-height: 1.6; margin-top: 6px; }
.balanced-card {
    background: linear-gradient(135deg, #0A1220 0%, #0D1830 100%);
    border: 1px solid #2B4C7E;
    border-left: 5px solid #4299E1;
    border-radius: 10px;
    padding: 18px 22px;
    margin: 10px 0;
}
.balanced-text { color: #BEE3F8; font-size: 1rem; line-height: 1.6; }
.sentence-row {
    background-color: #1A1D27;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    border: 1px solid #2D3748;
    font-size: 0.92rem;
    line-height: 1.5;
    color: #CBD5E0;
}
.sentence-flag { display: inline-block; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.8px; padding: 2px 9px; border-radius: 12px; margin-left: 8px; vertical-align: middle; }
.flag-distortion { background-color: #742A2A; color: #FC8181; }
.flag-balanced   { background-color: #1C4532; color: #68D391; }
.history-row {
    background-color: #1A1D27;
    border: 1px solid #2D3748;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 0.88rem;
}
.history-ts   { color: #4A5568; font-size: 0.75rem; }
.history-text { color: #A0AEC0; margin-top: 4px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%; }
.history-tag  { display: inline-block; background-color: #2D3748; color: #A0AEC0; padding: 2px 8px; border-radius: 10px; font-size: 0.72rem; margin-top: 6px; }
.history-tag-red   { background-color: #742A2A; color: #FC8181; }
.history-tag-green { background-color: #1C4532; color: #68D391; }
.nav-item { padding: 10px 14px; border-radius: 8px; color: #718096; font-size: 0.9rem; cursor: pointer; margin-bottom: 4px; transition: background 0.2s; }
.nav-item:hover { background-color: #2D3748; color: #E2E8F0; }
.nav-active { background-color: #2D3748 !important; color: #E2E8F0 !important; font-weight: 600; }
.stTextArea textarea {
    background-color: #1A1D27 !important;
    border: 1px solid #2D3748 !important;
    border-radius: 10px !important;
    color: #E2E8F0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 14px !important;
}
.stTextArea textarea:focus { border-color: #4299E1 !important; box-shadow: 0 0 0 2px rgba(66,153,225,0.2) !important; }
.stButton > button {
    background: linear-gradient(135deg, #3182CE, #2B6CB0) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    padding: 10px 28px !important;
    letter-spacing: 0.3px !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }
div[data-testid="stMetricValue"] { color: #E2E8F0 !important; }
div[data-testid="stMetricLabel"] { color: #718096 !important; }
hr { border-color: #2D3748 !important; }

/* Streak badge */
.streak-badge {
    background: linear-gradient(135deg, #744210, #975A16);
    border: 1px solid #D69E2E;
    border-radius: 10px;
    padding: 10px 14px;
    text-align: center;
    margin: 12px 0;
}
.streak-number { font-size: 1.8rem; font-weight: 700; color: #ECC94B; font-family: 'DM Serif Display', serif; }
.streak-label  { font-size: 0.72rem; color: #D69E2E; letter-spacing: 1px; text-transform: uppercase; }

/* Mood selector */
.mood-row { display: flex; gap: 10px; margin: 10px 0 18px; }
.mic-btn {
    background: #1A1D27 !important;
    border: 1px solid #2D3748 !important;
    color: #718096 !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    padding: 8px 18px !important;
}
.mic-active {
    border-color: #E53E3E !important;
    color: #FC8181 !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ── Init DB ───────────────────────────────────────────────────────────
init_db()

# ── Load ML model ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading cognitive analysis model…")
def load_detector():
    return DistortionDetector()

detector = load_detector()

# ── Sidebar nav ───────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
        <div style='padding: 8px 0 20px'>
            <div class='brand-title'>Mind<span style='color:#4299E1'>Reframer</span></div>
            <div class='brand-sub'>CBT Cognitive Journal</div>
        </div>
        <hr>
    """, unsafe_allow_html=True)

    nav = st.radio(
        "Navigation",
        ["📝  Journal", "📊  Analytics", "📋  History"],
        label_visibility="collapsed"
    )

    # ── Streak counter ──
    streak = get_streak()
    fire   = "🔥" if streak >= 2 else "📅"
    st.markdown(f"""
        <div class='streak-badge'>
            <div class='streak-number'>{fire} {streak}</div>
            <div class='streak-label'>Day Streak</div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.75rem; color:#4A5568;'>⚙️ Runtime: {detector.device_info}</div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.75rem; color:#4A5568; margin-top:6px;'>🔒 All data stored locally</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# PAGE: JOURNAL
# ═══════════════════════════════════════════════════════
if "Journal" in nav:
    st.markdown("<div class='brand-title'>Today's Journal</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-sub' style='margin-bottom:24px;'>Write freely — your thoughts stay private on your device.</div>", unsafe_allow_html=True)

    # ── Mood tracker ──
    st.markdown("<div class='section-label'>How are you feeling right now?</div>", unsafe_allow_html=True)
    mood_labels = {1: "😞 Awful", 2: "😕 Bad", 3: "😐 Neutral", 4: "🙂 Good", 5: "😊 Great"}
    mood_rating = st.select_slider(
        "Mood",
        options=[1, 2, 3, 4, 5],
        value=3,
        format_func=lambda x: mood_labels[x],
        label_visibility="collapsed",
    )

    st.markdown("<div class='section-label' style='margin-top:16px;'>What's on your mind?</div>", unsafe_allow_html=True)

    # ── Speech-to-text via Web Speech API ──
    STT_HTML = """
    <div style="margin-bottom:8px;">
      <button id="micBtn" onclick="toggleMic()" style="
          background:#1A1D27; border:1px solid #2D3748; color:#718096;
          border-radius:8px; padding:7px 18px; font-size:0.85rem;
          cursor:pointer; font-family:'DM Sans',sans-serif;">
        🎙 Start Dictation
      </button>
      <span id="micStatus" style="font-size:0.78rem; color:#4A5568; margin-left:10px;"></span>
    </div>
    <script>
    let recognition = null;
    let isListening = false;

    function getTextArea() {
        // Streamlit renders textareas inside shadow-like iframes; walk up to parent
        const frames = window.parent.document.querySelectorAll('textarea');
        for (const ta of frames) {
            if (ta.placeholder && ta.placeholder.includes("Write your thoughts")) return ta;
        }
        return window.parent.document.querySelector('textarea');
    }

    function toggleMic() {
        const btn = document.getElementById('micBtn');
        const status = document.getElementById('micStatus');

        if (!('webkitSpeechRecognition' in window) && !('SpeechRecognition' in window)) {
            status.innerText = '⚠ Browser does not support speech recognition (use Chrome).';
            return;
        }

        if (isListening) {
            recognition.stop();
            return;
        }

        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        recognition = new SR();
        recognition.lang = 'en-US';
        recognition.continuous = true;
        recognition.interimResults = true;

        recognition.onstart = () => {
            isListening = true;
            btn.innerText = '⏹ Stop Dictation';
            btn.style.borderColor = '#E53E3E';
            btn.style.color = '#FC8181';
            status.innerText = '● Listening…';
        };

        function appendToTextArea(text) {
            const transcript = text.trim();
            if (!transcript) return;

            const ta = getTextArea();
            if (ta) {
                const existing = ta.value;
                const nextValue = existing + (existing && !existing.endsWith(' ') ? ' ' : '') + transcript;
                const nativeInputValueSetter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
                nativeInputValueSetter.call(ta, nextValue);
                ta.dispatchEvent(new Event('input', { bubbles: true }));
            }
        }

        recognition.onresult = (event) => {
            let finalTranscript = '';
            let interimTranscript = '';

            for (let i = event.resultIndex; i < event.results.length; i++) {
                const transcript = event.results[i][0].transcript;
                if (event.results[i].isFinal) {
                    finalTranscript += transcript;
                } else {
                    interimTranscript += transcript;
                }
            }

            if (interimTranscript.trim()) {
                status.innerText = '● Listening: ' + interimTranscript.trim();
            }

            const normalizedFinal = finalTranscript.trim();
            if (normalizedFinal) {
                appendToTextArea(normalizedFinal);
                status.innerText = '● Listening...';
            }
        };

        recognition.onerror = (e) => {
            status.innerText = '⚠ Error: ' + e.error;
            isListening = false;
            btn.innerText = '🎙 Start Dictation';
            btn.style.borderColor = '#2D3748';
            btn.style.color = '#718096';
        };

        recognition.onend = () => {
            isListening = false;
            btn.innerText = '🎙 Start Dictation';
            btn.style.borderColor = '#2D3748';
            btn.style.color = '#718096';
            status.innerText = '✓ Done';
        };

        recognition.start();
    }
    </script>
    """
    components.html(STT_HTML, height=52)

    user_entry = st.text_area(
        "Entry",
        placeholder="Write your thoughts here… e.g. 'I will never get this right. Everything always goes wrong for me.'",
        height=200,
        label_visibility="collapsed",
        key="journal_entry",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        analyze_btn = st.button("Analyze", type="primary", use_container_width=True)

    if analyze_btn and user_entry.strip():
        with st.spinner("Analyzing thought patterns…"):
            result = detector.analyze_text(user_entry)

        if result is None:
            st.warning("Please enter some text first.")
        else:
            if result["overall_distortion"]:
                st.markdown(f"""
                    <div class='distortion-card'>
                        <div class='distortion-label'>⚠ Cognitive Distortion Detected</div>
                        <div class='distortion-name'>{result['overall_distortion']}</div>
                        <span class='confidence-pill'>{result['overall_confidence']}% confidence</span>
                    </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                    <div class='reframe-card'>
                        <div class='reframe-label'>💬 Cognitive Reframe Challenge</div>
                        <div class='reframe-text'>{result['overall_reframe']}</div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='balanced-card'>
                        <div class='reframe-label' style='color:#63B3ED;'>✓ Balanced Thought Detected</div>
                        <div class='balanced-text'>{result['overall_reframe']}</div>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("<br><div class='section-label'>Sentence-Level Breakdown</div>", unsafe_allow_html=True)
            for row in result["sentence_results"]:
                if not row["sentence"].strip():
                    continue
                if row["distortion_detected"]:
                    flag_html = f"<span class='sentence-flag flag-distortion'>{row['distortion_detected']} · {row['confidence']}%</span>"
                else:
                    flag_html = "<span class='sentence-flag flag-balanced'>Balanced</span>"
                st.markdown(f"""
                    <div class='sentence-row'>
                        {row['sentence']} {flag_html}
                    </div>
                """, unsafe_allow_html=True)

            save_entry(
                raw_text=user_entry,
                sentence_results=result["sentence_results"],
                overall_distortion=result["overall_distortion"],
                overall_confidence=result["overall_confidence"],
                mood=mood_rating,
            )
            st.caption(f"✓ Entry saved locally. Mood: {mood_labels[mood_rating]}")

    elif analyze_btn:
        st.warning("Please write something before analyzing.")


# ═══════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ═══════════════════════════════════════════════════════
elif "Analytics" in nav:
    st.markdown("<div class='brand-title'>Analytics Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-sub' style='margin-bottom:24px;'>Trend insights from your last 30 days of journaling.</div>", unsafe_allow_html=True)

    entries   = get_all_entries(limit=200)
    freq      = get_distortion_frequency(days=30)
    daily     = get_daily_entry_counts(days=30)
    moods     = get_daily_mood_averages(days=30)

    total     = len(entries)
    distorted = sum(1 for e in entries if e["overall_distortion"])
    balanced  = total - distorted
    top_dist  = max(freq, key=freq.get) if freq else "—"

    # ── KPI metrics ──
    streak = get_streak()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Entries", total)
    m2.metric("Distortions Flagged", distorted)
    m3.metric("Balanced Entries", balanced)
    m4.metric("Top Pattern", top_dist)
    m5.metric("🔥 Streak", f"{streak}d")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Export CSV ──
    csv_bytes = export_entries_csv()
    st.download_button(
        label="⬇ Export Journal as CSV",
        data=csv_bytes,
        file_name="mindreframer_journal.csv",
        mime="text/csv",
        help="Downloads all your journal entries as a CSV file.",
    )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Charts row 1 ──
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='section-label'>Distortion Frequency</div>", unsafe_allow_html=True)
        st.image(chart_distortion_frequency(freq), use_column_width=True)
    with c2:
        st.markdown("<div class='section-label'>Distortion Breakdown</div>", unsafe_allow_html=True)
        st.image(chart_distortion_pie(freq), use_column_width=True)

    # ── Charts row 2 ──
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("<div class='section-label' style='margin-top:20px;'>Daily Activity</div>", unsafe_allow_html=True)
        st.image(chart_daily_activity(daily), use_column_width=True)
    with c4:
        st.markdown("<div class='section-label' style='margin-top:20px;'>Mood Trend</div>", unsafe_allow_html=True)
        st.image(chart_mood_trend(moods), use_column_width=True)

    # ── Danger zone ──
    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='section-label' style='color:#E53E3E;'>Danger Zone</div>", unsafe_allow_html=True)
    if st.button("🗑 Delete All My Data"):
        delete_all_data()
        st.success("All local data has been deleted.")
        st.rerun()


# ═══════════════════════════════════════════════════════
# PAGE: HISTORY
# ═══════════════════════════════════════════════════════
elif "History" in nav:
    st.markdown("<div class='brand-title'>Journal History</div>", unsafe_allow_html=True)
    st.markdown("<div class='brand-sub' style='margin-bottom:24px;'>Your last 50 entries — click any entry to expand the full sentence breakdown.</div>", unsafe_allow_html=True)

    entries = get_all_entries(limit=50)

    if not entries:
        st.markdown("""
            <div class='glass-card' style='text-align:center; color:#4A5568;'>
                No entries yet. Start journaling to see your history here.
            </div>
        """, unsafe_allow_html=True)
    else:
        mood_emoji = {1: "😞", 2: "😕", 3: "😐", 4: "🙂", 5: "😊"}

        for e in entries:
            distortion = e["overall_distortion"] or "Balanced"
            tag_class  = "history-tag-red" if e["overall_distortion"] else "history-tag-green"
            preview    = e["raw_text"][:120] + ("…" if len(e["raw_text"]) > 120 else "")
            mood_str   = f" · {mood_emoji.get(e.get('mood'), '')} {e['mood']}/5" if e.get("mood") else ""

            # Header (always visible)
            st.markdown(f"""
                <div class='history-row'>
                    <div class='history-ts'>🕐 {e['timestamp']}{mood_str}</div>
                    <div class='history-text'>{preview}</div>
                    <span class='history-tag {tag_class}'>{distortion}</span>
                </div>
            """, unsafe_allow_html=True)

            # Expandable sentence breakdown
            with st.expander("View sentence breakdown", expanded=False):
                sentences = get_sentence_results_for_entry(e["id"])
                if not sentences:
                    st.caption("No sentence data available for this entry.")
                else:
                    for s in sentences:
                        if not s["sentence"].strip():
                            continue
                        if s["distortion"]:
                            flag = f"<span class='sentence-flag flag-distortion'>{s['distortion']} · {s['confidence']}%</span>"
                            reframe_html = f"<div style='font-size:0.82rem; color:#68D391; margin-top:6px; font-style:italic;'>💬 {s['reframe_suggestion']}</div>"
                        else:
                            flag = "<span class='sentence-flag flag-balanced'>Balanced</span>"
                            reframe_html = ""
                        st.markdown(f"""
                            <div class='sentence-row'>
                                {s['sentence']} {flag}
                                {reframe_html}
                            </div>
                        """, unsafe_allow_html=True)
