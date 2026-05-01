from dotenv import load_dotenv
import streamlit as st
import json
import re
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Info Extractor", page_icon="🔍", layout="wide")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Instrument+Serif:ital@0;1&display=swap');

html, body, [class*="css"] { font-family: 'DM Mono', monospace; }

.stApp { background-color: #f8f7f4; }

/* ── Header ── */
.header { margin-bottom: 2rem; }
.header h1 {
    font-family: 'Instrument Serif', serif;
    font-size: 2.4rem;
    font-weight: 400;
    color: #1a1a1a;
    margin: 0;
    letter-spacing: -0.5px;
}
.header p {
    font-size: 0.7rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #999;
    margin-top: 4px;
}

/* ── Cards ── */
.result-card {
    background: #ffffff;
    border: 0.5px solid #e0ddd6;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 14px;
}
.card-label {
    font-size: 0.65rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #aaa;
    margin-bottom: 0.6rem;
    font-weight: 500;
}

/* ── Tags ── */
.tag-wrap { display: flex; flex-wrap: wrap; gap: 6px; }
.tag {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    padding: 3px 11px;
    border-radius: 20px;
    display: inline-block;
}
.tag-teal   { background:#E1F5EE; color:#0F6E56; }
.tag-blue   { background:#E6F1FB; color:#185FA5; }
.tag-amber  { background:#FAEEDA; color:#854F0B; }
.tag-coral  { background:#FAECE7; color:#993C1D; }
.tag-purple { background:#EEEDFE; color:#534AB7; }
.tag-green  { background:#EAF3DE; color:#3B6D11; }
.tag-gray   { background:#F1EFE8; color:#5F5E5A; }

/* ── Summary text ── */
.summary-text {
    font-family: 'Instrument Serif', serif;
    font-size: 1rem;
    font-style: italic;
    line-height: 1.8;
    color: #2a2a2a;
}

/* ── Key points list ── */
.kp-item {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    font-size: 0.82rem;
    line-height: 1.65;
    color: #2a2a2a;
    margin-bottom: 6px;
}
.kp-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: #1D9E75;
    flex-shrink: 0;
    margin-top: 6px;
}

/* ── Entity sub-label ── */
.entity-sublabel {
    font-size: 0.6rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #bbb;
    margin: 10px 0 5px;
}

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 3rem 1rem;
    color: #bbb;
    font-size: 0.8rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

/* ── Input area tweaks ── */
.stTextArea textarea {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.85rem !important;
    background: #ffffff !important;
    border: 0.5px solid #ddd !important;
    border-radius: 10px !important;
    color: #1a1a1a !important;
}
.stTextArea textarea:focus {
    border-color: #aaa !important;
    box-shadow: none !important;
}
.stButton > button {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    background: #1a1a1a !important;
    color: #f8f7f4 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.55rem 1.6rem !important;
    transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.75 !important; }

/* hide streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stToolbar"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ── Model & prompt ────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small")

@st.cache_resource
def get_prompt():
    return ChatPromptTemplate.from_messages([
        ("system", "You are an expert information extractor."),
        ("human", """
Analyze the paragraph carefully and extract structured information.

Paragraph:
{paragraph}

Return output in this JSON format:

{{
  "key_points": [],
  "important_facts": [],
  "entities": {{
    "people": [],
    "places": [],
    "organizations": []
  }},
  "dates": [],
  "numbers": [],
  "summary": ""
}}

Rules:
- Do not add extra text
- Be concise and accurate
- If something is missing, return empty list
""")
    ])

model  = get_model()
prompt = get_prompt()

# ── Helper: parse JSON from response ─────────────────────────────────────────
def parse_response(text: str) -> dict:
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    return json.loads(text)

# ── Helper: render tags ───────────────────────────────────────────────────────
def tags_html(items, cls):
    if not items:
        return "<span style='font-size:0.75rem;color:#ccc;font-style:italic;'>—</span>"
    return "<div class='tag-wrap'>" + "".join(f"<span class='tag {cls}'>{i}</span>" for i in items) + "</div>"

# ── Layout ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header">
  <h1>Information Extractor</h1>
  <p>Powered by mistral-small · langchain</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1, 1.1], gap="large")

# ── LEFT: Input ───────────────────────────────────────────────────────────────
with left:
    st.markdown("<p class='card-label'>Input paragraph</p>", unsafe_allow_html=True)
    paragraph = st.text_area(
        label="paragraph",
        label_visibility="collapsed",
        placeholder="Paste your paragraph here…",
        height=220,
    )
    _, btn_col = st.columns([3, 1])
    with btn_col:
        extract = st.button("Extract →", use_container_width=True)

# ── RIGHT: Results ────────────────────────────────────────────────────────────
with right:
    if extract and paragraph.strip():
        with st.spinner("Analyzing…"):
            final_prompt = prompt.invoke({"paragraph": paragraph})
            response = model.invoke(final_prompt)
            try:
                data = parse_response(response.content)
            except Exception:
                st.error("Could not parse the model response. Please try again.")
                st.stop()

        # Summary
        summary = data.get("summary", "")
        st.markdown(f"""
        <div class="result-card">
          <div class="card-label">Summary</div>
          <div class="summary-text">{summary or "—"}</div>
        </div>""", unsafe_allow_html=True)

        # Key points
        kps = data.get("key_points", [])
        kp_html = "".join(f"<div class='kp-item'><div class='kp-dot'></div><span>{p}</span></div>" for p in kps) if kps else "<span style='font-size:0.75rem;color:#ccc;font-style:italic;'>—</span>"
        st.markdown(f"""
        <div class="result-card">
          <div class="card-label">Key points</div>
          {kp_html}
        </div>""", unsafe_allow_html=True)

        # Two columns: Facts | Entities
        c1, c2 = st.columns(2)
        with c1:
            facts = data.get("important_facts", [])
            st.markdown(f"""
            <div class="result-card" style="height:100%">
              <div class="card-label">Important facts</div>
              {tags_html(facts, 'tag-amber')}
            </div>""", unsafe_allow_html=True)

        with c2:
            ents = data.get("entities", {})
            people = ents.get("people", [])
            places = ents.get("places", [])
            orgs   = ents.get("organizations", [])
            st.markdown(f"""
            <div class="result-card" style="height:100%">
              <div class="card-label">Entities</div>
              <div class="entity-sublabel">People</div>
              {tags_html(people, 'tag-purple')}
              <div class="entity-sublabel">Places</div>
              {tags_html(places, 'tag-blue')}
              <div class="entity-sublabel">Organizations</div>
              {tags_html(orgs, 'tag-coral')}
            </div>""", unsafe_allow_html=True)

        # Two columns: Dates | Numbers
        c3, c4 = st.columns(2)
        with c3:
            dates = data.get("dates", [])
            st.markdown(f"""
            <div class="result-card">
              <div class="card-label">Dates</div>
              {tags_html(dates, 'tag-teal')}
            </div>""", unsafe_allow_html=True)

        with c4:
            numbers = data.get("numbers", [])
            st.markdown(f"""
            <div class="result-card">
              <div class="card-label">Numbers</div>
              {tags_html(numbers, 'tag-green')}
            </div>""", unsafe_allow_html=True)

    elif extract and not paragraph.strip():
        st.warning("Please enter a paragraph first.")

    else:
        st.markdown("""
        <div class="empty-state">
          🔍<br><br>Paste a paragraph on the left<br>and click Extract to begin
        </div>""", unsafe_allow_html=True)