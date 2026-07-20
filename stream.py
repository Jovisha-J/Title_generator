import streamlit as st
import requests
import json
import time

# ---- Configuration ----
API_KEY = st.secrets["GEMINI_API_KEY"]
MODEL = "gemini-3.5-flash"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={API_KEY}"

TITLES_SYSTEM_PROMPT = """You generate title suggestions for a PhD research support company. Given a keyword, a domain, and a document type, return exactly 5 candidate titles suited specifically to that document type.

How to adapt to each document type:
- "Research Paper / Journal Article": focused, publishable-scope titles (10-18 words), suited to a single study. The 5 titles should explore different natural angles on the topic, but do NOT force a specific named research method (like "case study" or "comparative study") into every title — only use such phrasing if it would genuinely and naturally fit that specific title.
- "Literature Review / Survey": ALL 5 titles must read as a review/survey of existing work, e.g. "A Review of...", "A Survey of...", "A Systematic Analysis of..." — each covering a different sub-angle of the topic.

General rules:
- Titles must be specific, academically phrased, and directly relevant to the keyword and domain.
- No clickbait, formal academic register throughout.
- Respond ONLY with a raw JSON array of exactly 5 objects, no markdown fences, no preamble. Each object has exactly one key: "title" (string)."""


def call_gemini_raw(payload):
    response = None
    last_error = None
    for attempt in range(3):
        try:
            response = requests.post(URL, json=payload, timeout=45)
            break
        except requests.exceptions.RequestException as e:
            last_error = e
            time.sleep(1)
    if response is None:
        raise Exception(f"Network connection failed after 3 attempts: {last_error}")
    if response.status_code != 200:
        raise Exception(f"API error {response.status_code}: {response.text}")
    return response.json()


def generate_titles(keyword, domain, doc_type):
    domain_label = domain if domain else "a suitable academic field"
    user_prompt = f"Keyword: {keyword}\nDomain: {domain_label}\nDocument type: {doc_type}"
    payload = {
        "systemInstruction": {"parts": [{"text": TITLES_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "maxOutputTokens": 4096,
            "thinkingConfig": {"thinkingBudget": 0}
        }
    }
    data = call_gemini_raw(payload)
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def generate_abstract(title, keyword, domain, doc_type):
    domain_label = domain if domain else "a suitable academic field"
    base_prompt = f"""You are drafting an abstract for the following proposed (not yet written) {doc_type.lower()}:

Title: "{title}"
Keyword: {keyword}
Domain: {domain_label}
Document type: {doc_type}

Write ONE abstract (180-250 words, formal academic register, adjusted in depth/scope to match a {doc_type.lower()}). Structure: briefly state the problem/gap, the proposed approach/methodology, and the expected contribution/significance.

Rules:
- Do not quote, copy, or closely paraphrase sentences from any real source. Every sentence must be written in your own original words.
- Do not fabricate citations or invent paper titles/authors inside the abstract text itself.
- Do not repeat the proposed title verbatim inside the abstract.
- Output ONLY the abstract text itself. No headers, no markdown, no preamble like "Here is the abstract:"."""

    grounded_prompt = base_prompt.replace(
        "Write ONE abstract",
        "First, consider recent real research (roughly the last 3-5 years) relevant to this topic, grounded in what recent real research has and hasn't addressed. Then write ONE abstract"
    )

    try:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": grounded_prompt}]}],
            "tools": [{"google_search": {}}],
            "generationConfig": {
                "maxOutputTokens": 4096,
                "thinkingConfig": {"thinkingBudget": 512}
            }
        }
        data = call_gemini_raw(payload)
        candidate = data["candidates"][0]
        parts = candidate.get("content", {}).get("parts", [])
        abstract_text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
        if not abstract_text:
            raise Exception("Empty grounded response")

        grounding_chunks = candidate.get("groundingMetadata", {}).get("groundingChunks", [])
        sources = []
        for chunk in grounding_chunks:
            web = chunk.get("web")
            if web:
                sources.append({"title": web.get("title") or web.get("uri"), "uri": web.get("uri")})

        return abstract_text, sources, True

    except Exception as grounded_error:
        try:
            payload = {
                "contents": [{"role": "user", "parts": [{"text": base_prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "maxOutputTokens": 2048,
                    "thinkingConfig": {"thinkingBudget": 0}
                },
                "systemInstruction": {
                    "parts": [{"text": 'Respond ONLY with raw JSON: {"abstract": "..."}'}]
                }
            }
            data = call_gemini_raw(payload)
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            result = json.loads(text)
            return result.get("abstract", ""), [], False
        except Exception as fallback_error:
            raise Exception(
                f"Grounded attempt failed: {grounded_error}\nFallback attempt also failed: {fallback_error}"
            )


# ---- Page setup ----
st.set_page_config(page_title="Research Title Generator", page_icon="📚")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --ink: #12213E;
    --paper: #FAF7F0;
    --brass: #B8934A;
    --brass-dark: #8E6F35;
    --slate: #5C6B7A;
    --rule: #E8E2D4;
}

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Main title */
h1 {
    font-family: 'Source Serif 4', serif !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
    border-bottom: 2px solid var(--ink);
    padding-bottom: 18px;
    margin-bottom: 24px !important;
}

/* Subheaders */
h3 {
    font-family: 'Source Serif 4', serif !important;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-size: 16px !important;
    border-bottom: 1px solid var(--ink);
    padding-bottom: 8px;
    color: var(--ink) !important;
}

/* Caption text (metadata line) */
[data-testid="stCaptionContainer"] {
    font-family: 'Source Serif 4', serif;
    font-style: italic;
    color: var(--slate) !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] label {
    font-size: 12px !important;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: var(--slate) !important;
    font-weight: 600 !important;
}

/* Text inputs and selects */
input[type="text"], [data-baseweb="select"] > div {
    border: 1px solid #cfc9b8 !important;
    border-radius: 2px !important;
    background: var(--paper) !important;
}

/* Title/entry cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--rule) !important;
    border-radius: 2px !important;
    background: #fff !important;
}

/* Buttons: primary (Generate titles) */
button[kind="primary"] {
    background-color: var(--ink) !important;
    border: none !important;
    border-radius: 2px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px;
}
button[kind="primary"]:hover {
    background-color: #1c3358 !important;
}

/* Buttons: secondary (Select this title, Back, Start over) */
button[kind="secondary"] {
    border: 1px solid var(--rule) !important;
    border-radius: 2px !important;
    color: var(--ink) !important;
}
button[kind="secondary"]:hover {
    border-color: var(--brass) !important;
    color: var(--brass-dark) !important;
}

/* Title text inside each entry card */
[data-testid="stMarkdownContainer"] p {
    font-family: 'Source Serif 4', serif;
    font-size: 16px;
    line-height: 1.5;
}

/* Abstract body text */
[data-testid="stMarkdownContainer"] em {
    color: var(--ink);
}
</style>
""", unsafe_allow_html=True)

if "step" not in st.session_state:
    st.session_state["step"] = 1

st.markdown(
    "<p style='font-family: IBM Plex Sans, sans-serif; font-size: 11px; "
    "letter-spacing: 2px; text-transform: uppercase; color: #8E6F35; "
    "font-weight: 600; margin-bottom: 4px;'>PhD &amp; Research Support</p>",
    unsafe_allow_html=True
)
st.title("Research Title Generator")

def render_footer():
    st.markdown(
        "<div style='margin-top: 48px; padding-top: 16px; border-top: 1px solid #E8E2D4; "
        "font-family: IBM Plex Sans, sans-serif; font-size: 12px; color: #5C6B7A;'>"
        "PhD &amp; Research Support — Research Title Generator</div>",
        unsafe_allow_html=True
    )

# ============================================================
# STEP 1: Input form only
# ============================================================
if st.session_state["step"] == 1:
    st.caption("Tell us what you're working on, and we'll draft candidate titles for it")

    doc_type = st.selectbox(
        "What are you writing?",
        ["Research Paper / Journal Article", "Literature Review / Survey"],
        help=(
            "Research Paper / Journal Article: a focused study meant for publication.\n\n"
            "Literature Review / Survey: summarizes and analyzes existing research, "
            "rather than proposing new experiments."
        )
    )

    keyword = st.text_input("Keyword or research area", placeholder="e.g. deep learning in healthcare")

    domain = st.selectbox(
        "Domain",
        ["Any / not sure", "Computer Science", "Management & Business",
         "Engineering", "Medicine & Health Sciences", "Education",
         "Social Sciences", "Economics & Finance", "Environmental Science",
         "Law", "Psychology"]
    )

    if st.button("Generate titles", type="primary"):
        if not keyword.strip():
            st.error("Enter a keyword to generate titles.")
        else:
            domain_value = "" if domain == "Any / not sure" else domain
            with st.spinner("Generating titles..."):
                try:
                    titles = generate_titles(keyword, domain_value, doc_type)
                    st.session_state["titles"] = titles
                    st.session_state["meta"] = f"{keyword} · {domain} · {doc_type}"
                    st.session_state["keyword"] = keyword
                    st.session_state["domain_value"] = domain_value
                    st.session_state["doc_type"] = doc_type
                    st.session_state["step"] = 2
                    st.rerun()
                except Exception as e:
                    st.error("Could not generate titles right now.")
                    with st.expander("Show technical details"):
                        st.text(str(e))

# ============================================================
# STEP 2: Show only the 5 titles, pick one
# ============================================================
elif st.session_state["step"] == 2:
    if "titles" not in st.session_state:
        st.session_state["step"] = 1
        st.rerun()

    st.caption(st.session_state["meta"])
    st.subheader("Suggested titles")
    st.write("Select a title to generate its abstract.")

    for i, item in enumerate(st.session_state["titles"], start=1):
        with st.container(border=True):
            st.markdown(
                f"<span style='font-family: Source Serif 4, serif; color: #8E6F35; "
                f"font-weight: 600;'>{i:02d}.</span> {item.get('title', '')}",
                unsafe_allow_html=True
            )
            if st.button("Select this title", key=f"select_{i}"):
                st.session_state["selected_title"] = item.get("title", "")
                st.session_state["step"] = 3
                st.rerun()

    st.divider()
    if st.button("← Start over"):
        for key in ["titles", "meta", "keyword", "domain_value", "doc_type"]:
            st.session_state.pop(key, None)
        st.session_state["step"] = 1
        st.rerun()

# ============================================================
# STEP 3: Show only the abstract for the selected title
# ============================================================
elif st.session_state["step"] == 3:
    if "selected_title" not in st.session_state:
        st.session_state["step"] = 2 if "titles" in st.session_state else 1
        st.rerun()

    if "abstract" not in st.session_state:
        with st.spinner("Drafting abstract..."):
            try:
                abstract, sources, was_grounded = generate_abstract(
                    st.session_state["selected_title"],
                    st.session_state["keyword"],
                    st.session_state["domain_value"],
                    st.session_state["doc_type"]
                )
                st.session_state["abstract"] = abstract
                st.session_state["abstract_sources"] = sources
                st.session_state["abstract_grounded"] = was_grounded
            except Exception as e:
                st.error("Could not generate an abstract right now.")
                with st.expander("Show technical details"):
                    st.text(str(e))

    if "abstract" in st.session_state:
        st.subheader("Abstract")
        st.markdown(f"*{st.session_state['selected_title']}*")
        st.write(st.session_state["abstract"])

        sources = st.session_state.get("abstract_sources", [])
        was_grounded = st.session_state.get("abstract_grounded", False)
        if was_grounded and sources:
            st.markdown("**Sources consulted:**")
            for s in sources:
                st.markdown(f"- [{s['title']}]({s['uri']})")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Back to titles"):
            st.session_state.pop("abstract", None)
            st.session_state.pop("abstract_sources", None)
            st.session_state.pop("abstract_grounded", None)
            st.session_state.pop("selected_title", None)
            st.session_state["step"] = 2
            st.rerun()
    with col2:
        if st.button("Start over"):
            for key in ["titles", "meta", "keyword", "domain_value", "doc_type",
                        "selected_title", "abstract", "abstract_sources", "abstract_grounded"]:
                st.session_state.pop(key, None)
            st.session_state["step"] = 1
            st.rerun()

render_footer()