import csv
import re
from collections import Counter
from html import escape
from io import BytesIO, StringIO

import google.generativeai as genai
import streamlit as st

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "this", "to", "was", "were", "will", "with", "you", "your",
    "into", "using", "can", "also", "more", "most", "than", "then", "they",
}


def count_words(value):
    return len(re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", value, flags=re.UNICODE))


def count_letters(value):
    return sum(1 for char in value if char.isalpha())


def reading_seconds(words):
    return round((words / 200) * 60) if words else 0


def format_reading_time(seconds):
    if seconds <= 0:
        return "0 sec"
    if seconds < 60:
        return f"{seconds} sec"
    minutes = seconds // 60
    remaining_seconds = seconds % 60
    if remaining_seconds == 0:
        return f"{minutes} min"
    return f"{minutes} min {remaining_seconds} sec"


def extract_keywords(value, limit=6):
    words = re.findall(r"[^\W\d_]{4,}", value.lower(), flags=re.UNICODE)
    filtered_words = [word for word in words if word not in STOPWORDS]
    return [word for word, _ in Counter(filtered_words).most_common(limit)]


def strip_rtf(value):
    value = re.sub(r"{\\\*?\\[^{}]+}|[{}]", " ", value)
    value = re.sub(r"\\'[0-9a-fA-F]{2}", " ", value)
    value = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def read_csv_text(raw_text):
    output = []
    reader = csv.reader(StringIO(raw_text))
    for row in reader:
        output.append(" ".join(cell for cell in row if cell.strip()))
    return "\n".join(output)


def read_uploaded_file(uploaded_file):
    if uploaded_file is None:
        return ""

    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if filename.endswith((".txt", ".md")):
        return file_bytes.decode("utf-8", errors="ignore")

    if filename.endswith(".csv"):
        raw_text = file_bytes.decode("utf-8", errors="ignore")
        return read_csv_text(raw_text)

    if filename.endswith(".rtf"):
        raw_text = file_bytes.decode("utf-8", errors="ignore")
        return strip_rtf(raw_text)

    if filename.endswith(".pdf"):
        if PdfReader is None:
            st.error("PDF upload needs pypdf. Run: pip install -r requirements.txt")
            return ""
        reader = PdfReader(BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()

    if filename.endswith(".docx"):
        if Document is None:
            st.error("DOCX upload needs python-docx. Run: pip install -r requirements.txt")
            return ""
        document = Document(BytesIO(file_bytes))
        paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        return "\n".join(paragraphs)

    st.error("Unsupported file type. Try TXT, PDF, DOCX, MD, CSV, or RTF.")
    return ""


def build_docx(summary_text):
    if Document is None:
        return None

    document = Document()
    document.add_heading("Gemini Summary", level=1)
    for block in summary_text.split("\n"):
        clean_block = block.strip()
        if clean_block:
            document.add_paragraph(clean_block)

    buffer = BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def build_summary_prompt(text, length, style):
    length_rules = {
        "Short": "Write a very concise summary in 3 to 5 sentences.",
        "Medium": "Write a balanced summary covering the main ideas clearly.",
        "Detailed": "Write a detailed summary with important context and supporting points.",
    }
    style_rules = {
        "Bullet Points": "Format the summary as clear bullet points.",
        "Paragraph": "Format the summary as polished paragraphs.",
        "Key Takeaways": "Format the summary as short key takeaways.",
        "Executive Summary": "Format it like a professional executive summary.",
        "Study Notes": "Format it as easy-to-revise study notes.",
    }
    return f"""
Summarize the text below.

Length requirement: {length_rules[length]}
Style requirement: {style_rules[style]}
Keep the summary accurate, clear, and faithful to the original text.

Text:
{text}
"""


def build_insights_prompt(summary_text):
    return f"""
Analyze this summary and return only these labels with concise answers:

Main Topic:
Keywords:
Sentiment:

Summary:
{summary_text}
"""


def friendly_error_message(error):
    error_text = str(error).lower()
    if "429" in error_text or "quota" in error_text or "rate" in error_text:
        return "Gemini daily limit reached for now. Your summary is saved above, but AI insights cannot be generated until the quota resets."
    if "api key" in error_text or "permission" in error_text or "unauthorized" in error_text:
        return "Please check your Gemini API key and try again."
    return "Something went wrong while contacting Gemini. Please try again after a moment."


def show_analytics(data):
    if not data:
        return

    st.markdown("### Analytics")
    st.markdown(
        f"""
        <div class="analytics-grid">
            <div class="stat-card stat-purple">
                <span>Original Words</span>
                <strong>{data["word_count"]}</strong>
            </div>
            <div class="stat-card stat-blue">
                <span>Summary Words</span>
                <strong>{data["summary_word_count"]}</strong>
            </div>
            <div class="stat-card stat-pink">
                <span>Compression</span>
                <strong>{data["compression"]}%</strong>
            </div>
            <div class="stat-card stat-green">
                <span>Time Saved</span>
                <strong>{format_reading_time(data["time_saved_seconds"])}</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(min(max(data["compression"], 0), 100) / 100)


st.set_page_config(
    page_title="Gemini Summarizer",
    page_icon="G",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "summary_data" not in st.session_state:
    st.session_state.summary_data = None

with st.sidebar:
    appearance = st.selectbox("Appearance", ["Light", "Dark"])

dark_mode = appearance == "Dark"
theme = {
    "bg": "#0f172a" if dark_mode else "#fff7fb",
    "bg_2": "#111c35" if dark_mode else "#f1f7ff",
    "bg_3": "#0b2f2d" if dark_mode else "#f5fff9",
    "ink": "#f8fafc" if dark_mode else "#172033",
    "muted": "#dbeafe" if dark_mode else "#657084",
    "field_text": "#f8fafc" if dark_mode else "#172033",
    "upload_text": "#f8fafc" if dark_mode else "#172033",
    "upload_muted": "#cbd5e1" if dark_mode else "#526176",
    "upload_icon": "#f8fafc" if dark_mode else "#334155",
    "glass": "rgba(30, 41, 59, 0.84)" if dark_mode else "rgba(255, 255, 255, 0.52)",
    "glass_hero": "rgba(30, 41, 59, 0.9)" if dark_mode else "rgba(255, 255, 255, 0.64)",
    "input_bg": "rgba(15, 23, 42, 0.94)" if dark_mode else "rgba(255, 255, 255, 0.78)",
    "metric_bg": "rgba(30, 41, 59, 0.92)" if dark_mode else "rgba(255, 255, 255, 0.62)",
    "sidebar_bg": "rgba(15, 23, 42, 0.82)" if dark_mode else "rgba(255, 255, 255, 0.28)",
    "line": "rgba(255, 255, 255, 0.24)" if dark_mode else "rgba(255, 255, 255, 0.58)",
}
st.markdown(
    f"""
    <style>
        :root {{
            --ink: {theme["ink"]};
            --muted: {theme["muted"]};
            --field-text: {theme["field_text"]};
            --upload-text: {theme["upload_text"]};
            --upload-muted: {theme["upload_muted"]};
            --upload-icon: {theme["upload_icon"]};
            --line: {theme["line"]};
            --glass: {theme["glass"]};
            --glass-hero: {theme["glass_hero"]};
            --input-bg: {theme["input_bg"]};
            --metric-bg: {theme["metric_bg"]};
            --accent: #18c8d4;
            --accent-2: #70e1d8;
            --accent-3: #ff9f8f;
            --accent-4: #84c7ff;
        }}

        .stApp {{
            background:
                radial-gradient(circle at 18% 18%, rgba(24, 200, 212, 0.24), transparent 34rem),
                radial-gradient(circle at 86% 76%, rgba(255, 159, 143, 0.32), transparent 34rem),
                linear-gradient(135deg, {theme["bg"]} 0%, {theme["bg_2"]} 48%, {theme["bg_3"]} 100%);
            color: var(--ink);
        }}

        .stApp::before,
        .stApp::after {{
            content: "";
            position: fixed;
            width: 34rem;
            height: 34rem;
            border-radius: 999px;
            pointer-events: none;
            z-index: 0;
            filter: blur(28px);
            opacity: 0.5;
            animation: floatGlow 13s ease-in-out infinite alternate;
        }}

        .stApp::before {{
            top: -9rem;
            left: -7rem;
            background: radial-gradient(circle, rgba(112, 225, 216, 0.74), rgba(132, 199, 255, 0.18), transparent 68%);
        }}

        .stApp::after {{
            right: -8rem;
            bottom: -10rem;
            background: radial-gradient(circle, rgba(255, 159, 143, 0.62), rgba(24, 200, 212, 0.18), transparent 70%);
            animation-delay: -4s;
        }}

        @keyframes floatGlow {{
            from {{ transform: translate3d(0, 0, 0) scale(1); }}
            to {{ transform: translate3d(3rem, 2rem, 0) scale(1.12); }}
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        [data-testid="stSidebar"] {{
            background:
                linear-gradient(180deg, {theme["sidebar_bg"]}, rgba(255, 255, 255, 0.12)),
                radial-gradient(circle at top left, rgba(24, 200, 212, 0.22), transparent 18rem),
                radial-gradient(circle at bottom right, rgba(255, 159, 143, 0.22), transparent 18rem);
            border-right: 1px solid var(--line);
            backdrop-filter: blur(22px);
            -webkit-backdrop-filter: blur(22px);
            box-shadow: 18px 0 55px rgba(24, 200, 212, 0.08);
        }}

        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 2rem;
        }}

        [data-testid="stSidebar"] h3 {{
            color: var(--ink);
            padding: 0.75rem 0.9rem;
            margin-top: 0.7rem;
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid var(--line);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
        }}

        [data-testid="stSidebar"] .stAlert {{
            background: rgba(24, 200, 212, 0.14);
            border: 1px solid rgba(24, 200, 212, 0.24);
        }}

        .block-container {{
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
            position: relative;
            z-index: 1;
        }}

        .hero {{
            border: 1px solid var(--line);
            border-radius: 8px;
            background:
                linear-gradient(135deg, var(--glass-hero), var(--glass)),
                radial-gradient(circle at 16% 20%, rgba(24, 200, 212, 0.28), transparent 26rem),
                radial-gradient(circle at 88% 78%, rgba(255, 159, 143, 0.2), transparent 24rem);
            box-shadow: 0 30px 90px rgba(24, 200, 212, 0.16);
            backdrop-filter: blur(24px);
            -webkit-backdrop-filter: blur(24px);
            padding: 2.25rem;
            margin-bottom: 1.25rem;
        }}

        .eyebrow {{
            color: var(--accent);
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0;
            text-transform: uppercase;
            margin-bottom: 0.5rem;
            text-shadow: 0 0 22px rgba(24, 200, 212, 0.38);
        }}

        .hero h1 {{
            color: var(--ink);
            font-size: clamp(2rem, 4vw, 4rem);
            line-height: 1.02;
            margin: 0;
            background: linear-gradient(90deg, var(--ink), var(--accent), var(--accent-3));
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }}

        .hero p,
        .hint,
        p,
        label,
        span {{
            color: var(--muted);
        }}

        h1, h2, h3, h4, h5, h6,
        .section-title,
        [data-testid="stMarkdownContainer"] strong {{
            color: var(--ink);
        }}

        .hero p {{
            font-size: 1.05rem;
            line-height: 1.7;
            max-width: 760px;
            margin: 1rem 0 0;
        }}

        .section-title {{
            color: var(--ink);
            font-size: 1.1rem;
            font-weight: 800;
            margin: 0 0 0.8rem;
        }}

        .summary-box {{
            border: 1px solid var(--line);
            border-left: 4px solid var(--accent-2);
            border-radius: 8px;
            background:
                linear-gradient(135deg, var(--glass), rgba(255, 255, 255, 0.18)),
                radial-gradient(circle at top right, rgba(112, 225, 216, 0.14), transparent 16rem);
            padding: 1.15rem 1.25rem;
            color: var(--ink);
            line-height: 1.7;
            box-shadow: 0 18px 50px rgba(24, 200, 212, 0.1), inset 0 0 0 1px rgba(255, 255, 255, 0.12);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
        }}

        .analytics-grid,
        .compare-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin: 0.7rem 0 1.1rem;
        }}

        .compare-grid {{
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }}

        .before-after-board {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 1rem;
            margin: 0.7rem 0 1.1rem;
        }}

        .compare-group {{
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            background:
                linear-gradient(145deg, var(--metric-bg), rgba(255, 255, 255, 0.16)),
                radial-gradient(circle at top right, rgba(24, 200, 212, 0.14), transparent 16rem);
            box-shadow: 0 20px 55px rgba(24, 200, 212, 0.1);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
        }}

        .compare-group h4 {{
            margin: 0 0 0.85rem;
            color: var(--ink);
            font-size: 1.05rem;
        }}

        .compare-group .compare-grid {{
            grid-template-columns: 1fr;
            margin: 0;
        }}

        .stat-card,
        .compare-card {{
            position: relative;
            overflow: hidden;
            border-radius: 8px;
            border: 1px solid var(--line);
            padding: 1rem;
            min-height: 6rem;
            background:
                linear-gradient(145deg, var(--metric-bg), rgba(255, 255, 255, 0.18)),
                radial-gradient(circle at top right, rgba(255, 255, 255, 0.28), transparent 12rem);
            box-shadow: 0 20px 55px rgba(24, 200, 212, 0.1);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
        }}

        .stat-card:hover,
        .compare-card:hover {{
            transform: translateY(-3px);
            border-color: rgba(24, 200, 212, 0.44);
            box-shadow: 0 26px 70px rgba(24, 200, 212, 0.18);
        }}

        .stat-card::before,
        .compare-card::before {{
            content: "";
            position: absolute;
            inset: 0 auto 0 0;
            width: 0.35rem;
            background: linear-gradient(180deg, var(--accent), var(--accent-2), var(--accent-3));
        }}

        .stat-card span,
        .compare-card span {{
            display: block;
            color: var(--muted);
            font-size: 0.88rem;
            margin-bottom: 0.55rem;
        }}

        .stat-card strong,
        .compare-card strong {{
            display: block;
            color: var(--ink);
            font-size: 1.85rem;
            line-height: 1.05;
        }}

        .stat-purple {{
            background: linear-gradient(135deg, rgba(24, 200, 212, 0.18), var(--metric-bg));
        }}

        .stat-blue {{
            background: linear-gradient(135deg, rgba(132, 199, 255, 0.2), var(--metric-bg));
        }}

        .stat-pink {{
            background: linear-gradient(135deg, rgba(255, 159, 143, 0.22), var(--metric-bg));
        }}

        .stat-green {{
            background: linear-gradient(135deg, rgba(112, 225, 216, 0.22), var(--metric-bg));
        }}

        .tag {{
            display: inline-block;
            margin: 0 0.4rem 0.4rem 0;
            padding: 0.35rem 0.65rem;
            border-radius: 999px;
            background: rgba(24, 200, 212, 0.16);
            color: var(--ink);
            font-size: 0.86rem;
            border: 1px solid rgba(24, 200, 212, 0.28);
            box-shadow: 0 10px 26px rgba(24, 200, 212, 0.08);
        }}

        .hint {{
            font-size: 0.9rem;
            margin-top: 0.65rem;
        }}

        .stTextArea textarea,
        .stTextInput input,
        [data-testid="stFileUploader"] section {{
            border-radius: 8px;
            border-color: var(--line);
            background: var(--input-bg);
            color: var(--field-text);
            box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.08);
        }}

        .stTextArea textarea::placeholder,
        .stTextInput input::placeholder {{
            color: var(--muted);
        }}

           /* Theme-aware uploader text, file name, and icons. */
        [data-testid="stFileUploader"] section [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid="stFileUploader"] section [data-testid="stFileUploaderDropzoneInstructions"] *,
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * {{
            color: var(--upload-text) !important;
            opacity: 1 !important;
        }}

        [data-testid="stFileUploader"] section [data-testid="stFileUploaderDropzoneInstructions"] small,
        [data-testid="stFileUploader"] section [data-testid="stFileUploaderDropzoneInstructions"] [data-testid="stCaptionContainer"],
        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] small {{
            color: var(--upload-muted) !important;
        }}

        [data-testid="stFileUploader"] section svg,
        [data-testid="stFileUploader"] section svg * {{
            color: var(--upload-icon) !important;
            stroke: var(--upload-icon) !important;
        }}

        /* Preserve the white label/icon on the gradient upload and remove buttons. */
        [data-testid="stFileUploader"] button,
        [data-testid="stFileUploader"] button * {{
            color: #ffffff !important;
        }}

        [data-testid="stFileUploader"] button svg * {{
            stroke: #ffffff !important;
        }}

        .stSelectbox div[data-baseweb="select"] > div {{
            background: var(--input-bg);
            color: var(--field-text);
            border-color: var(--line);
        }}

        .stButton > button,
        .stDownloadButton > button,
        .stLinkButton > a,
        [data-testid="stFileUploader"] button {{
            width: 100%;
            min-height: 3rem;
            border: 0;
            border-radius: 8px;
            color: #ffffff !important;
            font-weight: 800;
            background: linear-gradient(90deg, #11b7cf, #18c8d4, #ff9f8f);
            box-shadow: 0 16px 34px rgba(24, 200, 212, 0.24);
            transition: transform 180ms ease, box-shadow 180ms ease, filter 180ms ease;
        }}

        .stButton > button *,
        .stDownloadButton > button *,
        .stLinkButton > a *,
        [data-testid="stFileUploader"] button * {{
            color: #ffffff !important;
            font-weight: 800 !important;
        }}

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        .stLinkButton > a:hover,
        [data-testid="stFileUploader"] button:hover {{
            color: #ffffff;
            border: 0;
            filter: brightness(1.06);
            transform: translateY(-2px);
            box-shadow:
                0 18px 38px rgba(24, 200, 212, 0.32),
                0 0 34px rgba(112, 225, 216, 0.28),
                0 0 52px rgba(255, 159, 143, 0.18);
        }}

        [data-testid="stMetric"] {{
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 0.8rem;
            background:
                linear-gradient(145deg, var(--metric-bg), rgba(255, 255, 255, 0.16)),
                radial-gradient(circle at top right, rgba(24, 200, 212, 0.12), transparent 10rem);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            box-shadow: 0 16px 42px rgba(24, 200, 212, 0.08);
        }}

        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {{
            color: var(--ink);
        }}

        [data-testid="stMetricValue"] {{
            font-size: 1.65rem;
            white-space: nowrap;
            overflow: visible;
            text-overflow: clip;
        }}

        [data-testid="stAlert"] {{
            border-radius: 8px;
        }}

        code,
        pre {{
            color: var(--field-text) !important;
            background: var(--input-bg) !important;
        }}

        @media (max-width: 780px) {{
            .hero {{
                padding: 1.25rem;
            }}

            .analytics-grid,
            .compare-grid,
            .before-after-board {{
                grid-template-columns: 1fr;
            }}
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Gemini Setup")
    st.caption("Paste your key here. It is only used for this session.")
    api_key = st.text_input("Gemini API Key", type="password", placeholder="AIza...")
    st.link_button("Open Google AI Studio", "https://aistudio.google.com/")

    st.divider()
    st.markdown("### Summary Controls")
    summary_length = st.selectbox("Summary Length", ["Short", "Medium", "Detailed"])
    summary_style = st.selectbox(
        "Summary Style",
        ["Bullet Points", "Paragraph", "Key Takeaways", "Executive Summary", "Study Notes"],
    )
    generate_insights = st.checkbox("Generate AI insights", value=True)

    st.info("Tip: Upload TXT, PDF, DOCX, MD, CSV, or RTF files.")

st.markdown(
    """
    <section class="hero">
        <div class="eyebrow">AI text summarizer</div>
        <h1>Gemini Text Summarizer</h1>
        <p>
            Turn notes, articles, documents, and study material into clear summaries,
            analytics, keywords, and AI-powered insights.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

analytics_area = st.container()
with analytics_area:
    show_analytics(st.session_state.summary_data)

before_after_area = st.container()
keyword_area = st.container()
insights_area = st.container()

left_col, right_col = st.columns([1.18, 0.82], gap="large")

with left_col:
    st.markdown('<p class="section-title">Input text</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload document",
        type=["txt", "pdf", "docx", "md", "csv", "rtf"],
    )
    uploaded_text = read_uploaded_file(uploaded_file)

    text = st.text_area(
        "Enter text to summarize",
        value=uploaded_text,
        height=310,
        placeholder="Paste your article, notes, email, or document text here...",
        label_visibility="collapsed",
    )

    word_count = count_words(text) if text else 0
    char_count = count_letters(text) if text else 0
    input_reading_seconds = reading_seconds(word_count)

    metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
    metric_col_1.metric("Words", word_count)
    metric_col_2.metric("Letters", char_count)
    metric_col_3.metric("Reading Time", format_reading_time(input_reading_seconds))

    summarize = st.button("Summarize Text", use_container_width=True)
    st.markdown(
        '<p class="hint">Counts include full words and letters only. Spaces, punctuation, symbols, and line breaks are ignored.</p>',
        unsafe_allow_html=True,
    )

with right_col:
    st.markdown('<p class="section-title">Summary</p>', unsafe_allow_html=True)
    result_area = st.container()

if summarize:
    if not api_key:
        st.error("Please enter your API key in the sidebar.")
    elif not text:
        st.warning("Please enter some text first or upload a file.")
    else:
        try:
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(model_name="gemini-2.5-flash")

            summary_prompt = build_summary_prompt(text, summary_length, summary_style)

            with st.spinner("Generating summary..."):
                response = model.generate_content(summary_prompt)

            if response.text:
                summary_text = response.text.strip()
                summary_word_count = count_words(summary_text)
                summary_char_count = count_letters(summary_text)
                summary_reading_seconds = reading_seconds(summary_word_count)
                words_reduced = max(word_count - summary_word_count, 0)
                chars_reduced = max(char_count - summary_char_count, 0)
                compression = max(round((1 - summary_word_count / word_count) * 100), 0) if word_count else 0
                time_saved_seconds = max(input_reading_seconds - summary_reading_seconds, 0)
                keywords = extract_keywords(summary_text or text)

                st.session_state.summary_data = {
                    "word_count": word_count,
                    "summary_word_count": summary_word_count,
                    "compression": compression,
                    "time_saved_seconds": time_saved_seconds,
                }

                with result_area:
                    st.success("Summary generated successfully.")
                    st.markdown(
                        f"""
                        <div class="summary-box">
                            {escape(summary_text).replace(chr(10), "<br>")}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown("#### Summary Counts")
                    summary_metric_1, summary_metric_2, summary_metric_3 = st.columns(3)
                    summary_metric_1.metric("Words", summary_word_count)
                    summary_metric_2.metric("Letters", summary_char_count)
                    summary_metric_3.metric("Reading Time", format_reading_time(summary_reading_seconds))

                    docx_summary = build_docx(summary_text)
                    if docx_summary is not None:
                        st.download_button(
                            "Download Summary as Word",
                            docx_summary,
                            "summary.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            use_container_width=True,
                        )
                    else:
                        st.error("Word download needs python-docx. Run: pip install -r requirements.txt")

                    st.code(summary_text, language="text")

                before_after_area.empty()
                with before_after_area:
                    st.markdown("### Before & After")
                    st.markdown(
                        f"""
                        <div class="before-after-board">
                            <div class="compare-group">
                                <h4>Before: Original Text</h4>
                                <div class="compare-grid">
                                    <div class="compare-card stat-purple">
                                        <span>Original Size</span>
                                        <strong>{word_count} words</strong>
                                    </div>
                                    <div class="compare-card stat-blue">
                                        <span>Original Letters</span>
                                        <strong>{char_count}</strong>
                                    </div>
                                    <div class="compare-card stat-green">
                                        <span>Reading Time</span>
                                        <strong>{format_reading_time(input_reading_seconds)}</strong>
                                    </div>
                                </div>
                            </div>
                            <div class="compare-group">
                                <h4>After: Generated Summary</h4>
                                <div class="compare-grid">
                                    <div class="compare-card stat-blue">
                                        <span>Summary Size</span>
                                        <strong>{summary_word_count} words</strong>
                                    </div>
                                    <div class="compare-card stat-pink">
                                        <span>Words Removed</span>
                                        <strong>{words_reduced}</strong>
                                    </div>
                                    <div class="compare-card stat-green">
                                        <span>Summary Reading</span>
                                        <strong>{format_reading_time(summary_reading_seconds)}</strong>
                                    </div>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if keywords:
                    keyword_area.empty()
                    with keyword_area:
                        st.markdown("### Keyword Tags")
                        tags = " ".join(f'<span class="tag">#{escape(keyword)}</span>' for keyword in keywords)
                        st.markdown(tags, unsafe_allow_html=True)

                if generate_insights:
                    try:
                        with st.spinner("Generating AI insights..."):
                            insights_response = model.generate_content(build_insights_prompt(summary_text))

                        insights_area.empty()
                        with insights_area:
                            st.markdown("### AI Insights")
                            st.markdown(
                                f"""
                                <div class="summary-box">
                                    {escape(insights_response.text.strip()).replace(chr(10), "<br>")}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                    except Exception as insight_error:
                        insights_area.empty()
                        with insights_area:
                            st.info(friendly_error_message(insight_error))
            else:
                st.error("Model returned an empty response. Try a different text.")
        except Exception as e:
            st.error(friendly_error_message(e))
else:
    with result_area:
        st.info("Your generated summary will appear here.")
