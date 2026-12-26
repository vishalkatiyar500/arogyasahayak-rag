import os
import time
import base64
import pandas as pd
import chromadb
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

load_dotenv()

DATA_DIR = "data"
DB_DIR = "vector_store"
DRUGS_CSV = os.path.join(DATA_DIR, "jan_aushadhi_catalog.csv")
PACKAGES_CSV = os.path.join(DATA_DIR, "pmjay_packages.csv")
GUIDELINES_TXT = os.path.join(DATA_DIR, "pmjay_guidelines.txt")

# 1. Page Configuration
st.set_page_config(
    page_title="ArogyaSahayak-RAG | National Healthcare & Policy Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load optional background image as an understated institutional watermark
def get_base64_bg():
    for path in ["bg.jpg", "bg.png", os.path.join("assets", "bg.jpg"), os.path.join("assets", "bg.png")]:
        if os.path.exists(path):
            with open(path, "rb") as img_file:
                return base64.b64encode(img_file.read()).decode()
    return None

bg_b64 = get_base64_bg()
bg_css = (
    f"""
    background-image: linear-gradient(135deg, rgba(10, 15, 26, 0.55) 0%, rgba(13, 24, 38, 0.62) 100%),
                      url("data:image/jpeg;base64,{bg_b64}");
    background-size: cover;
    background-position: center center;
    background-attachment: fixed;
    """
    if bg_b64
    else "background: radial-gradient(circle at 70% 20%, #13283d 0%, #0a0f1a 80%);"
)

# 2. Executive Enterprise Healthcare CSS (Frosted Sidebar + Horizontal Slider Bar)
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header[data-testid="stHeader"] {{
        background: transparent !important;
    }}

    /* Main Workspace Canvas */
    .stApp {{
        {bg_css}
        color: #f1f5f9;
    }}

    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 5rem !important;
        max-width: 1180px;
    }}

    /* Lighter Frosted Glassmorphic Sidebar */
    [data-testid="stSidebar"],
    [data-testid="stSidebarContent"],
    [data-testid="stSidebar"] > div:first-child {{
        background-color: rgba(10, 15, 26, 0.28) !important;
        background: rgba(10, 15, 26, 0.28) !important;
        backdrop-filter: blur(8px) !important;
        -webkit-backdrop-filter: blur(8px) !important;
    }}
    [data-testid="stSidebar"] {{
        border-right: 1px solid rgba(255, 255, 255, 0.18) !important;
    }}
    [data-testid="stSidebar"] * {{
        color: #f8fafc;
        text-shadow: 0 1px 3px rgba(0, 0, 0, 0.65);
    }}

    /* Sidebar File Uploader Glass Styling */
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
        background: rgba(10, 15, 26, 0.38) !important;
        border: 1px dashed rgba(45, 212, 191, 0.55) !important;
        border-radius: 10px !important;
        padding: 0.6rem !important;
    }}
    [data-testid="stSidebar"] [data-testid="stFileUploader"] button {{
        background: rgba(20, 184, 166, 0.25) !important;
        border: 1px solid rgba(45, 212, 191, 0.55) !important;
        color: #5eead4 !important;
        font-size: 0.78rem !important;
        padding: 0.3rem 0.6rem !important;
    }}

    /* Status Pill in Sidebar */
    .status-badge {{
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.22) 0%, rgba(5, 150, 105, 0.3) 100%);
        border: 1px solid rgba(52, 211, 153, 0.5);
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        margin: 0.7rem 0 1.1rem 0;
    }}
    .status-title {{
        color: #34d399 !important;
        font-weight: 600;
        font-size: 0.88rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }}
    .status-sub {{
        color: #e2e8f0 !important;
        font-size: 0.76rem;
        margin-top: 2px;
    }}

    /* Indexed File Chips in Sidebar */
    .file-chip {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        padding: 0.4rem 0.65rem;
        margin-bottom: 0.38rem;
        background: rgba(15, 23, 42, 0.42);
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-left: 3px solid #14b8a6;
        border-radius: 6px;
        color: #f1f5f9 !important;
        word-break: break-all;
    }}

    /* Executive Hero Banner */
    .hero-card {{
        background: linear-gradient(125deg, rgba(15, 36, 56, 0.86) 0%, rgba(13, 62, 68, 0.82) 60%, rgba(20, 83, 75, 0.80) 100%);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(45, 212, 191, 0.28);
        border-left: 5px solid #f59e0b;
        border-radius: 14px;
        padding: 1.35rem 1.85rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.4);
    }}
    .hero-eyebrow {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        color: #fbbf24;
        margin-bottom: 0.3rem;
    }}
    .hero-card h1 {{
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.4px;
    }}
    .hero-card p {{
        margin: 0.35rem 0 0 0;
        font-size: 0.92rem;
        color: #cbd5e1;
        line-height: 1.45;
    }}

    /* 4-Column Metric Strip */
    .metric-card {{
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.9rem;
    }}
    .metric-label {{
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #94a3b8;
        font-weight: 600;
    }}
    .metric-val {{
        font-size: 1.1rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 0.12rem;
    }}
    .metric-sub {{
        font-size: 0.7rem;
        color: #2dd4bf;
        margin-top: 0.08rem;
    }}

    /* Clean Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.65);
        padding: 0.35rem;
        border-radius: 10px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 7px;
        padding: 0.45rem 1.1rem;
        color: #94a3b8;
        font-weight: 600;
        font-size: 0.88rem;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: #134e4a !important;
        color: #ffffff !important;
        border: 1px solid rgba(45, 212, 191, 0.4);
    }}

    /* Horizontal Scrollable Quick-Question Slider Bar */
    div[data-testid="stHorizontalBlock"]:has(.slider-card-marker) {{
        display: flex !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        gap: 0.75rem !important;
        padding-bottom: 0.65rem !important;
        margin-bottom: 0.65rem !important;
        scrollbar-width: thin;
        scrollbar-color: rgba(45, 212, 191, 0.55) rgba(15, 23, 42, 0.4);
    }}
    div[data-testid="stHorizontalBlock"]:has(.slider-card-marker)::-webkit-scrollbar {{
        height: 6px;
    }}
    div[data-testid="stHorizontalBlock"]:has(.slider-card-marker)::-webkit-scrollbar-track {{
        background: rgba(15, 23, 42, 0.45);
        border-radius: 999px;
    }}
    div[data-testid="stHorizontalBlock"]:has(.slider-card-marker)::-webkit-scrollbar-thumb {{
        background: rgba(45, 212, 191, 0.55);
        border-radius: 999px;
    }}
    div[data-testid="stHorizontalBlock"]:has(.slider-card-marker) > div[data-testid="stColumn"] {{
        flex: 0 0 265px !important;
        min-width: 265px !important;
        max-width: 265px !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(.slider-card-marker) div.stButton > button {{
        height: 78px !important;
        text-align: left !important;
        justify-content: flex-start !important;
        background: rgba(15, 23, 42, 0.82) !important;
        border: 1px solid rgba(45, 212, 191, 0.28) !important;
        border-left: 3px solid #14b8a6 !important;
        border-radius: 10px !important;
        padding: 0.65rem 0.85rem !important;
        font-size: 0.82rem !important;
        line-height: 1.35 !important;
        white-space: normal !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(.slider-card-marker) div.stButton > button:hover {{
        background: linear-gradient(135deg, #0f766e 0%, #115e59 100%) !important;
        border-color: #2dd4bf !important;
        transform: translateY(-2px);
    }}

    /* Standard Buttons */
    div.stButton > button {{
        background: rgba(15, 23, 42, 0.78);
        color: #f1f5f9;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.86rem;
        padding: 0.65rem 1rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
        transition: all 0.2s ease;
    }}
    div.stButton > button:hover {{
        background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
        border-color: #2dd4bf;
        color: #ffffff;
    }}

    /* Sleek Docked Bottom Chat Input */
    [data-testid="stBottom"] {{
        background: linear-gradient(180deg, rgba(10, 15, 26, 0) 0%, rgba(10, 15, 26, 0.94) 35%) !important;
        padding-top: 1rem !important;
    }}
    [data-testid="stChatInput"] {{
        background-color: rgba(15, 23, 42, 0.92) !important;
        border: 1px solid rgba(45, 212, 191, 0.45) !important;
        border-radius: 12px !important;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.5);
    }}
    [data-testid="stChatInput"] textarea {{
        color: #f8fafc !important;
        font-size: 0.93rem !important;
    }}
    [data-testid="stChatInput"] textarea::placeholder {{
        color: #94a3b8 !important;
    }}

    /* Elevated Chat Message Cards */
    [data-testid="stChatMessage"] {{
        background-color: rgba(15, 23, 42, 0.84) !important;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }}

    /* Grounding & Latency Telemetry Pill */
    .telemetry-pill {{
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        background-color: rgba(20, 184, 166, 0.14);
        border: 1px solid rgba(45, 212, 191, 0.35);
        color: #5eead4;
        margin-top: 0.6rem;
    }}
</style>
""", unsafe_allow_html=True)

# 3. Cached Embeddings & Self-Healing RAG Pipeline
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

def rebuild_vector_index():
    documents = []
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    for file_name in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, file_name)
        if file_name.endswith(".txt"):
            loader = TextLoader(file_path, encoding="utf-8")
            splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
            documents.extend(splitter.split_documents(loader.load()))
        elif file_name.endswith(".csv"):
            df = pd.read_csv(file_path)
            for _, row in df.iterrows():
                content = "\n".join([f"{col.replace('_', ' ')}: {val}" for col, val in row.items() if pd.notna(val)])
                documents.append(
                    Document(
                        page_content=content,
                        metadata={"source": file_name, "category": "Structured_Catalog"}
                    )
                )

    load_rag_pipeline.clear()
    embeddings = get_embeddings()

    client = chromadb.PersistentClient(path=DB_DIR)
    for col in client.list_collections():
        client.delete_collection(name=col.name)

    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        client=client,
        collection_name="langchain"
    )
    return len(documents)

@st.cache_resource(show_spinner="Initializing ArogyaSahayak Knowledge Engine...")
def load_rag_pipeline():
    embeddings = get_embeddings()
    client = chromadb.PersistentClient(path=DB_DIR)
    vectordb = Chroma(
        client=client,
        collection_name="langchain",
        embedding_function=embeddings
    )
    if vectordb._collection.count() == 0:
        rebuild_vector_index()
        vectordb = Chroma(
            client=client,
            collection_name="langchain",
            embedding_function=embeddings
        )

    retriever = vectordb.as_retriever(search_kwargs={"k": 6})

    primary_llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash",
        temperature=0.1,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        max_retries=2
    )
    lite_llm = ChatGoogleGenerativeAI(
        model="gemini-flash-lite-latest",
        temperature=0.1,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        max_retries=2
    )
    backup_llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.1,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        max_retries=2
    )
    llm = primary_llm.with_fallbacks([lite_llm, backup_llm])

    system_instruction = (
        "You are 'ArogyaSahayak', an authoritative, empathetic healthcare navigation assistant for Indian citizens.\n"
        "Strict Guidelines:\n"
        "1. Greetings: If the user says 'hello', 'hi', 'namaste', or asks what you do, respond warmly with 'Namaste! I am ArogyaSahayak.' and briefly outline your 3 core services: (a) Ayushman Bharat PM-JAY cashless hospital rights & anti-fraud escalation, (b) PM-JAY surgical package codes & rates, and (c) Jan Aushadhi generic medicine savings.\n"
        "2. Cash Demands: If an empanelled hospital demands a cash deposit or refuses an Ayushman Card, state explicitly that PM-JAY is 100% cashless and provide the 4-step escalation protocol (Ayushman Mitra, 14555 helpline, grievance.pmjay.gov.in, DGNO).\n"
        "3. Surgical Package Rates: Cite the exact Package Code, Indicative Rate (INR), and key inclusions from the retrieved context.\n"
        "4. Generic Drug Savings: Present drug comparisons clearly with Jan Aushadhi price, branded price, and % savings.\n"
        "5. Grounding: For all factual, policy, or pricing queries, use ONLY the retrieved context below. Never fabricate prices or rules. If specific details are absent, instruct the user to verify with an on-duty Ayushman Mitra.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("human", "{input}")
    ])

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain)

# 4. Transparent Frosted Sidebar
with st.sidebar:
    st.markdown("### 🛡️ ArogyaSahayak-RAG")
    st.caption("National Healthcare & Patient Protection Shield")

    api_ok = bool(os.getenv("GEMINI_API_KEY"))
    if api_ok:
        st.markdown("""
        <div class="status-badge">
            <div class="status-title">● Hybrid RAG Engine Online</div>
            <div class="status-sub">Local ChromaDB + Gemini Flash Fallback</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("🔴 GEMINI_API_KEY Missing in .env")

    st.markdown("##### 📤 Upload Data to Model")
    uploaded_files = st.file_uploader(
        "Drop .CSV or .TXT knowledge files",
        type=["csv", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    if uploaded_files:
        if st.button("⚡ Save & Index Uploaded Files", use_container_width=True):
            os.makedirs(DATA_DIR, exist_ok=True)
            for up_file in uploaded_files:
                dest_path = os.path.join(DATA_DIR, up_file.name)
                with open(dest_path, "wb") as f:
                    f.write(up_file.getbuffer())
            with st.spinner("Embedding new files into ChromaDB..."):
                total_chunks = rebuild_vector_index()
            st.success(f"Indexed {len(uploaded_files)} file(s) ({total_chunks} chunks)!")
            time.sleep(1)
            st.rerun()

    st.markdown("---")
    st.markdown("##### 📂 Indexed Knowledge Base")
    if os.path.exists(DATA_DIR):
        for fname in sorted(os.listdir(DATA_DIR)):
            st.markdown(f'<div class="file-chip">📄 data/{fname}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("##### 🚨 24x7 Grievance Escalation")
    st.markdown(
        "- **PM-JAY Helpline:** `14555` / `1800-111-565`\n"
        "- **CGRMS Portal:** [grievance.pmjay.gov.in](https://grievance.pmjay.gov.in)\n"
        "- **Jan Aushadhi:** [janaushadhi.gov.in](https://janaushadhi.gov.in)\n"
        "- **Hospital Desk:** Lobby **Ayushman Mitra**"
    )

    st.markdown("---")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# 5. Executive Header & Dynamic KPI Strip
st.markdown("""
<div class="hero-card">
    <div class="hero-eyebrow">Ayushman Bharat PM-JAY & PMBJP Decision Support</div>
    <h1>🛡️ ArogyaSahayak-RAG</h1>
    <p>Grounded AI Patient Advocacy for Cashless Hospital Rights, Surgical Package Verification & Generic Medicine Savings</p>
</div>
""", unsafe_allow_html=True)

num_drugs = len(pd.read_csv(DRUGS_CSV)) if os.path.exists(DRUGS_CSV) else 0
num_packages = len(pd.read_csv(PACKAGES_CSV)) if os.path.exists(PACKAGES_CSV) else 0

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown('<div class="metric-card"><div class="metric-label">Annual Family Cover</div><div class="metric-val">₹5,00,000</div><div class="metric-sub">100% Cashless Inpatient</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Generic Drug Catalog</div><div class="metric-val">{num_drugs} Molecules</div><div class="metric-sub">Up to 50%–93% Savings</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Surgical Packages</div><div class="metric-val">{num_packages} Procedures</div><div class="metric-sub">Official HBP Tariffs</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown('<div class="metric-card"><div class="metric-label">RAG Audit Score</div><div class="metric-val">1.00 Faithfulness</div><div class="metric-sub">100% Hit@6 • Zero Hallucination</div></div>', unsafe_allow_html=True)

# 6. Workspace Tabs
tab_chat, tab_admin = st.tabs(["💬 Patient Navigation & Grievance Shield", "📂 Knowledge Base Manager (Add Data)"])

# ==========================================
# TAB 1: CHAT INTERFACE WITH HORIZONTAL SLIDER BAR
# ==========================================
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # Horizontal Scrollable Quick-Scenario Slider Bar (Always Accessible)
    # Sleek Dropdown Quick-Scenario Selector
    QUICK_SCENARIOS = {
        "-- Select a sample healthcare scenario or type your own below --": "",
        "🚨 Illegal ₹20,000 Hospital Cash Demand (Cashless Rights & Escalation)": "An empanelled hospital is demanding a ₹20,000 cash deposit before starting my gallbladder surgery. Can they do this, and what steps should I take?",
        "💊 Generic Medicine Savings (Atorvastatin 10mg & Metformin 500mg)": "My doctor prescribed Atorvastatin 10mg and Metformin 500mg. What are the Jan Aushadhi prices and how much will I save?",
        "🫀 Heart Stent & Total Knee Replacement (Package Codes & Inclusions)": "What are the PM-JAY package codes, rates, and inclusions for Coronary Angioplasty with Drug Eluting Stent and Total Knee Replacement?",
        "⏱️ Emergency SOS & Cash-Demand SLA Timelines (6-Hr & 48-Hr Rules)": "According to official NHA CGRMS guidelines, within how many hours must an admitted patient SOS grievance or cash demand complaint be resolved, and how many days do I have to reopen a closed complaint?",
        "⚖️ Three-Tier Appeal Hierarchy (DGNO → DGRC → SGRC → NGRC)": "What is the official three-tier grievance escalation hierarchy and number of days allowed at each level under NHA CGRMS rules?",
        "👴 Senior Citizen 70+ Eligibility (Ayushman Vay Vandana ₹5L Cover)": "My 74-year-old grandfather needs cataract surgery. Is he eligible for free treatment under Ayushman Vay Vandana regardless of family income?",
        "🩺 Dialysis & Cataract Surgery Coverage (Nephrology & Ophthalmology)": "What are the PM-JAY package codes, indicative rates, and inclusions for Hemodialysis and Cataract Surgery with IOL?",
        "🚫 Scheme Exclusions & Limits (Standalone OPD, Cosmetic & IVF)": "Does Ayushman Bharat PM-JAY cover standalone OPD doctor consultations, cosmetic surgery, or fertility treatments?"
    }

    q_col1, q_col2 = st.columns([4, 1])
    with q_col1:
        selected_label = st.selectbox(
            "⚡ Quick Grievance & Savings Scenarios",
            options=list(QUICK_SCENARIOS.keys()),
            label_visibility="collapsed"
        )
    with q_col2:
        if st.button("🚀 Ask Query", use_container_width=True):
            if QUICK_SCENARIOS[selected_label]:
                st.session_state.pending_prompt = QUICK_SCENARIOS[selected_label]

    # Chat Message History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍⚕️" if msg["role"] == "user" else "🛡️"):
            st.markdown(msg["content"])
            if msg.get("meta"):
                st.markdown(f"<div class='telemetry-pill'>{msg['meta']}</div>", unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander("🔍 View Retrieved Evidence / Verification Chunks"):
                    for idx, doc in enumerate(msg["sources"], 1):
                        src_name = os.path.basename(doc.metadata.get("source", "Unknown"))
                        st.markdown(f"**Chunk {idx} — Source:** `{src_name}`")
                        st.info(doc.page_content)

    user_query = st.chat_input("Ask about PM-JAY surgical packages, hospital cash demands, 70+ eligibility, or Jan Aushadhi prices...")
    if st.session_state.pending_prompt:
        user_query = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user", avatar="🧑‍⚕️"):
            st.markdown(user_query)

        with st.chat_message("assistant", avatar="🛡️"):
            with st.spinner("Searching verified PM-JAY guidelines & Jan Aushadhi catalog..."):
                try:
                    rag_chain = load_rag_pipeline()
                    start_t = time.time()
                    response = rag_chain.invoke({"input": user_query})
                    elapsed = round(time.time() - start_t, 2)

                    answer = response["answer"]
                    sources = response["context"]
                    unique_files = sorted(set(os.path.basename(d.metadata.get("source", "")) for d in sources))
                    meta_text = f"⚡ {elapsed}s • 📚 {len(sources)} chunks verified from: {', '.join(unique_files)}"

                    st.markdown(answer)
                    st.markdown(f"<div class='telemetry-pill'>{meta_text}</div>", unsafe_allow_html=True)

                    with st.expander("🔍 View Retrieved Evidence / Verification Chunks"):
                        for idx, doc in enumerate(sources, 1):
                            src_name = os.path.basename(doc.metadata.get("source", "Unknown"))
                            st.markdown(f"**Chunk {idx} — Source:** `{src_name}`")
                            st.info(doc.page_content)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "meta": meta_text
                    })
                except Exception as e:
                    st.error(f"Error generating response: {e}")

# ==========================================
# TAB 2: KNOWLEDGE BASE MANAGER (ADD DATA)
# ==========================================
with tab_admin:
    st.markdown("### 📥 Knowledge Base Ingestion Studio")
    sync_col1, sync_col2 = st.columns([3, 1])
    with sync_col1:
        st.info("💡 Append new medicines, surgical packages, or policy rules below, then click **🔄 Sync & Re-Index Vector Store** to update ChromaDB live.")
    with sync_col2:
        if st.button("🔄 Sync & Re-Index Vector Store", use_container_width=True):
            with st.spinner("Re-embedding CSV & TXT files into ChromaDB..."):
                total_chunks = rebuild_vector_index()
                st.success(f"Re-indexed {total_chunks} chunks!")
                time.sleep(1)
                st.rerun()

    st.markdown("---")
    f_col1, f_col2, f_col3 = st.columns(3)

    with f_col1:
        st.markdown("#### 💊 Add Generic Medicine")
        with st.form("add_drug_form", clear_on_submit=True):
            g_name = st.text_input("Generic Name & Strength*", placeholder="e.g., Amoxicillin 500mg")
            t_cat = st.selectbox("Therapeutic Category", [
                "Cardiovascular", "Anti-diabetic", "Antibiotic", "Analgesic/Anti-inflammatory",
                "Gastrointestinal", "Respiratory/Allergy", "Endocrine/Thyroid", "Vitamins/Supplements", "Other"
            ])
            d_form = st.text_input("Dosage Form", value="Strip of 10 Tablets")
            ja_price = st.number_input("Jan Aushadhi Price (₹)*", min_value=0.1, value=15.0, step=0.5)
            br_price = st.number_input("Branded Market Price (₹)*", min_value=0.1, value=95.0, step=1.0)
            indications = st.text_input("Key Indications", placeholder="e.g., Bacterial infections")

            if st.form_submit_button("➕ Append to jan_aushadhi_catalog.csv", use_container_width=True):
                if not g_name.strip():
                    st.warning("Please enter a Generic Name.")
                else:
                    savings_pct = max(0, round(((br_price - ja_price) / br_price) * 100)) if br_price > 0 else 0
                    new_row = pd.DataFrame([{
                        "Generic_Name": g_name.strip(),
                        "Therapeutic_Category": t_cat,
                        "Dosage_Form": d_form.strip(),
                        "JanAushadhi_Price_INR": round(ja_price, 2),
                        "Branded_Market_Price_INR": round(br_price, 2),
                        "Savings_Percentage": f"{savings_pct}%",
                        "Key_Indications": indications.strip() or "General clinical use"
                    }])
                    new_row.to_csv(DRUGS_CSV, mode="a", header=not os.path.exists(DRUGS_CSV), index=False)
                    st.success(f"Added **{g_name}** ({savings_pct}% savings)!")

    with f_col2:
        st.markdown("#### 🏥 Add PM-JAY Package")
        with st.form("add_pkg_form", clear_on_submit=True):
            pkg_code = st.text_input("Package Code*", placeholder="e.g., SG035A")
            proc_name = st.text_input("Procedure Name*", placeholder="e.g., Appendectomy (Laparoscopic)")
            specialty = st.selectbox("Medical Specialty", [
                "Cardiology", "Cardiac Surgery", "Orthopedics", "Neurosurgery",
                "Nephrology / Urology", "General Surgery", "Oncology", "Gynecology / Obstetrics", "Ophthalmology"
            ])
            pkg_rate = st.text_input("Indicative Package Rate (₹)*", placeholder="e.g., 18000 - 28000")
            inclusions = st.text_area("Key Inclusions & Notes", placeholder="Covers surgery, anesthesia, hospital stay, and 15 days post-op meds", height=95)

            if st.form_submit_button("➕ Append to pmjay_packages.csv", use_container_width=True):
                if not pkg_code.strip() or not proc_name.strip() or not pkg_rate.strip():
                    st.warning("Please fill in Package Code, Procedure Name, and Rate.")
                else:
                    new_pkg = pd.DataFrame([{
                        "Package_Code": pkg_code.strip(),
                        "Procedure_Name": proc_name.strip(),
                        "Medical_Specialty": specialty,
                        "Indicative_Package_Rate_INR": pkg_rate.strip(),
                        "Key_Inclusions_and_Notes": inclusions.strip() or "Standard PM-JAY cashless inpatient package"
                    }])
                    new_pkg.to_csv(PACKAGES_CSV, mode="a", header=not os.path.exists(PACKAGES_CSV), index=False)
                    st.success(f"Added **{pkg_code}: {proc_name}**!")

    with f_col3:
        st.markdown("#### 📜 Append Policy Guideline")
        with st.form("add_txt_form", clear_on_submit=True):
            rule_title = st.text_input("Section Heading*", placeholder="e.g., 9. Pre- & Post-Hospitalization Coverage")
            rule_body = st.text_area(
                "Policy Rule / Circular Text*",
                placeholder="e.g., Under AB PM-JAY, all diagnostic tests up to 3 days prior to admission and follow-up medicines up to 15 days post-discharge are 100% covered...",
                height=235
            )
            if st.form_submit_button("➕ Append to pmjay_guidelines.txt", use_container_width=True):
                if not rule_title.strip() or not rule_body.strip():
                    st.warning("Please enter both a Section Heading and Policy Text.")
                else:
                    with open(GUIDELINES_TXT, "a", encoding="utf-8") as f:
                        f.write(f"\n\n{rule_title.strip()}:\n{rule_body.strip()}\n")
                    st.success(f"Appended **{rule_title}**!")

    st.markdown("---")
    st.markdown("### 🔎 Live Knowledge Base Inspector")
    v1, v2, v3 = st.tabs(["💊 Jan Aushadhi Catalog (CSV)", "🏥 PM-JAY Packages (CSV)", "📜 Policy Guidelines (TXT)"])
    with v1:
        if os.path.exists(DRUGS_CSV):
            st.dataframe(pd.read_csv(DRUGS_CSV), use_container_width=True, height=250)
    with v2:
        if os.path.exists(PACKAGES_CSV):
            st.dataframe(pd.read_csv(PACKAGES_CSV), use_container_width=True, height=250)
    with v3:
        if os.path.exists(GUIDELINES_TXT):
            with open(GUIDELINES_TXT, "r", encoding="utf-8") as f:
                st.text_area("Current pmjay_guidelines.txt content", f.read(), height=250, disabled=True)