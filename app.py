# app.py
import os
import tempfile
import pdfplumber
import streamlit as st
import chromadb
from dotenv import load_dotenv
import google.generativeai as genai
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Setup ---
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    st.error("Set GOOGLE_API_KEY in .env file first!")
    st.stop()

genai.configure(api_key=API_KEY)

PERSIST_DIR = "vectorstore"
client = chromadb.PersistentClient(path=PERSIST_DIR)
collection = client.get_collection("indian_laws")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

# --- Helpers ---
def extract_text_from_pdf_bytes(file_path):
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n\n"
    return text

def embed_texts_google(texts):
    embeddings = []
    for text in texts:
        try:
            resp = genai.embed_content(model="models/text-embedding-004", content=text)
            embeddings.append(resp["embedding"])
        except Exception as e:
            st.warning(f"Embedding error: {e}")
            embeddings.append([0.0] * 768)
    return embeddings

def get_relevant_context(query, k=4):
    try:
        resp = genai.embed_content(model="models/text-embedding-004", content=query)
        query_emb = resp["embedding"]
        res = collection.query(query_embeddings=[query_emb], n_results=k)
        docs = res.get("documents", [[]])[0]
        meta = res.get("metadatas", [[]])[0]
        return "\n\n".join([f"Source: {m.get('source', '')}\n\n{d}" for d, m in zip(docs, meta)])
    except Exception as e:
        st.warning(f"Context retrieval error: {e}")
        return ""

# --- Streamlit UI ---
st.set_page_config(page_title="Indian Law AI Chatbot", layout="centered")
st.title("⚖️ Indian Law AI Chatbot")
st.caption("Chat with Indian Law AI Assistant — upload a case PDF or ask directly!")

# --- Sidebar ---
with st.sidebar:
    st.subheader("📄 Upload Case PDF")
    uploaded_file = st.file_uploader("Upload Case File", type=["pdf"])
    st.markdown("This will help the chatbot reference your case context.")

# --- Session state for memory ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_text" not in st.session_state:
    st.session_state.user_text = ""

# --- Handle PDF ---
if uploaded_file:
    st.success("PDF uploaded successfully!")
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getbuffer())
        tmp.flush()
        pdf_text = extract_text_from_pdf_bytes(tmp.name)
    os.remove(tmp.name)
    st.session_state.user_text = pdf_text
    st.info("PDF content loaded for reference.")

# --- Display chat history ---
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- User input ---
user_input = st.chat_input("Ask your legal question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Combine context from law DB + user PDF + chat memory
    law_context = get_relevant_context(user_input, k=6)
    pdf_context = st.session_state.user_text[:2000] if st.session_state.user_text else ""
    chat_history = "\n".join(
        [f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[-5:]]
    )

    combined_context = f"""
    PREVIOUS CHAT:
    {chat_history}

    PDF CONTEXT:
    {pdf_context}

    LAW CONTEXT:
    {law_context}
    """

    prompt = f"""
    You are an expert Indian Legal AI Assistant.
    Use the context below to answer clearly and concisely in plain language.
    If unsure, say you are not certain.

    CONTEXT:
    {combined_context}

    QUESTION:
    {user_input}
    """

    with st.chat_message("assistant"):
        st.markdown("💬 Thinking...")
        try:
            model = genai.GenerativeModel("models/gemini-2.5-pro")

            response = model.generate_content(prompt)


            answer = response.text
        except Exception as e:
            answer = f"⚠️ Error from model: {e}"

        st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

st.info("Disclaimer: This chatbot provides general legal information, not legal advice.")
