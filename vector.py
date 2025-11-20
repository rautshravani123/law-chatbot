import os
import time
import json
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb
from tqdm import tqdm
import google.generativeai as genai

# 🔹 Load API key
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise SystemExit("❌ Set GOOGLE_API_KEY in .env file first!")

genai.configure(api_key=API_KEY)

TEXT_FOLDER = "texts"
PERSIST_DIR = "vectorstore"
PROGRESS_FILE = "progress.json"

# 🔹 Load progress if exists
if os.path.exists(PROGRESS_FILE):
    with open(PROGRESS_FILE, "r") as f:
        progress = json.load(f)
        done_ids = set(progress.get("done_ids", []))
else:
    done_ids = set()

# 🔹 Split text into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents, metadatas, ids = [], [], []

for fname in os.listdir(TEXT_FOLDER):
    if not fname.endswith(".txt"):
        continue
    path = os.path.join(TEXT_FOLDER, fname)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    chunks = splitter.split_text(text)
    for i, chunk in enumerate(chunks):
        cid = f"{fname}-{i}"
        documents.append(chunk)
        metadatas.append({"source": fname, "chunk": i})
        ids.append(cid)

print(f"📄 Total text chunks created: {len(documents)}")

# 🔹 Embedding function with retries
def embed_text(text, retries=3):
    for attempt in range(retries):
        try:
            resp = genai.embed_content(model="models/text-embedding-004", content=text)
            emb = resp["embedding"]
            if all(v == 0.0 for v in emb):
                raise ValueError("Zero vector detected, retrying...")
            return emb
        except Exception as e:
            print(f"⚠️ Error embedding text (Attempt {attempt+1}/{retries}):", e)
            time.sleep(3)
    return None

# 🔹 Resume embeddings
BATCH = 4
all_embeddings = []
new_done_ids = list(done_ids)

for i in tqdm(range(0, len(documents), BATCH), desc="⚙️ Embedding batches"):
    batch_docs = documents[i:i+BATCH]
    batch_ids = ids[i:i+BATCH]
    batch_embs = []

    for doc, cid in zip(batch_docs, batch_ids):
        if cid in done_ids:
            batch_embs.append(None)
            continue

        emb = embed_text(doc)
        if emb:
            batch_embs.append(emb)
            new_done_ids.append(cid)
        else:
            batch_embs.append([0.0]*768)

        time.sleep(2.0)

    all_embeddings.extend(batch_embs)

    # Save progress
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"done_ids": new_done_ids}, f)

# 🔹 Save embeddings to Chroma
client = chromadb.PersistentClient(path=PERSIST_DIR)
try:
    collection = client.get_collection("indian_laws")
except Exception:
    collection = client.create_collection("indian_laws")

collection.add(
    documents=documents,
    metadatas=metadatas,
    embeddings=[
        e if e is not None else [0.0]*768 for e in all_embeddings
    ],
    ids=ids
)

# ✅ Save collection safely
try:
    collection.persist()
except Exception:
    print("ℹ️ Collection already persisted automatically.")

print(f"✅ Vectorstore created at {PERSIST_DIR}")
print("💾 Progress saved in progress.json (you can resume anytime!)")



