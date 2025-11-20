import os
import google.generativeai as genai
from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb
from dotenv import load_dotenv

# --- Setup ---
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Vector database open (already has other laws)
client = chromadb.PersistentClient(path="vectorstore")
collection = client.get_or_create_collection("indian_laws")

# --- Read IT Act text file ---
file_path = "texts/it_act.txt"
if not os.path.exists(file_path):
    raise FileNotFoundError(f"❌ File not found: {file_path}")

with open(file_path, "r", encoding="utf-8") as f:
    it_text = f.read().strip()

# --- Split into chunks ---
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_text(it_text)

# --- Generate embeddings and add to Chroma ---
embeddings = []
for chunk in chunks:
    try:
        resp = genai.embed_content(model="models/text-embedding-004", content=chunk)
        embeddings.append(resp["embedding"])
    except Exception as e:
        print("⚠️ Embedding error:", e)
        embeddings.append([0.0]*768)

ids = [f"itact-{i}" for i in range(len(chunks))]
metadatas = [{"source": "Information Technology Act, 2000"}] * len(chunks)

collection.add(documents=chunks, embeddings=embeddings, ids=ids, metadatas=metadatas)

print(f"✅ Successfully added {len(chunks)} chunks for IT Act to vectorstore!")
