import chromadb

client = chromadb.PersistentClient(path="vectorstore")
collection = client.get_collection("indian_laws")

data = collection.get()
print("📦 Total documents:", len(data["documents"]))
print("\n📚 Sources present in vectorstore:\n")

sources = [m.get("source", "unknown") for m in data["metadatas"]]
for s in sorted(set(sources)):
    print("-", s)
