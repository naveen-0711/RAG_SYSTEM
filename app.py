from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch
import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

if __name__ == "__main__":

    print("[INFO] Loading documents...")
    docs = load_all_documents("data")

    print(f"[INFO] Loaded {len(docs)} documents")

    store = FaissVectorStore("faiss_store")

    # First run: build index if it doesn't exist
    faiss_index_path = os.path.join(store.persist_dir, "faiss.index")
    if not os.path.exists(faiss_index_path):
        print("[INFO] Building FAISS index...")
        store.build_from_documents(docs)
        if hasattr(store, "save"):
            store.save()
        print("[INFO] FAISS index created successfully")
    else:
        print("[INFO] Loading existing FAISS index...")
        loaded_ok = store.load()
        if not loaded_ok:
            print("[WARN] Existing FAISS index is corrupted or unreadable — rebuilding...")
            # remove corrupted files and rebuild
            try:
                for fname in ["faiss.index", "metadata.pkl"]:
                    p = os.path.join(store.persist_dir, fname)
                    if os.path.exists(p):
                        os.remove(p)
            except Exception as e:
                print(f"[WARN] Failed to remove corrupted index files: {e}")
            store.build_from_documents(docs)
            if hasattr(store, "save"):
                store.save()
            print("[INFO] FAISS index rebuilt successfully")

    rag_search = RAGSearch()

    query = "What is neural network?"

    summary = rag_search.search_and_summarize(
        query=query,
        top_k=3
    )

    print("\nSummary:")
    print(summary)