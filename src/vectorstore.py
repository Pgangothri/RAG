import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from src.embedding import EmbeddingPipeline


class FaissVectorStore:
    """
    Production-ready FAISS Vector Store with:
      - Auto index creation if missing
      - Safe loading
      - Chunking + embedding pipeline
      - Metadata tracking
      - Querying using sentence-transformer embeddings
    """

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.persist_dir = os.path.abspath(persist_dir)
        os.makedirs(self.persist_dir, exist_ok=True)

        self.index = None
        self.metadata = []

        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print(f"[INFO] Loaded embedding model: {embedding_model}")
        print(f"[INFO] Using persistent directory: {self.persist_dir}")

    # ---------------------------------------------------------
    # ---------- Document Building & Embedding ----------------
    # ---------------------------------------------------------

    def build_from_documents(self, documents: List[Any]):
        """
        Build a FAISS index and metadata from raw documents (list of Document objects).
        """
        if not documents:
            raise ValueError("No documents provided to build the vector store.")

        print(f"[INFO] Building vector store from {len(documents)} raw documents...")

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        chunks = emb_pipe.chunk_documents(documents)
        embeddings = emb_pipe.embed_chunks(chunks)
        embeddings = np.array(embeddings).astype("float32")

        metadatas = [{"text": chunk.page_content} for chunk in chunks]

        self.add_embeddings(embeddings, metadatas)
        self.save()

        print(f"[INFO] Vector store built and saved to: {self.persist_dir}")

    # ---------------------------------------------------------

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        """
        Add embeddings to FAISS index with metadata.
        """
        dim = embeddings.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)
            print(f"[INFO] Initialized FAISS index with dimension {dim}")

        self.index.add(embeddings)

        if metadatas:
            self.metadata.extend(metadatas)

        print(f"[INFO] Added {embeddings.shape[0]} vectors to FAISS index.")

    # ---------------------------------------------------------
    # ------------------------ Save & Load --------------------
    # ---------------------------------------------------------

    def save(self):
        """
        Save FAISS index and metadata to disk.
        """
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        faiss.write_index(self.index, faiss_path)

        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)

        print("Saved FAISS index and metadata.")

    # ---------------------------------------------------------

    def load(self, documents: List[Any] = None):
        """
        Load FAISS index and metadata.
        Auto-builds index if missing (if documents provided).
        """
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        if not os.path.exists(faiss_path) or not os.path.exists(meta_path):
            print("[WARN] No existing FAISS index found.")

            if documents is None:
                print("[HINT] Provide documents to build the index:")
                print("       store.load(documents=my_docs)")
                return

            print("[INFO] Building new FAISS index from provided documents...")
            return self.build_from_documents(documents)

        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)

        print(f"[INFO] Loaded FAISS index & metadata from {self.persist_dir}")

    # ---------------------------------------------------------
    # ---------------------- Querying --------------------------
    # ---------------------------------------------------------

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        """
        Perform nearest neighbor search.
        """
        if self.index is None:
            raise RuntimeError("FAISS index is not loaded. Call load() first.")

        D, I = self.index.search(query_embedding, top_k)

        results = []
        for idx, dist in zip(I[0], D[0]):
            meta = self.metadata[idx] if idx < len(self.metadata) else None
            results.append(
                {
                    "index": idx,
                    "distance": float(dist),
                    "metadata": meta,
                }
            )

        return results

    # ---------------------------------------------------------

    def query(self, query_text: str, top_k: int = 5):
        """
        Query with natural language text.
        """
        print(f"[INFO] Querying vector store for: '{query_text}'")

        query_emb = self.model.encode([query_text]).astype("float32")
        return self.search(query_emb, top_k=top_k)


# Example usage (optional)
if __name__ == "__main__":
    from data_loader import load_all_documents

    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    store.load(documents=docs)  # Auto-builds if missing
    print(store.query("What is attention mechanism?", top_k=3))
