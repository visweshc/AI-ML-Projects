"""
Test script to verify RAG pipeline components work correctly.
"""
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore

# Step 1: Load documents
print("=" * 50)
print("STEP 1: Loading Documents")
print("=" * 50)
docs = load_all_documents("data")
print(f"\nTotal documents loaded: {len(docs)}")

# Step 2: Build vector store
print("\n" + "=" * 50)
print("STEP 2: Building Vector Store")
print("=" * 50)
store = FaissVectorStore("faiss_store")
store.build_from_documents(docs)

# Step 3: Query the vector store
print("\n" + "=" * 50)
print("STEP 3: Testing Search Query")
print("=" * 50)
query = "What is attention mechanism?"
print(f"Query: {query}\n")
results = store.query(query, top_k=3)

print("--- Search Results ---")
for i, r in enumerate(results, 1):
    text = r["metadata"]["text"][:150] + "..." if len(r["metadata"]["text"]) > 150 else r["metadata"]["text"]
    print(f"\nResult {i} (distance: {r['distance']:.4f}):")
    print(f"  {text}")

print("\n" + "=" * 50)
print("Pipeline test completed successfully!")
print("=" * 50)
