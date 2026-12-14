
from common import *

import chromadb
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

DB_PATH = "./engineering_chroma"
VECTORIZER_PATH = "./tfidf_vectorizer.pkl"

client = chromadb.PersistentClient(path=DB_PATH)

collection_name = "engineering_documents"

if collection_name in [
    c.name for c in client.list_collections()
]:
    collection = client.get_collection(collection_name)
else:
    collection = client.create_collection(collection_name)


def load_vectorizer():

    if os.path.exists(VECTORIZER_PATH):

        with open(VECTORIZER_PATH, "rb") as file:
            return pickle.load(file)

    return None


vectorizer = load_vectorizer()


def index_document():

    global vectorizer, collection

    file_path = choose_file()

    if not file_path:
        print("No file selected.")
        return

    text = extract_text(file_path)

    if not text.strip():
        print("No selectable text found.")
        return

    chunks = [
        text[i:i + 900]
        for i in range(0, len(text), 780)
        if text[i:i + 900].strip()
    ]

    # Include previously indexed chunks
    old_data = collection.get()

    old_documents = old_data.get("documents") or []
    old_ids = old_data.get("ids") or []

    documents = old_documents + chunks
    ids = old_ids + [
        f"{os.path.basename(file_path)}_{i}"
        for i in range(len(chunks))
    ]

    # Rebuild vectors for the complete document collection
    vectorizer = TfidfVectorizer(
        stop_words="english"
    )

    vectors = vectorizer.fit_transform(documents).toarray()

    # Recreate collection because the vocabulary may change
    client.delete_collection(collection_name)

    collection = client.create_collection(collection_name)

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=vectors.tolist()
    )

    with open(VECTORIZER_PATH, "wb") as file:
        pickle.dump(vectorizer, file)

    print("\nDocument indexed successfully!")
    print("Total chunks:", len(documents))


def ask_question():

    global vectorizer

    if collection.count() == 0 or vectorizer is None:
        print("Please index a document first.")
        return

    question = input("\nEnter your question: ")

    query_vector = vectorizer.transform(
        [question]
    ).toarray()[0]

    results = collection.query(
        query_embeddings=[query_vector.tolist()],
        n_results=min(4, collection.count())
    )

    retrieved_chunks = results["documents"][0]

    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are an engineering document assistant.

Answer the question using only the retrieved context.

RETRIEVED CONTEXT:
{context}

QUESTION:
{question}

If the answer is unavailable, say so.
"""

    answer = ask_qwen(prompt)

    print("\nANSWER:")
    print(answer)


while True:

    print("\n===== ENGINEERING RAG SYSTEM =====")
    print("1. Upload and index document")
    print("2. Ask a question")
    print("3. Exit")

    choice = input("\nEnter choice: ")

    if choice == "1":
        try:
            index_document()
        except Exception as error:
            print("Indexing error:", error)

    elif choice == "2":
        try:
            ask_question()
        except Exception as error:
            print("Query error:", error)

    elif choice == "3":
        print("Exiting RAG system.")
        break

    else:
        print("Invalid choice.")
