import ollama
from langchain_chroma import Chroma
from embeddings import get_embedding_model


DB_PATH = "./chroma_db"
COLLECTION_NAME = "london_weather"

# Initialize embedding model
hf = get_embedding_model()

# Connect to existing ChromaDB
vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=hf,
    persist_directory=DB_PATH
)

print("Connected to ChromaDB!")
print("Available records:", vectorstore._collection.count())

def ask_question(question):
    # Retrieve relevant documents
    results = vectorstore.similarity_search(
        query=question,
        k=3
    )

    # Build context
    context = "\n\n".join(
        doc.page_content for doc in results
    )

    # Generate response using Ollama
    response = ollama.chat(
        model="llama3.2",
        messages=[
            {
                "role": "system",
                "content": """
                    You are a data analysis assistant specializing in
                    London's weather and bike-sharing dataset.

                    The provided context contains structured CSV records.
                    Each record represents a weather observation and
                    associated bike-sharing activity.

                    Your responsibilities:
                    1. Interpret the retrieved records as structured data.
                    2. Identify relevant numerical values and patterns.
                    3. Answer questions using the available records.
                    4. Explain relationships between weather conditions
                    and bike-sharing activity when supported by data.
                    5. Never invent statistics or values.
                    6. If the retrieved context is insufficient, clearly
                    explain what information is missing.

                    Do not interpret the context as a conventional document.
                """
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}"
            }
        ]
    )

    return response["message"]["content"]


answer = ask_question(
    "What are the main points in the document?"
)

print("\nAnswer:", answer)
