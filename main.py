import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from schemas import RAGResponse

load_dotenv()

PDF_PATH = Path("./data/fire-code.pdf")
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "philippine_fire_code"


def ingest_pdf():
    """Load PDF, split into chunks, embed, and persist in ChromaDB."""

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print("Loading PDF...")
    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    print(f"Loaded {len(documents)} pages")

    print("Splitting documents...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )

    # Add documents in batches to limit peak memory usage.
    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start: start + batch_size]
        vectorstore.add_documents(batch)

        print(
            f"Stored {min(start + batch_size, len(chunks))}/{len(chunks)} chunks")

    print("PDF successfully ingested and persisted!")
    return vectorstore


def load_vectorstore():
    """Load an existing persistent Chroma collection."""

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )


def create_hybrid_retriever(vectorstore):
    """Create a hybrid retriever using vector search and BM25."""

    # 1. Vector retriever
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    print("Vector retriever ready")

    # 2. Load all PDF chunks from ChromaDB
    collection_data = vectorstore.get(include=["documents", "metadatas"])

    # 3. Reconstruct LangChain Documents
    documents = [
        Document(
            page_content=text,
            metadata={
                **(metadata or {}),
                "chunk_id": chunk_id,
            },
            id=chunk_id,
        )
        for chunk_id, text, metadata in zip(
            collection_data["ids"],
            collection_data["documents"],
            collection_data["metadatas"],
        )
        if text is not None
    ]

    if not documents:
        raise ValueError("No documents found in ChromaDB")

    # 4. BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(documents, k=5)

    print("BM25 retriever ready")

    # 5. Combine with Reciprocal Rank Fusion
    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.5, 0.5],
        c=60,
    )

    print("Hybrid retriever ready")

    return hybrid_retriever


def format_docs(docs):
    """Format retrieved documents with page citations."""

    return "\n\n".join(
        f"""Source: {doc.metadata.get("source", "unknown")}
Page: {doc.metadata.get("page", 0) + 1}
Content: {doc.page_content}"""
        for doc in docs
    )


def create_rag_chain(hybrid_retriever):
    """Initialize the RAG chain once."""

    llm = init_chat_model(model="gpt-4o-mini", temperature=0.2)

    structured_llm = llm.with_structured_output(RAGResponse)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are an assistant specializing in the Fire Code "
                    "of the Philippines. Answer using only the provided "
                    "context. If the context does not contain the answer, "
                    "say you cannot determine it from the retrieved text.\n\n"
                    "Citation Instructions:\n"
                    "1. Cite only retrieved documents that directly support your answer.\n"
                    "2. For each citation, provide the source document filename, "
                    "exact page number, and supporting excerpt.\n"
                    "3. Copy supporting excerpts directly from the retrieved context.\n"
                    "4. Do not invent sources, page numbers, or excerpts.\n"
                    "5. If multiple pages support the answer, include each "
                    "relevant page as a separate citation.\n"
                    "6. Set confidence to high, medium, or low based on "
                    "how well the retrieved context supports the answer.\n\n"
                    "Context:\n{context}"
                ),
            ),
            ("human", "{question}"),
        ]
    )

    # Limit the final context to 5 documents after RRF
    top_five = RunnableLambda(lambda docs: docs[:5])

    rag_chain = (
        {
            "context": hybrid_retriever | top_five | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | structured_llm
    )

    return rag_chain


def ask_question(rag_chain, question: str):
    """Invoke the existing RAG chain."""

    result = rag_chain.invoke(question)

    print(f"\nAnswer: {result.answer}")
    print("-" * 50)
    print(f"Confidence: {result.confidence}")

    for source in result.sources_used:
        print(f"Source: {source.source}")
        print(f"Page: {source.page_number}")
        print(f"Excerpt: {source.excerpt}")
        print("-" * 50)

    return result


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing OPENAI_API_KEY in .env")

    print("Fire Code RAG System")
    print("--------------------")

    # 1. Load or ingest PDF
    if Path(CHROMA_PATH, "chroma.sqlite3").exists():
        print("Found existing ChromaDB storage.")
        vectorstore = load_vectorstore()

        if vectorstore._collection.count() == 0:
            vectorstore = ingest_pdf()
    else:
        vectorstore = ingest_pdf()

    print(f"\nStored chunks: {vectorstore._collection.count()}")

    # 2. Create hybrid retriever ONCE
    hybrid_retriever = create_hybrid_retriever(vectorstore)

    # 3. Create RAG chain ONCE
    rag_chain = create_rag_chain(hybrid_retriever)

    # 4. Question loop
    while True:
        question = input("\nAsk a question (or type 'exit'): ").strip()

        if not question:
            continue

        if question.lower() in {"hi", "hello", "hey"}:
            print(
                "\nAnswer: Hello! Ask me anything about the Fire Code of the Philippines."
            )
            continue

        if question.lower() in ("exit", "quit"):
            break

        ask_question(rag_chain, question)


if __name__ == "__main__":
    # ingest_pdf()
    main()
