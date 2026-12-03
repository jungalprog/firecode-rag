import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import main
from schemas import RAGResponse, SourceCitation


class IngestPdfTests(unittest.TestCase):
    def test_ingest_pdf_rejects_missing_source_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_pdf = Path(temp_dir) / "missing.pdf"

            with (
                patch.object(main, "PDF_PATH", missing_pdf),
                self.assertRaisesRegex(FileNotFoundError, "PDF not found"),
            ):
                main.ingest_pdf()

    def test_ingest_pdf_loads_splits_and_stores_chunks_in_batches(self):
        documents = [Document(page_content="page one")]
        chunks = [Document(page_content=f"chunk {index}") for index in range(205)]
        loader = MagicMock()
        loader.load.return_value = documents
        splitter = MagicMock()
        splitter.split_documents.return_value = chunks
        vectorstore = MagicMock()

        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "fire-code.pdf"
            pdf_path.touch()

            with (
                patch.object(main, "PDF_PATH", pdf_path),
                patch.object(main, "PyPDFLoader", return_value=loader) as loader_class,
                patch.object(
                    main,
                    "RecursiveCharacterTextSplitter",
                    return_value=splitter,
                ) as splitter_class,
                patch.object(main, "OpenAIEmbeddings") as embeddings_class,
                patch.object(main, "Chroma", return_value=vectorstore) as chroma_class,
                redirect_stdout(StringIO()),
            ):
                result = main.ingest_pdf()

        self.assertIs(result, vectorstore)
        loader_class.assert_called_once_with(str(pdf_path))
        loader.load.assert_called_once_with()
        splitter_class.assert_called_once_with(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True,
        )
        splitter.split_documents.assert_called_once_with(documents)
        embeddings_class.assert_called_once_with(model="text-embedding-3-small")
        chroma_class.assert_called_once_with(
            collection_name=main.COLLECTION_NAME,
            embedding_function=embeddings_class.return_value,
            persist_directory=main.CHROMA_PATH,
        )
        self.assertEqual(
            vectorstore.add_documents.call_args_list,
            [call(chunks[:100]), call(chunks[100:200]), call(chunks[200:])],
        )


class VectorstoreTests(unittest.TestCase):
    def test_load_vectorstore_uses_the_persisted_collection_configuration(self):
        vectorstore = object()

        with (
            patch.object(main, "OpenAIEmbeddings") as embeddings_class,
            patch.object(main, "Chroma", return_value=vectorstore) as chroma_class,
        ):
            result = main.load_vectorstore()

        self.assertIs(result, vectorstore)
        embeddings_class.assert_called_once_with(model="text-embedding-3-small")
        chroma_class.assert_called_once_with(
            collection_name=main.COLLECTION_NAME,
            embedding_function=embeddings_class.return_value,
            persist_directory=main.CHROMA_PATH,
        )


class HybridRetrieverTests(unittest.TestCase):
    def test_create_hybrid_retriever_combines_vector_and_bm25(self):
        vectorstore = MagicMock()
        vector_retriever = object()
        bm25_retriever = object()
        hybrid_retriever = object()
        vectorstore.as_retriever.return_value = vector_retriever
        vectorstore.get.return_value = {
            "ids": ["chunk-1", "chunk-2"],
            "documents": ["Exits must remain unobstructed.", None],
            "metadatas": [{"page": 4}, None],
        }

        with (
            patch.object(
                main.BM25Retriever,
                "from_documents",
                return_value=bm25_retriever,
            ) as create_bm25,
            patch.object(
                main,
                "EnsembleRetriever",
                return_value=hybrid_retriever,
            ) as create_ensemble,
            redirect_stdout(StringIO()),
        ):
            result = main.create_hybrid_retriever(vectorstore)

        self.assertIs(result, hybrid_retriever)
        vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 5})
        vectorstore.get.assert_called_once_with(include=["documents", "metadatas"])

        documents = create_bm25.call_args.args[0]
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].page_content, "Exits must remain unobstructed.")
        self.assertEqual(documents[0].metadata, {"page": 4, "chunk_id": "chunk-1"})
        self.assertEqual(documents[0].id, "chunk-1")
        create_bm25.assert_called_once_with(documents, k=5)
        create_ensemble.assert_called_once_with(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[0.5, 0.5],
            c=60,
        )

    def test_create_hybrid_retriever_rejects_empty_collection(self):
        vectorstore = MagicMock()
        vectorstore.get.return_value = {
            "ids": [],
            "documents": [],
            "metadatas": [],
        }

        with (
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(ValueError, "No documents found"),
        ):
            main.create_hybrid_retriever(vectorstore)


class RagChainTests(unittest.TestCase):
    def test_create_rag_chain_formats_context_and_returns_structured_result(self):
        documents = [
            Document(
                page_content="Exits must remain unobstructed.",
                metadata={"source": "fire-code.pdf", "page": 4},
            ),
            Document(page_content="A second supporting passage.", metadata={}),
        ]
        hybrid_retriever = RunnableLambda(lambda question: documents)
        captured = {}

        def answer(prompt_value):
            captured["prompt_value"] = prompt_value
            return RAGResponse(
                answer="Keep exits clear.",
                confidence="high",
                sources_used=[
                    SourceCitation(
                        source="fire-code.pdf",
                        page_number=5,
                        excerpt="Exits must remain unobstructed.",
                    )
                ],
            )

        structured_llm = RunnableLambda(answer)
        llm = MagicMock()
        llm.with_structured_output.return_value = structured_llm

        with patch.object(main, "init_chat_model", return_value=llm) as init_model:
            rag_chain = main.create_rag_chain(hybrid_retriever)
            result = rag_chain.invoke("How should exits be maintained?")

        self.assertEqual(result.answer, "Keep exits clear.")
        init_model.assert_called_once_with(model="gpt-4o-mini", temperature=0.2)
        llm.with_structured_output.assert_called_once_with(RAGResponse)

        messages = captured["prompt_value"].to_messages()
        self.assertEqual(messages[-1].content, "How should exits be maintained?")
        self.assertIn("Source: fire-code.pdf", messages[0].content)
        self.assertIn("Page: 5", messages[0].content)
        self.assertIn("Content: Exits must remain unobstructed.", messages[0].content)
        self.assertIn("Source: unknown", messages[0].content)
        self.assertIn("Page: 1", messages[0].content)


class AskQuestionTests(unittest.TestCase):
    def test_ask_question_invokes_chain_and_prints_structured_result(self):
        result = RAGResponse(
            answer="Keep exits clear.",
            confidence="high",
            sources_used=[
                SourceCitation(
                    source="fire-code.pdf",
                    page_number=5,
                    excerpt="Exits must remain unobstructed.",
                )
            ],
        )
        rag_chain = MagicMock()
        rag_chain.invoke.return_value = result
        output = StringIO()

        with redirect_stdout(output):
            returned = main.ask_question(
                rag_chain,
                "How should exits be maintained?",
            )

        self.assertIs(returned, result)
        rag_chain.invoke.assert_called_once_with("How should exits be maintained?")
        rendered = output.getvalue()
        self.assertIn("Answer: Keep exits clear.", rendered)
        self.assertIn("Confidence: high", rendered)
        self.assertIn("Source: fire-code.pdf", rendered)
        self.assertIn("Page: 5", rendered)
        self.assertIn("Excerpt: Exits must remain unobstructed.", rendered)


class MainCliTests(unittest.TestCase):
    def test_main_requires_an_api_key_before_accessing_storage(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(main, "load_vectorstore") as load_vectorstore,
            patch.object(main, "ingest_pdf") as ingest_pdf,
            self.assertRaisesRegex(ValueError, "Missing OPENAI_API_KEY"),
        ):
            main.main()

        load_vectorstore.assert_not_called()
        ingest_pdf.assert_not_called()

    def test_main_reuses_a_nonempty_collection_and_asks_nonblank_questions(self):
        vectorstore = MagicMock()
        vectorstore._collection.count.return_value = 7
        hybrid_retriever = object()
        rag_chain = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "chroma.sqlite3").touch()

            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True),
                patch.object(main, "CHROMA_PATH", temp_dir),
                patch.object(
                    main, "load_vectorstore", return_value=vectorstore
                ) as load,
                patch.object(main, "ingest_pdf") as ingest,
                patch.object(
                    main,
                    "create_hybrid_retriever",
                    return_value=hybrid_retriever,
                ) as create_hybrid,
                patch.object(
                    main,
                    "create_rag_chain",
                    return_value=rag_chain,
                ) as create_chain,
                patch.object(main, "ask_question") as ask,
                patch(
                    "builtins.input", side_effect=["  ", " What is required? ", "quit"]
                ),
                redirect_stdout(StringIO()),
            ):
                main.main()

        load.assert_called_once_with()
        ingest.assert_not_called()
        create_hybrid.assert_called_once_with(vectorstore)
        create_chain.assert_called_once_with(hybrid_retriever)
        ask.assert_called_once_with(rag_chain, "What is required?")

    def test_main_reingests_when_the_persisted_collection_is_empty(self):
        empty_vectorstore = MagicMock()
        empty_vectorstore._collection.count.return_value = 0
        populated_vectorstore = MagicMock()
        populated_vectorstore._collection.count.return_value = 12
        hybrid_retriever = object()
        rag_chain = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "chroma.sqlite3").touch()

            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True),
                patch.object(main, "CHROMA_PATH", temp_dir),
                patch.object(
                    main, "load_vectorstore", return_value=empty_vectorstore
                ) as load,
                patch.object(
                    main, "ingest_pdf", return_value=populated_vectorstore
                ) as ingest,
                patch.object(
                    main,
                    "create_hybrid_retriever",
                    return_value=hybrid_retriever,
                ) as create_hybrid,
                patch.object(
                    main,
                    "create_rag_chain",
                    return_value=rag_chain,
                ) as create_chain,
                patch("builtins.input", return_value="exit"),
                redirect_stdout(StringIO()),
            ):
                main.main()

        load.assert_called_once_with()
        ingest.assert_called_once_with()
        create_hybrid.assert_called_once_with(populated_vectorstore)
        create_chain.assert_called_once_with(hybrid_retriever)

    def test_main_ingests_when_persistent_storage_does_not_exist(self):
        vectorstore = MagicMock()
        vectorstore._collection.count.return_value = 12
        hybrid_retriever = object()
        rag_chain = object()

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True),
            patch.object(main, "CHROMA_PATH", temp_dir),
            patch.object(main, "load_vectorstore") as load,
            patch.object(main, "ingest_pdf", return_value=vectorstore) as ingest,
            patch.object(
                main,
                "create_hybrid_retriever",
                return_value=hybrid_retriever,
            ) as create_hybrid,
            patch.object(
                main,
                "create_rag_chain",
                return_value=rag_chain,
            ) as create_chain,
            patch("builtins.input", return_value="exit"),
            redirect_stdout(StringIO()),
        ):
            main.main()

        load.assert_not_called()
        ingest.assert_called_once_with()
        create_hybrid.assert_called_once_with(vectorstore)
        create_chain.assert_called_once_with(hybrid_retriever)

    def test_main_handles_greeting_without_invoking_rag_chain(self):
        vectorstore = MagicMock()
        vectorstore._collection.count.return_value = 12
        rag_chain = object()

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True),
            patch.object(main, "CHROMA_PATH", temp_dir),
            patch.object(main, "ingest_pdf", return_value=vectorstore),
            patch.object(main, "create_hybrid_retriever", return_value=object()),
            patch.object(main, "create_rag_chain", return_value=rag_chain),
            patch.object(main, "ask_question") as ask,
            patch("builtins.input", side_effect=["hello", "quit"]),
            redirect_stdout(StringIO()) as output,
        ):
            main.main()

        ask.assert_not_called()
        self.assertIn("Hello!", output.getvalue())


if __name__ == "__main__":
    unittest.main()
