import unittest

from pydantic import ValidationError

from schemas import RAGResponse, SourceCitation


class SchemaTests(unittest.TestCase):
    def test_rag_response_builds_nested_source_citations(self):
        response = RAGResponse.model_validate(
            {
                "answer": "Install the required protection.",
                "confidence": "high",
                "sources_used": [
                    {
                        "source": "fire-code.pdf",
                        "page_number": 42,
                        "excerpt": "Required supporting text.",
                    }
                ],
            }
        )

        self.assertEqual(response.answer, "Install the required protection.")
        self.assertEqual(response.confidence, "high")
        self.assertEqual(len(response.sources_used), 1)
        self.assertIsInstance(response.sources_used[0], SourceCitation)
        self.assertEqual(response.sources_used[0].page_number, 42)

    def test_source_citation_rejects_missing_required_fields(self):
        with self.assertRaises(ValidationError):
            SourceCitation(source="fire-code.pdf", page_number=1)


if __name__ == "__main__":
    unittest.main()
