# Fire Code RAG

A command-line retrieval-augmented generation (RAG) assistant for exploring
the 2019 Revised Implementing Rules and Regulations of the Fire Code of the
Philippines (Republic Act No. 9514).

The project combines semantic search and BM25 keyword search, then asks an
OpenAI model to answer from the retrieved passages with page-level citations.

> [!WARNING]
> This is an early-stage educational project, not legal, engineering, or fire
> safety advice. Verify every answer against current official Bureau of Fire
> Protection (BFP) publications and consult a qualified professional when
> safety or compliance decisions are involved.

## How it works

```text
PDF -> text chunks -> OpenAI embeddings -> local Chroma database
                                      |
Question -> vector search + BM25 -> rank fusion -> top passages
                                                  |
                                structured answer + citations
```

- The PDF is split into overlapping text chunks.
- OpenAI embeddings are stored in a local Chroma database.
- Queries use equal-weight vector and BM25 retrieval.
- Reciprocal rank fusion combines both result sets.
- The five highest-ranked passages are sent to the answer model.
- Answers include a confidence label and supporting page citations.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key with available usage
- The 2019 Revised IRR PDF

## Setup

1. Clone the repository and install the locked dependencies:

   ```bash
   git clone <repository-url>
   cd firecode-rag
   uv sync --locked
   ```

2. Copy the environment template:

   ```bash
   cp .env.example .env
   ```

   On PowerShell, use `Copy-Item .env.example .env`.

3. Add your OpenAI API key to `.env`:

   ```dotenv
   OPENAI_API_KEY=your-key-here
   ```

4. Create a `data/` directory, download the source document from the
   [Bureau of Fire Protection](https://bfp.gov.ph/wp-content/uploads/2019/10/RA9514-RIRR-rev-2019.pdf),
   and save it as:

   ```text
   data/fire-code.pdf
   ```

   The local PDF is excluded from Git and is not covered by this project's
   software license.

## Usage

Run the interactive CLI:

```bash
uv run python main.py
```

On the first run, the application processes the PDF, creates embeddings, and
stores them under `chroma_db/`. Later runs reuse that local database.

Ask a question at the prompt, or enter `exit` or `quit` to stop:

```text
Ask a question (or type 'exit'): How should exits be maintained?
```

## Configuration

The following variables are supported in `.env`:

| Variable             | Required | Purpose                          |
| -------------------- | -------- | -------------------------------- |
| `OPENAI_API_KEY`     | Yes      | Embeddings and answer generation |
| `LANGSMITH_TRACING`  | No       | Enables LangSmith tracing        |
| `LANGSMITH_API_KEY`  | No       | Authenticates with LangSmith     |
| `LANGSMITH_ENDPOINT` | No       | Overrides the LangSmith endpoint |
| `LANGSMITH_PROJECT`  | No       | Selects the LangSmith project    |

Never commit `.env` or API credentials.

## Cost and privacy

- Initial ingestion sends document chunks to OpenAI's embedding API and may
  incur API charges.
- Each question sends the question and retrieved context to the configured
  model provider.
- Enabling LangSmith tracing may transmit prompts, retrieved passages, model
  responses, and diagnostic metadata to LangSmith.
- Chroma data is stored locally in `chroma_db/`, which is excluded from Git.

Review the applicable provider policies before using private or sensitive
documents.

## Development

Run the test suite and linter:

```bash
uv run python -m unittest discover -v
uv run ruff check .
```

## Limitations

- Retrieval can miss relevant provisions or rank incomplete context highly.
- Model-generated answers, confidence labels, and citations can be incorrect.
- Page numbers refer to the indexed PDF and may differ between editions.
- The application currently supports one fixed source document and an
  interactive terminal interface.
- Regulations may change after the bundled or downloaded edition was issued.

## Source and licensing

The source document is the _2019 Revised Implementing Rules and Regulations of
Republic Act No. 9514_, published by the Philippine Bureau of Fire Protection.
Its terms are separate from the software's license. It is not included in this
repository; users download their own copy from the official BFP link above.

Before publishing this repository, add a software `LICENSE` covering the source
code.

## License

The source code is available under the [MIT License](LICENSE).

The Fire Code document is not included in this repository and is not covered
by the software license. Users download it separately from the official Bureau
of Fire Protection source.
