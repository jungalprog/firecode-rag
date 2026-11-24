"""Test suite for the Fire Code RAG prototype."""

import os

# Prevent local .env tracing settings from making tests depend on the network.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
