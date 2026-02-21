canopy/
├── src/canopy/
│   ├── knowledge_base/      # Document storage & retrieval
│   ├── context_engine/      # Context building & optimization  
│   ├── chat_engine/         # Chat interface & LLM integration
│   ├── server/              # FastAPI REST API server
│   ├── cli/                 # Command-line interface
│   └── tokenizer/           # Text tokenization utilities
├── tests/                   # Unit and integration tests
├── examples/                # Example notebooks and usage
├── docs/                    # Documentation
└── pyproject.toml          # Project dependencies
  from canopy.knowledge_base import KnowledgeBase
from canopy.models.data_models import Document

# Initialize knowledge base
kb = KnowledgeBase(index_name="my-index")

# Create new Pinecone index
kb.create_canopy_index()

# Connect to existing index
kb.connect()

# Upsert documents
documents = [
    Document(
        id="1",
        text="Your document text here",
        source="https://example.com/doc1",
        metadata={"category": "research"}
    )
]
kb.upsert(documents)

# Query documents
from canopy.models.data_models import Query
results = kb.query([Query(text="your search query")])
from canopy.context_engine import ContextEngine

# Initialize with knowledge base
context_engine = ContextEngine(kb)

# Query with token budget
result = context_engine.query(
    [Query(text="your question")],
    max_context_tokens=500
)

# Access formatted context
print(result.to_text())
print(f"Token count: {result.num_tokens}")
from canopy.chat_engine import ChatEngine
from canopy.models.data_models import UserMessage

# Initialize chat engine
chat_engine = ChatEngine(context_engine)

# Chat with streaming
response = chat_engine.chat(
    messages=[UserMessage(content="What is RAG?")],
    stream=False
)

print(response.choices[0].message.content)
# From server/app.py structure
from fastapi import FastAPI
from canopy.server.routes import chat, knowledge

app = FastAPI(title="Canopy RAG Server")

# Register routes
app.include_router(chat.router, prefix="/v1")
app.include_router(knowledge.router, prefix="/v1")

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}
  # CLI command structure
# canopy new - Create new index
# canopy upsert - Upload documents
# canopy start - Start server
# canopy chat - Interactive chat

# Example CLI usage in code
import click
from canopy.cli.commands import new, upsert, start, chat

@click.group()
def cli():
    """Canopy RAG Framework CLI"""
    pass

cli.add_command(new)
cli.add_command(upsert) 
cli.add_command(start)
cli.add_command(chat)
# Clone your forked repository
git clone https://github.com/YOUR_USERNAME/canopy.git
cd canopy

# Create virtual environment
python3 -m venv canopy-env
source canopy-env/bin/activate  # On Windows: canopy-env\Scripts\activate

# Install in development mode
pip install -e ".[dev]"
# config.py or .env file
import os

os.environ["PINECONE_API_KEY"] = "your-pinecone-api-key"
os.environ["OPENAI_API_KEY"] = "your-openai-api-key"
os.environ["INDEX_NAME"] = "canopy-demo"

# Optional configurations
os.environ["CANOPY_CONFIG_FILE"] = "config.yaml"
from canopy.tokenizer import Tokenizer

# Initialize global tokenizer (required before any other operations)
Tokenizer.initialize()

# Use tokenizer in your code
tokenizer = Tokenizer()
tokens = tokenizer.tokenize("Your text here")
from canopy.context_engine.context_builder import BaseContextBuilder

class CustomContextBuilder(BaseContextBuilder):
    def build(self, queries, retrieved_documents, max_tokens):
        # Custom logic to build context
        context = self._format_documents(retrieved_documents)
        return self._truncate_to_token_limit(context, max_tokens)
      from canopy.models.data_models import Query

# Query multiple topics simultaneously
queries = [
    Query(text="machine learning basics", top_k=5),
    Query(text="neural networks explained", top_k=3)
]

results = kb.query(queries)
# Run tests
pytest tests/

# Run specific test file
pytest tests/test_knowledge_base.py

# Run with coverage
pytest --cov=canopy tests/
# From the repository's Dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . .
RUN pip install -e .

CMD ["canopy", "start"]
docker build -t canopy .
docker run -p 8000:8000 canopy
