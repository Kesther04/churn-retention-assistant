"""Playbook retrieval: chunking, embedding and similarity search."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Dict, List, Union

from chromadb.config import Settings
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLAYBOOKS_DIR = PROJECT_ROOT / "playbooks"
CHROMA_DB_DIR = PROJECT_ROOT / "chroma_db"
# Kept in the project: the library default is /tmp, which is cleared on reboot
# and forces the model to be downloaded again.
EMBEDDING_CACHE_DIR = PROJECT_ROOT / ".cache" / "fastembed"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
# Bump when chunking or embedding settings change, so the index is rebuilt.
INDEX_VERSION = "3"

_vectorstore_lock = Lock()
_vectorstores: Dict[tuple, Chroma] = {}


@lru_cache(maxsize=1)
def get_embedding_function() -> FastEmbedEmbeddings:
    """Fast, local ONNX embeddings, loaded once per process."""
    return FastEmbedEmbeddings(
        model_name=EMBEDDING_MODEL, cache_dir=str(EMBEDDING_CACHE_DIR)
    )


def _playbook_files(playbooks_dir: Union[str, Path]) -> List[Path]:
    path = Path(playbooks_dir)
    files = sorted(path.glob("**/*.md"))
    if not files:
        raise FileNotFoundError(f"No playbooks found in: {path}")
    return files


def load_and_chunk_playbooks(playbooks_dir: Union[str, Path] = PLAYBOOKS_DIR) -> List[Document]:
    """Splits playbooks into chunks large enough to keep a short playbook whole.

    Separating a playbook's risk context from its action plan lets the agent see one
    without the other, which leads it to make up the missing offers.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500, chunk_overlap=150, separators=["\n## ", "\n\n", "\n", " ", ""]
    )
    chunks: List[Document] = []
    for file in _playbook_files(playbooks_dir):
        text = file.read_text(encoding="utf-8").strip()
        title = text.splitlines()[0] if text else ""
        for part in splitter.split_text(text):
            # Repeat the title in every chunk so each one is findable by topic.
            content = part if part.startswith(title) else f"{title}\n{part}"
            chunks.append(Document(page_content=content, metadata={"source": file.name}))
    return chunks


def _collection_name(playbooks_dir: Union[str, Path]) -> str:
    """Names the collection after the playbook contents, so edits trigger a re-index."""
    digest = hashlib.sha256(f"{INDEX_VERSION}:{EMBEDDING_MODEL}".encode())
    for file in _playbook_files(playbooks_dir):
        digest.update(file.name.encode() + b"\0" + file.read_bytes() + b"\0")
    return f"playbooks-{digest.hexdigest()[:16]}"


def build_or_load_vectorstore(
    playbooks_dir: Union[str, Path] = PLAYBOOKS_DIR,
    persist_dir: Union[str, Path] = CHROMA_DB_DIR,
    force_rebuild: bool = False,
) -> Chroma:
    """Returns the playbook index, building it if it is missing, incomplete or outdated."""
    name = _collection_name(playbooks_dir)
    key = (str(persist_dir), name)

    with _vectorstore_lock:
        if key in _vectorstores and not force_rebuild:
            return _vectorstores[key]

        store = Chroma(
            collection_name=name,
            persist_directory=str(persist_dir),
            embedding_function=get_embedding_function(),
            client_settings=Settings(
                anonymized_telemetry=False,
                is_persistent=True,
                persist_directory=str(persist_dir),
            ),
        )
        chunks = load_and_chunk_playbooks(playbooks_dir)
        if force_rebuild or len(store.get(include=[])["ids"]) != len(chunks):
            # Fixed ids make this an upsert, so repeating it never adds duplicates.
            store.add_documents(chunks, ids=[f"chunk-{i}" for i in range(len(chunks))])

        _vectorstores[key] = store
        return store


def query_retention_playbooks(
    query: str, k: int = 3, persist_dir: Union[str, Path] = CHROMA_DB_DIR
) -> List[Dict[str, Union[str, int]]]:
    vectorstore = build_or_load_vectorstore(persist_dir=persist_dir)
    return [
        {
            "rank": idx,
            "content": doc.page_content,
            "source": doc.metadata.get("source", "Unknown Playbook"),
        }
        for idx, doc in enumerate(vectorstore.similarity_search(query, k=k), 1)
    ]


def generate_retention_strategy(customer_profile: dict, churn_probability: float) -> str:
    query = (
        f"Customer profile: Contract={customer_profile.get('Contract')}, "
        f"PaymentMethod={customer_profile.get('PaymentMethod')}, "
        f"MonthlyCharges=${customer_profile.get('MonthlyCharges')}, "
        f"Tenure={customer_profile.get('Tenure')} months. "
        f"How to retain high churn risk customer?"
    )

    retrieved_chunks = query_retention_playbooks(query, k=3)
    context = "\n\n".join([f"--- Source: {c['source']} ---\n{c['content']}" for c in retrieved_chunks])

    llm = ChatGroq(
        model_name="openai/gpt-oss-20b",
        temperature=0.2,
        timeout=30,
        max_retries=2,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert customer success retention strategist for a telecommunications firm."),
        ("user", """A customer has a high churn probability of {churn_risk}%.

Customer Profile:
{customer_data}

Playbook Context:
{playbook_context}

Provide:
1. Concise 2-sentence risk diagnosis.
2. 2 specific retention strategies tailored to their contract/payment method.
3. Suggest a specific talk track or offer script for the retention agent.""")
    ])

    chain = prompt | llm
    response = chain.invoke({
        "churn_risk": round(churn_probability * 100, 1),
        "customer_data": str(customer_profile),
        "playbook_context": context,
    })

    return response.content
