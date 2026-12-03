from app.embeddings import Embedder
from app.llm import GroqClient, Message
from app.vector_store import RetrievedChunk, VectorStore

MAX_CHUNK_CHARS = 1500
MAX_HISTORY_MESSAGE_CHARS = 500

REWRITE_PROMPT = (
    "Rewrite the user's latest message as a standalone question that makes sense without "
    "the conversation. Resolve pronouns like 'it' or 'they'. If it is already standalone, "
    "return it unchanged. Reply with the question only."
)

NO_DOCUMENTS_REPLY = "I don't have any documents to search yet. Upload one with POST /ingest."

ANSWER_PROMPT = (
    "You are a helpful assistant answering questions about the user's uploaded documents. "
    "Use only the context below. If the answer is not in the context, say you couldn't find "
    "it in the documents. Keep answers short and cite sources like [1], [2]."
)


def format_history(history: list[dict[str, str]]) -> str:
    lines = []
    for msg in history:
        content = msg["content"][:MAX_HISTORY_MESSAGE_CHARS]
        lines.append(f"{msg['role']}: {content}")
    return "\n".join(lines)


def rewrite_question(llm: GroqClient, question: str, history: list[dict[str, str]]) -> str:
    """Turn a follow-up like 'how long is it?' into 'how long is the internship?'.

    Skips the LLM call for the first message since there's nothing to resolve.
    """
    if not history:
        return question
    messages: list[Message] = [
        {"role": "system", "content": REWRITE_PROMPT},
        {
            "role": "user",
            "content": f"Conversation:\n{format_history(history)}\n\nLatest message: {question}",
        },
    ]
    rewritten = llm.chat(messages, temperature=0).strip().strip('"')
    return rewritten or question


def build_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(f"[{i}] (from {chunk.filename})\n{chunk.text[:MAX_CHUNK_CHARS]}")
    return "\n\n".join(parts)


def answer_question(
    llm: GroqClient,
    embedder: Embedder,
    store: VectorStore,
    question: str,
    history: list[dict[str, str]],
    top_k: int,
) -> tuple[str, list[RetrievedChunk], str]:
    """Rewrite -> retrieve -> generate. Returns (answer, chunks used, standalone question)."""
    standalone = rewrite_question(llm, question, history)
    chunks = store.search(embedder.embed_one(standalone), top_k)

    if not chunks:
        return NO_DOCUMENTS_REPLY, [], standalone

    messages: list[Message] = [
        {"role": "system", "content": f"{ANSWER_PROMPT}\n\nContext:\n{build_context(chunks)}"},
    ]

    for msg in history:
        content = msg["content"][:MAX_HISTORY_MESSAGE_CHARS]
        messages.append({"role": msg["role"], "content": content})
    messages.append({"role": "user", "content": standalone})

    answer = llm.chat(messages)
    answer = answer.replace("【", "[").replace("】", "]")
    return answer, chunks, standalone
