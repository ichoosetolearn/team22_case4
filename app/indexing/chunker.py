def chunk_text(text: str, doc_id: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    """Разбивает текст на перекрывающиеся фрагменты фиксированной длины."""
    if not text:
        return []
    chunks: list[dict] = []
    step = max(1, chunk_size - overlap)
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}-{idx}",
                    "text": piece,
                    "position": idx,
                }
            )
            idx += 1
        start += step
    return chunks
