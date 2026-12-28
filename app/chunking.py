CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def create_chunks(text: str) -> list[dict[str, object]]:
    if not text.strip():
        return []

    chunks: list[dict[str, object]] = []
    start = 0
    step = CHUNK_SIZE - CHUNK_OVERLAP

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(
            {
                "index": len(chunks),
                "text": text[start:end],
                "start": start,
                "end": end,
            }
        )
        if end == len(text):
            break
        start += step

    return chunks
