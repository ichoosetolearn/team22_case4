import re
from razdel import sentenize

def get_paragraphs_and_sentences(text: str) -> list[str]:
    raw_paragraphs = re.split(r'\n', text)
    paragraphs = []

    for p in raw_paragraphs: 
        if (
            re.match(r'^[A-ZА-Я0-9]', p.strip()) 
            and (
                len(paragraphs) == 0
                or paragraphs[len(paragraphs) - 1].strip()[-1] == '.' 
            )
        ):
            paragraphs.append(p)
        else:
            paragraphs[len(paragraphs) - 1] += '\n' + p

    sentences = [
        list(sentenize(paragraph)) for paragraph in paragraphs
    ]

    return paragraphs, sentences

def chunk_text(text: str, doc_id: str, chunk_size: int = 500, overlap: int = 50) -> list[dict]:
    if not text:
        return []

    chunks: list[dict] = []
    idx = 0

    paragraphs, sentences = get_paragraphs_and_sentences(text)
    joiner = '\n'
    pieces = []
    paragraph_idx = 0

    while paragraph_idx < len(paragraphs):
        piece = paragraphs[paragraph_idx]

        if len(piece) <= chunk_size:
            while paragraph_idx + 1 < len(paragraphs) and len(piece) <= chunk_size and len(paragraphs[paragraph_idx+1]) <= chunk_size:
                piece += joiner + paragraphs[paragraph_idx+1]
                paragraph_idx += 1

            chunks.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": f"{doc_id}-{idx}",
                    "text": piece,
                    "position": idx,
                }
            )

            idx += 1

        else:
            sentence_idx = 0

            while sentence_idx < len(sentences[paragraph_idx]):
                piece = sentences[paragraph_idx][sentence_idx].text

                while sentence_idx + 1 < len(sentences[paragraph_idx]) and len(piece) <= chunk_size and len(sentences[paragraph_idx][sentence_idx+1].text) <= chunk_size:
                    piece += joiner + sentences[paragraph_idx][sentence_idx+1].text
                    sentence_idx += 1

                sentence_idx_adv = sentence_idx
                sentence_idx += 1

                if sentence_idx >= len(sentences[paragraph_idx]):
                    while len(piece) <= chunk_size and len(sentences[paragraph_idx][sentence_idx_adv-1].text) <= chunk_size:
                        piece = sentences[paragraph_idx][sentence_idx_adv-1].text + joiner + piece
                        sentence_idx_adv -= 1

                chunks.append(
                    {
                        "doc_id": doc_id,
                        "chunk_id": f"{doc_id}-{idx}",
                        "text": piece,
                        "position": idx,
                    }
                )

                idx += 1

        paragraph_idx += 1

    return chunks
