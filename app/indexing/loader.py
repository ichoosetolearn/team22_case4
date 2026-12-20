import os
from docx import Document

def load_documents(data_dir: str) -> tuple[list[dict], list[str]]:
    if not os.path.isdir(data_dir):
        data_dir_wrong = data_dir

        if os.getenv("COLAB_RELEASE_TAG"):
            data_dir = re.sub(
                r'^\.',
                r'/content',
                data_dir
            )

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data_dir not found: {data_dir_wrong}")

    docs: list[dict] = []
    errors: list[str] = []

    for fname in sorted(os.listdir(data_dir)):
        if not fname.lower().endswith(".docx"):
            continue

        if fname.startswith("~$"):  # временные файлы Word
            continue

        doc_id = fname[:-5]
        path = os.path.join(data_dir, fname)

        try:
            doc = Document(path)
            parts: list[str] = []

            for p in doc.paragraphs:
                if p.text.strip():
                    parts.append(p.text)

            for table in doc.tables:
                # print('a table was found')
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            parts.append(cell.text)

            text = "\n ".join(parts)

            if not text.strip():
                errors.append(f"{fname}: empty document")
                continue

            docs.append({"doc_id": doc_id, "text": text, "file": fname})
        except Exception as e:
            errors.append(f"{fname}: {type(e).__name__}: {e}")

    return docs, errors
