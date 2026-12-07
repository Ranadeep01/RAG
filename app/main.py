import pymupdf
from fastapi import FastAPI, File, UploadFile
import logging
import re
import os
import tempfile
from threading import Lock
from fastapi import Body
from sqlalchemy import text

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY_EMBEDDING")

client = genai.Client(api_key=api_key)

app = FastAPI()

from sqlalchemy import create_engine, text
import os

logger = logging.getLogger(__name__)

_ocr = None
_ocr_lock = Lock()
_reranker = None
_reranker_lock = Lock()

DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")

DATABASE_URL = (
    f"postgresql://{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

engine = create_engine(DATABASE_URL)


def _env_int(name: str, default: int) -> int:
    try:
        return max(int(os.getenv(name, str(default))), 1)
    except ValueError:
        logger.warning("Invalid integer for %s; using default %d", name, default)
        return default


RERANK_TOP_K = _env_int("RERANK_TOP_K", 10)
RERANK_TOP_N = min(_env_int("RERANK_TOP_N", 5), RERANK_TOP_K)
RERANK_MODEL_NAME = os.getenv(
    "RERANK_MODEL_NAME",
    "ms-marco-TinyBERT-L-2-v2",
)
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite")
GENERATION_FALLBACK_MODEL = os.getenv(
    "GENERATION_FALLBACK_MODEL",
    "gemini-3.8-flash",
)


def get_reranker():
    print('reRanking started...')
    global _reranker

    with _reranker_lock:
        if _reranker is None:
            from flashrank import Ranker

            logger.info("Loading reranker model: %s", RERANK_MODEL_NAME)
            _reranker = Ranker(
                model_name=RERANK_MODEL_NAME,
                max_length=256,
            )
            logger.info("Reranker initialized and ready for reuse")

    return _reranker


@app.on_event("startup")
def initialize_reranker():
    get_reranker()


def get_ocr():
    global _ocr

    with _ocr_lock:
        if _ocr is None:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            # On Windows, PaddleOCR's default Paddle inference backend can
            # terminate the process during inference. ONNX Runtime with the
            # mobile models is more stable for this CPU-only service.
            from paddleocr import PaddleOCR

            logger.info("Initializing PaddleOCR on CPU with oneDNN disabled")
            _ocr = PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_recognition_model_name="PP-OCRv5_mobile_rec",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                device="cpu",
                engine="onnxruntime",
            )
            logger.info("PaddleOCR initialized and ready for reuse")

    return _ocr


def open_pdf(pdf_source: str | bytes):
    if isinstance(pdf_source, bytes):
        return pymupdf.open(stream=pdf_source, filetype="pdf")
    return pymupdf.open(pdf_source)


def document_requires_ocr(pdf_source: str | bytes) -> bool:
    logger.info("Starting document OCR requirement check")
    with open_pdf(pdf_source) as document:
        page_count = document.page_count
        pages_without_text = [
            page_number
            for page_number, page in enumerate(document, start=1)
            if not page.get_text().strip()
        ]

    requires_ocr = bool(pages_without_text)
    logger.info(
        "Completed OCR requirement check: pages=%d, pages_without_text=%d, requires_ocr=%s",
        page_count,
        len(pages_without_text),
        requires_ocr,
    )
    return requires_ocr


def extract_text_from_pdf(pdf_source: str | bytes):
    logger.info("Starting native PDF text extraction")
    pages = []

    with open_pdf(pdf_source) as document:
        for page_number, page in enumerate(document):
            page_text = page.get_text()

            pages.append({
                "page_number": page_number + 1,
                "text": page_text
            })

    logger.info("Completed native PDF text extraction: pages=%d", len(pages))
    return pages


def extract_text_from_pdf_with_ocr(pdf_source: str | bytes):
    logger.info("Starting PaddleOCR text extraction")
    ocr = get_ocr()
    pages = []

    with open_pdf(pdf_source) as document, tempfile.TemporaryDirectory() as temp_dir:
        import cv2

        for page_number, page in enumerate(document):
            page_text = page.get_text()
            if not page_text.strip():
                logger.info("Starting OCR for PDF page %d", page_number + 1)
                image_path = os.path.join(temp_dir, f"page_{page_number + 1}.png")
                page.get_pixmap(dpi=150).save(image_path)

                # Pass decoded pixels instead of the filename. PaddleOCR's
                # Windows path loader can crash before returning an error.
                image = cv2.imread(image_path)
                if image is None:
                    raise RuntimeError(f"Could not read rendered PDF page: {image_path}")

                ocr_results = list(ocr.predict(image))
                recognized_text = []
                for result in ocr_results:
                    result_data = result.json
                    if callable(result_data):
                        result_data = result_data()
                    recognized_text.extend(
                        text
                        for text in result_data.get("res", {}).get("rec_texts", [])
                        if text
                    )
                page_text = "\n".join(recognized_text)
                logger.info("Completed OCR for PDF page %d", page_number + 1)

            pages.append({
                "page_number": page_number + 1,
                "text": page_text
            })

    logger.info("Completed PaddleOCR text extraction: pages=%d", len(pages))
    return pages


def extract_text_from_document(pdf_source: str | bytes):
    requires_ocr = document_requires_ocr(pdf_source)
    if requires_ocr:
        logger.info("Document requires OCR; selecting PaddleOCR extraction")
        return extract_text_from_pdf_with_ocr(pdf_source)
    logger.info("Document does not require OCR; selecting native PDF extraction")
    return extract_text_from_pdf(pdf_source)


def clean_text(text: str) -> str:
    # Replace newline characters with a space
    text = text.replace("\n", " ")

    # Replace carriage return
    text = text.replace("\r", " ")

    # Replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text

def chunk_text(text, chunk_size=500, overlap=100):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start = end - overlap

    return chunks

def insert_embedding(chunk_text, embedding):
    query = text("""
        INSERT INTO embeddings (chunk_text, embedding)
        VALUES (:chunk_text, :embedding)
    """)

    with engine.begin() as connection:
        connection.execute(
            query,
            {
                "chunk_text": chunk_text,
                "embedding": embedding,
            }
        )

def generate_embedding(text: str):
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text
    )

    return result.embeddings[0].values

def generate_answer(data: str, question: str):
    prompt = f"""
        You are a helpful assistant answering questions using the provided context.

        Context:
        {data}

        Question:
        {question}

        Instructions:
        - Answer the question using the context provided.
        - Do not make up information.
        - If the answer cannot be found in the context, say "I don't know based on the provided context."
        """

    try:
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
    except (genai_errors.ServerError, genai_errors.ClientError) as exc:
        if getattr(exc, "status_code", None) not in (404, 503):
            raise

        if GENERATION_FALLBACK_MODEL == GENERATION_MODEL:
            raise

        logger.warning(
            "Generation model %s is unavailable; retrying with %s",
            GENERATION_MODEL,
            GENERATION_FALLBACK_MODEL,
        )
        response = client.models.generate_content(
            model=GENERATION_FALLBACK_MODEL,
            contents=prompt,
        )

    return response.text


def rerank_results(question: str, results: list[dict]) -> list[dict]:
    from flashrank import RerankRequest

    passages = [
        {
            "id": result["id"],
            "text": result["chunk_text"],
        }
        for result in results
    ]

    reranked = get_reranker().rerank(
        RerankRequest(query=question, passages=passages)
    )
    results_by_id = {result["id"]: result for result in results}

    return [
        results_by_id[ranked["id"]]
        for ranked in reranked[:RERANK_TOP_N]
        if ranked["id"] in results_by_id
    ]

@app.get('/check-health')
def check_health():
    try:
        return 'Hey I am Fine!!'
    except:
        return 'Start the server!!'

def process_pdf(pdf_source: str | bytes):
    logger.info("Starting PDF processing")
    pages = extract_text_from_document(pdf_source)
    logger.info("PDF text extraction complete")

    full_text = ''
    for page in pages:
        full_text += page['text']

    cleaned_text = clean_text(full_text)

    chunks = chunk_text(cleaned_text)
    logger.info("Text chunking complete: chunks=%d", len(chunks))

    embedding_mapping = {}
    for chunk in chunks:
        embedding = generate_embedding(chunk)
        embedding_mapping[chunk] = embedding
        insert_embedding(
            chunk_text=chunk,
            embedding=embedding,
        )
    logger.info("Embedding generation and insertion complete: chunks=%d", len(chunks))
    logger.info("PDF processing completed")

    return {
        "total_pages": len(pages),
        # "pages": pages,
        'chunks_length': len(chunks),
        # 'chunks': chunks,
        'embedded_res': embedding_mapping
    }

@app.post("/extract")
def extract_uploaded_pdf(file: UploadFile = File(...)):
    logger.info("Received PDF upload: filename=%s", file.filename)
    pdf_content = file.file.read()
    logger.info(
        "Finished reading uploaded PDF: filename=%s, bytes=%d",
        file.filename,
        len(pdf_content),
    )
    try:
        result = process_pdf(pdf_content)
    except Exception:
        logger.exception("PDF processing failed: filename=%s", file.filename)
        raise
    logger.info("PDF upload processing completed: filename=%s", file.filename)
    return result

@app.get('/test-embedding')
def test_embedding():
    text = 'My name is ranadeep'
    embedded_res = generate_embedding(text)
    return {
        'embeddings': embedded_res
    }

@app.post('/question')
def question(body: dict = Body(...)):

    # 1. Get question from request body
    q = body['q']

    # 2. Convert question into a 3072-dimensional embedding
    q_embedding = generate_embedding(q)

    # 3. Convert Python list into pgvector format
    query_vector = "[" + ",".join(map(str, q_embedding)) + "]"

    # 4. Search PostgreSQL for the most similar chunks
    query = text("""
        SELECT
            id,
            chunk_text,
            page_number,
            embedding <=> CAST(:query_embedding AS vector) AS distance
        FROM embeddings
        ORDER BY embedding <=> CAST(:query_embedding AS vector)
            LIMIT :top_k
    """)

    # 5. Execute the query
    with engine.connect() as connection:
        result = connection.execute(
            query,
            {
                "query_embedding": query_vector,
                "top_k": RERANK_TOP_K,
            }
        )

        # 6. Convert database rows into dictionaries and rerank candidates
        results = [dict(row._mapping) for row in result]
        results = rerank_results(q, results)

        ans = generate_answer(results, q)

    # 7. Return the retrieved chunks
    return {
        "question": q,
        "results": results,
        "ans": ans
    }
