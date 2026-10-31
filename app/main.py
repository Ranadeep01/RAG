import pymupdf
from fastapi import FastAPI
import re
import os
from fastapi import Body
from sqlalchemy import text

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY_EMBEDDING")

client = genai.Client(api_key=api_key)

app = FastAPI()

from sqlalchemy import create_engine, text
import os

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

def extract_text_from_pdf(pdf_path):
    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document):
        text = page.get_text()

        pages.append({
            "page_number": page_number + 1,
            "text": text
        })

    document.close()

    return pages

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

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )

    return response.text

@app.get("/extract")
def extract_pdf():
    pdf_path = "data/Ranadeep_Bashetty_Resume.pdf"

    pages = extract_text_from_pdf(pdf_path)
    print("Done with page extraction")

    full_text = ''
    for page in pages:
        full_text += page['text']

    cleaned_text = clean_text(full_text)

    chunks = chunk_text(cleaned_text)
    print("Done with chuking")

    embedding_mapping = {}
    for chunk in chunks:
        embedding = generate_embedding(chunk)
        embedding_mapping[chunk] = embedding
        insert_embedding(
            chunk_text=chunk,
            embedding=embedding,
        )
    print("Done with Chunk mapping")

    return {
        "total_pages": len(pages),
        # "pages": pages,
        'chunks_length': len(chunks),
        # 'chunks': chunks,
        'embedded_res': embedding_mapping
    }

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
        LIMIT 2
    """)

    # 5. Execute the query
    with engine.connect() as connection:
        result = connection.execute(
            query,
            {
                "query_embedding": query_vector
            }
        )

        # 6. Convert database rows into dictionaries
        results = [dict(row._mapping) for row in result]

        ans = generate_answer(results, q)

    # 7. Return the retrieved chunks
    return {
        "question": q,
        "results": results,
        "ans": ans
    }