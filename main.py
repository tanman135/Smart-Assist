# main.py
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
import os, re, torch, unicodedata
from sentence_transformers import SentenceTransformer, util
from docx import Document
from typing import List
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------------------
# FastAPI setup
# ---------------------------
app = FastAPI()
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
chat_history_file = "chat_history.txt"
templates = Jinja2Templates(directory="templates")

# ---------------------------
# Device setup
# ---------------------------
DEVICE = 0 if torch.cuda.is_available() else -1
device_str = "cuda" if DEVICE == 0 else "cpu"
print(f"Using device: {device_str} (DEVICE={DEVICE})")

# ---------------------------
# Models
# ---------------------------
EMBEDDER_MODEL = "all-MiniLM-L6-v2"
embedder = SentenceTransformer(EMBEDDER_MODEL)
print(f"Embedder model loaded: {EMBEDDER_MODEL}")

# Local summarization model (Hugging Face)
SUMMARIZER_MODEL = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(SUMMARIZER_MODEL)
summarizer = AutoModelForSeq2SeqLM.from_pretrained(SUMMARIZER_MODEL).to(device_str)
print(f"Summarizer model loaded: {SUMMARIZER_MODEL}")

stored_text: str = ""

# ---------------------------
# Helper Functions
# ---------------------------
def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{2,}', '\n', text)
    lines = [ln.strip() for ln in text.splitlines()]
    cleaned = []
    for ln in lines:
        if not ln:
            continue
        if re.match(r'^(page\s*)?\d+(\s*/\s*\d+)?$', ln.strip(), flags=re.I):
            continue
        if len(ln.split()) < 3:
            continue
        cleaned.append(ln)
    return "  ".join(cleaned)

def read_file(filepath: str) -> str:
    text = ""
    filepath = filepath.lower()
    try:
        if filepath.endswith(".pdf"):
            import pdfplumber
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        elif filepath.endswith(".docx"):
            doc = Document(filepath)
            text = "\n".join([p.text for p in doc.paragraphs])
        elif filepath.endswith((".txt", ".csv")):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            print(f"⚠️ Unsupported file type: {filepath}")
    except Exception as e:
        print(f"⚠️ Error reading file {filepath}: {e}")
    return clean_text(text)

def chunk_text_overlap(text: str, chunk_chars: int = 3000, overlap_chars: int = 300) -> List[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_chars
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap_chars
    return chunks

def retrieve_best_chunk(question: str, chunks: List[str]) -> str:
    if not chunks:
        return ""
    q_emb = embedder.encode(question, convert_to_tensor=True)
    chunk_embs = embedder.encode(chunks, convert_to_tensor=True)
    scores = util.cos_sim(q_emb, chunk_embs)[0]
    best_idx = int(torch.argmax(scores).cpu().numpy())
    return chunks[best_idx]

def summarize_text_local(text: str, max_length=200) -> str:
    """Summarize text using local Hugging Face T5 model."""
    inputs = tokenizer.encode("summarize: " + text, return_tensors="pt", truncation=True, max_length=1024).to(device_str)
    summary_ids = summarizer.generate(inputs, max_length=max_length, min_length=50, length_penalty=2.0, num_beams=4, early_stopping=True)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

def answer_question_local(question: str, context: str) -> str:
    """Simple rule-based answer using context chunk."""
    # For now, just return the best matching chunk
    return context if context else "Sorry, I could not find an answer in the document."

def save_chat(role: str, message: str):
    with open(chat_history_file, "a", encoding="utf-8") as f:
        f.write(f"{role.upper()}: {message}\n")

def sanitize_filename(filename: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_.-]', '_', filename)

# ---------------------------
# Routes
# ---------------------------
@app.get("/")
def index(request: Request):
    try:
        with open(chat_history_file, "r", encoding="utf-8") as f:
            chat_history = f.read()
    except FileNotFoundError:
        chat_history = "No history yet."
    return templates.TemplateResponse("dashboard.html", {"request": request, "history": chat_history})

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global stored_text
    MAX_SIZE_MB = 10
    filename = sanitize_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    try:
        contents = await file.read()
        size_mb = len(contents) / (1024 * 1024)
        if size_mb > MAX_SIZE_MB:
            return JSONResponse({"error": f"File too large ({size_mb:.2f} MB). Limit is {MAX_SIZE_MB} MB."}, status_code=400)
        with open(filepath, "wb") as f:
            f.write(contents)

        stored_text = read_file(filepath)
        if not stored_text.strip():
            return JSONResponse({"error": "Failed to extract text from file."}, status_code=400)

        return {"filepath": filepath}

    except Exception as e:
        return JSONResponse({"error": f"Error during upload: {str(e)}"}, status_code=500)

@app.post("/summarize")
async def summarize_route(filepath: str = Form(...)):
    global stored_text
    if not stored_text:
        stored_text = read_file(filepath)
    summary = summarize_text_local(stored_text)
    return {"summary": summary}

@app.post("/chat")
async def chat(request: Request):
    global stored_text
    data = await request.json()
    message = data.get("message", "").strip()
    if not message:
        return JSONResponse({"error": "Empty question"}, status_code=400)
    if not stored_text:
        return JSONResponse({"error": "No document uploaded yet!"}, status_code=400)

    chunks = chunk_text_overlap(stored_text)
    best_context = retrieve_best_chunk(message, chunks)
    answer = answer_question_local(message, best_context)
    save_chat("user", message)
    save_chat("bot", answer)
    return {"reply": answer}

@app.get("/history")
async def get_history():
    try:
        with open(chat_history_file, "r", encoding="utf-8") as f:
            history = f.read()
    except FileNotFoundError:
        history = "No history yet."
    return {"history": history}