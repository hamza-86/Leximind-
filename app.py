# app.py
from flask import Flask, render_template, request, jsonify
import io
import os
import gc
import gdown
import joblib
import pdfplumber
import numpy as np
from sentence_transformers import util, SentenceTransformer
import PyPDF2
from werkzeug.exceptions import RequestEntityTooLarge
import requests
import json
import summarizer
from dotenv import load_dotenv

# -------- CONFIG ----------
app = Flask(__name__)
# set max upload size (bytes) — here 10 MB (adjust as needed)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024

# API Key for the LLM. The system will provide it at runtime.
API_KEY = os.getenv("API_KEY") # ⬅️ Change this line
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent"

# A simple dictionary to store document text for the current session.
# In a real-world app, this would be a more robust database.
session_documents = {}

# Initialize the model for semantic search
rag_model = SentenceTransformer('all-MiniLM-L6-v2')


# -------- Helpers ----------
def download_and_load(file_id, local_path):
    """Download from Google Drive (if not exists) and load pickle file."""
    url = f"https://drive.google.com/uc?id={file_id}"
    if not os.path.exists(local_path):
        gdown.download(url, local_path, quiet=False)
    return joblib.load(local_path)

def read_pdf_from_bytes(file_bytes):
    """
    Extract text from PDF bytes without saving to disk.
    Tries pdfplumber first, falls back to PyPDF2 if needed.
    """
    text_pages = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                txt = page.extract_text()
                if txt:
                    text_pages.append(txt)
        if text_pages:
            return "\n".join(text_pages)
    except Exception:
        pass

    # fallback to PyPDF2
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        for page in reader.pages:
            txt = page.extract_text()
            if txt:
                text_pages.append(txt)
        return "\n".join(text_pages)
    except Exception as e:
        return f"[ERROR] Could not extract PDF text: {e}"
        
def get_llm_response(prompt):
    """
    Sends a request to the LLM API to get a generated response.
    """
    headers = {
        'Content-Type': 'application/json'
    }
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}] # This is the key change
    }

    try:
        # Correctly format the URL
        full_url = f"{API_URL}?key={API_KEY}"
        response = requests.post(full_url, headers=headers, data=json.dumps(payload))
        response.raise_for_status()
        data = response.json()
        return data['candidates'][0]['content']['parts'][0]['text']
    except requests.exceptions.RequestException as e:
        return f"Sorry, I encountered an API error: {e}"
    except (KeyError, IndexError):
        return "Sorry, I couldn't generate a valid response."

def create_document_chunks(text):
    """
    Splits the full document text into smaller, manageable chunks.
    This is essential for a RAG system.
    """
    # A simple splitting method by paragraph
    return [p.strip() for p in text.split('\n\n') if p.strip()]

def find_relevant_chunks(question, document_chunks):
    """
    Finds the most relevant chunks of text from the document based on the user's question.
    """
    question_embedding = rag_model.encode(question, convert_to_tensor=True)
    document_embeddings = rag_model.encode(document_chunks, convert_to_tensor=True)
    
    # Calculate cosine similarity
    cosine_scores = util.cos_sim(question_embedding, document_embeddings)[0]
    
    # Get the top 3 most relevant chunks
    top_chunk_indices = np.argsort(-cosine_scores)[:3]
    
    relevant_chunks = [document_chunks[i] for i in top_chunk_indices]
    return " ".join(relevant_chunks)


# -------- Load models / data once ----------
judgment_texts = download_and_load("1vAA2spJ-AzHhBqs-gl6gL5_wDk22a5VW", "judgment_texts.pkl")
model = download_and_load("1-pje6HUuprf19yGIbJQA7MNwPNGqTkF0", "model.pkl")
case_names = download_and_load("1_IZQmTuucallXvQaeLM8P9q0co79_JD6", "case_names.pkl")
embeddings = download_and_load("1molCaZLasdsSMqqskRIcHnmnpQWfAupF", "embeddings.pkl")
modellog = download_and_load("1XALJYnXhZB9gXdjAgz8y_I852CpYt-eg", "modellog.pkl")


# -------- Routes ----------
@app.route("/", methods=["GET", "POST"])
def index():
    results = None
    predicted_category = None
    summary = None
    chatbox_visible = False
    
    if request.method == "POST":
        input_text = request.form.get("text_input", "").strip()

        pdf_bytes = None
        if not input_text:
            # check for file in request
            uploaded = request.files.get("file")
            if not uploaded or uploaded.filename == "":
                return "❌ No input provided (paste text or upload a PDF).", 400

            # optional: strictly allow only .pdf extension
            if not uploaded.filename.lower().endswith(".pdf"):
                return "❌ Only PDF files are allowed.", 400

            # read file into memory (no saving)
            pdf_bytes = uploaded.read()
            if not pdf_bytes:
                return "❌ Uploaded file is empty.", 400

            # extract text from bytes
            input_text = read_pdf_from_bytes(pdf_bytes)
        
        # get text after "JUDGMENT" if present
        start_index = input_text.find("JUDGMENT")
        text = input_text[start_index:] if start_index != -1 else input_text
        
        # Call the summarizer
        summary = summarizer.get_summary(text)

        # predicted category
        predicted_category = modellog.predict([text])[0]

        # semantic search - top 5
        query_embedding = model.encode(text, convert_to_tensor=True)
        cos_scores = util.cos_sim(query_embedding, embeddings)[0]
        top_results = np.argsort(-cos_scores)[:5]

        results = []
        for idx in top_results:
            results.append({
                "case": case_names[idx],
                "score": float(cos_scores[idx]),
                "preview": judgment_texts[idx][:500]
            })

        # Store the document text for the chat session
        doc_id = 'session1'
        session_documents[doc_id] = text
        chatbox_visible = True

        # ********** PRIVACY: clean up large objects ASAP **********
        try:
            # remove sensitive text / bytes references
            del input_text
            del text
            if 'pdf_bytes' in locals():
                del pdf_bytes
            gc.collect()
        except Exception:
            pass

    # Pass the summary and chatbox_visible flag to the template
    return render_template("index.html", results=results, category=predicted_category, summary=summary, chatbox_visible=chatbox_visible)

# New route to handle chatbot requests from the frontend
@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    question = data.get('question')
    doc_id = 'session1'

    document_text = session_documents.get(doc_id)
    if not document_text:
        return jsonify({"answer": "Please submit a document first to start the chat."})
    
    document_chunks = create_document_chunks(document_text)
    relevant_text = find_relevant_chunks(question, document_chunks)
    
    # Construct the augmented prompt for the LLM
    prompt = f"""
    You are a knowledgeable legal assistant. Use the provided document as the primary source of information. If the answer is not in the document, use your general knowledge and search tools to provide a helpful and comprehensive response.
    
    Document Text:
    {relevant_text}
    
    User Question:
    {question}
    
    Answer:
    """
    
    answer = get_llm_response(prompt)
    return jsonify({"answer": answer})

# handle oversized uploads
@app.errorhandler(RequestEntityTooLarge)
def handle_over_max(e):
    return "Uploaded file is too large. Max size allowed is 10 MB.", 413

# -------- Run ----------
'''if __name__ == "__main__":
    app.run(debug=True)'''

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))  # HF Spaces uses PORT env variable
    app.run(host="0.0.0.0", port=port)
