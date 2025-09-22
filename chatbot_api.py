# chatbot_api.py
# This file provides a separate API endpoint for the chatbot.

from flask import Flask, request, jsonify
import os
import requests
import json
import numpy as np
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)

# Initialize the model for semantic search
rag_model = SentenceTransformer('all-MiniLM-L6-v2')

# API Key for the LLM. Leave as an empty string. The system will provide it at runtime.
API_KEY = ""
API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent"

# A simple dictionary to store document text for the current session.
# In a real-world app, this would be a more robust database.
session_documents = {}

def get_llm_response(prompt):
    """
    Sends a request to the LLM API to get a generated response.
    """
    headers = {
        'Content-Type': 'application/json'
    }
    payload = {
        "contents": [{"parts": [{"text": prompt}]}]
    }

    try:
        response = requests.post(f"{API_URL}?key={API_KEY}", headers=headers, data=json.dumps(payload))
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

@app.route('/start_chat', methods=['POST'])
def start_chat():
    """
    Receives the document text and stores it in the session to start a chat.
    """
    data = request.json
    doc_id = 'session1'  # Using a static ID for this example
    session_documents[doc_id] = data.get('text', '')
    return jsonify({"status": "success", "message": "Chat session started."})

@app.route('/chat', methods=['POST'])
def chat():
    """
    Receives a user question and returns a response from the RAG chatbot.
    """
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
    You are a legal assistant. Answer the user's question only based on the provided document text. 
    Do not use any external knowledge. If the answer is not in the text, say "I cannot find the answer in the document."

    Document Text:
    {relevant_text}

    User Question:
    {question}

    Answer:
    """
    
    answer = get_llm_response(prompt)
    return jsonify({"answer": answer})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7861))
    app.run(host="0.0.0.0", port=port, debug=True)
