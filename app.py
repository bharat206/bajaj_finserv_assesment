import os, json, math
from flask import Flask, render_template_string, request, jsonify
from openai import OpenAI

app = Flask(__name__)
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

with open("data/bfs_embeddings.json", "r", encoding="utf-8") as f:
    DOCS = json.load(f)

def cosine_similarity(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x*x for x in a))
    norm_b = math.sqrt(sum(x*x for x in b))
    return dot / (norm_a * norm_b)

def retrieve_relevant_chunks(query, top_k=5):
    emb = client.embeddings.create(model="text-embedding-3-small", input=query)
    q_emb = emb.data[0].embedding
    scored = [(cosine_similarity(q_emb, d["embedding"]), d) for d in DOCS]
    scored.sort(reverse=True, key=lambda x: x[0])
    return [d for _, d in scored[:top_k]]

def generate_answer(question, context_docs):
    context_text = "\n\n".join(
        [f"Source: {d['source']} (Page {d['page']})\n{d['text']}" for d in context_docs]
    )
    prompt = f"""You are a financial assistant for Bajaj Finserv.
Use the below context to answer accurately and cite the source and page when possible.

CONTEXT:
{context_text}

Question: {question}
Answer:""" 
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful financial assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )
    return response.choices[0].message.content

@app.route("/")
def index():
    return render_template_string("""<!DOCTYPE html>
<html>
<head>
  <title>Bajaj Finserv Q&A Chatbot</title>
  <style>
    body { font-family: Arial; margin: 40px; background: #f6f8fa; }
    .chatbox { width: 80%; margin: auto; border: 1px solid #ddd; border-radius: 10px; background: white; padding: 20px; }
    .msg { margin-bottom: 10px; }
    .user { color: blue; }
    .bot { color: green; }
  </style>
</head>
<body>
  <div class="chatbox">
    <h2>💬 Bajaj Finserv Chatbot</h2>
    <div id="chat"></div>
    <input id="question" type="text" placeholder="Ask about Q1 FY26 results..." style="width:70%">
    <button onclick="send()">Send</button>
  </div>

  <script>
    async function send() {
      const q = document.getElementById('question').value;
      if (!q) return;
      const chat = document.getElementById('chat');
      chat.innerHTML += `<div class='msg user'><b>You:</b> ${q}</div>`;
      document.getElementById('question').value = '';
      const res = await fetch('/ask', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: q})
      });
      const data = await res.json();
      chat.innerHTML += `<div class='msg bot'><b>Bot:</b> ${data.answer}</div>`;
    }
  </script>
</body>
</html>""") 

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question")
    top_docs = retrieve_relevant_chunks(question)
    answer = generate_answer(question, top_docs)
    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
