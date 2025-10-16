# Bajaj Finserv Chatbot (Python + Flask)
This chatbot answers questions from Bajaj Finserv’s Q1 FY26 Investor Presentation and Earnings Call Transcript using OpenAI models.

## Setup
1. Install dependencies:
```bash
pip install -r requirements.txt
```
2. Add your OpenAI API key:
```
OPENAI_API_KEY=your_openai_api_key_here
```
3. Run embedding generator:
```bash
python preprocess_documents.py
```
4. Start chatbot:
```bash
python app.py
```
Visit http://localhost:8000
