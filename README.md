# 🎥 YouTube-RAG: Video QA & Summarization Assistant

An AI-powered **chatbot** that answers questions from **YouTube video transcripts** using a **Retrieval-Augmented Generation (RAG)** pipeline with **Mistral-7B-Instruct** and **ChromaDB**. It uses **MMR retrieval** and **contextual compression** to fetch the most relevant chunks and provides context-aware answers via a Streamlit interface.

---

## 🔹 Key Features

- Automatic transcript extraction from YouTube videos using **YouTube Transcript API**.
- Efficient retrieval with **MMR** (Maximum Marginal Relevance) and **contextual compression**.
- Interactive **Streamlit chat UI** maintaining last 3 turns of conversation.
- Semantic embeddings using **sentence-transformers** for precise context retrieval.

---

## 🛠 Tech Stack

- **LLM & RAG**: Mistral-7B-Instruct via Hugging Face and LangChain for generating answers, summaries, and MCQs.
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` to convert transcript chunks into vector representations.
- **Vector DB**: Chroma to store and search embeddings efficiently.
- **Transcript Fetching**: `youtube-transcript-api` for automatic YouTube transcript extraction.
- **UI**: Streamlit for interactive question-answering.
- **Environment Management**: `.env` file to securely store Hugging Face API token.

---

## 📂 Project Structure

yutube_chatbot/  
├─ .env                  # Hugging Face API token  
├─ requirements.txt      # Python dependencies  
├─ README.md  
├─ chroma_db/            # Local Chroma database (auto-generated)  
├─ core/  
│   ├─ loader.py         # Fetch YouTube transcripts  
│   ├─ rag.py            # Embeddings, retrievers, RAG pipeline  
├─ app.py                # Streamlit frontend  

---

## ⚡ Workflow

1. **Fetch Transcript**: User provides a YouTube video ID; `loader.py` fetches English transcript.  
2. **Prepare Documents**: Transcript is split into manageable chunks and wrapped as Document objects.  
3. **Store Embeddings**: Chunks are converted into vectors and stored in ChromaDB.  
4. **Retrieve Context**: Relevant chunks fetched using **MMR** and **contextual compression**.  
5. **Generate Response**: **Mistral-7B-Instruct** generates answers grounded in retrieved context.  
6. **Streamlit UI**: Interactive chat interface displays answers and stores last 5 conversation turns.  

---

## 💻 Usage

1. Clone the repository:

```bash
git clone <repo_url>
cd youtube-rag
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Add your Hugging Face API key in .env:
```bash
HUGGINGFACEHUB_API_TOKEN=your_token_here
```
4. Run the Streamlit app:
```bash
streamlit run app.py
```
5. Interact with the chat:  
   - Enter YouTube video ID in the sidebar.  
   - Ask questions about the video.  
   - Exit chat anytime using the sidebar button.  

---

## ⚠️ Notes & Limitations

- **Context Window**: LLM has ~2048–4096 token limit; very long transcripts may be truncated.  
- **API Limits**: Free Hugging Face API may throttle requests if exceeded.  
- **Accuracy**: Answers rely solely on transcript; missing context may affect correctness.  
- **Memory**: Only last 3 chat turns are stored.
