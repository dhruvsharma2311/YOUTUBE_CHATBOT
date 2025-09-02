from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from dotenv import load_dotenv
import os
import streamlit as st

load_dotenv()
# Get Hugging Face token
hf_token = st.secrets.get("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
if not hf_token:
    raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in .env")

# step 1 - prepare document
def prepare_documents(full_text, video_id):
    # splitting of text into smaller chunks and wrapping them as documents
    splitter = RecursiveCharacterTextSplitter(chunk_size = 500 , chunk_overlap = 100)
    chunks = splitter.split_text(full_text)

    docs = []  # create an empty list to store Document objects
    for chunk in chunks:
        # create a Document for each chunk
        doc = Document(
            page_content=chunk, 
            metadata={"source": f"video_id_{video_id}"}
        )
        docs.append(doc)
    return docs


# step 2 - load vector database
def load_vectorstore(docs, persist_dir="chroma_db", coll_name="youtube"):
    # using embedding model
    embedding_model= HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
    )

    # storing the embeddings in a vector database
    vector_store = Chroma.from_documents(
        docs,
        embedding_model,
        persist_directory=persist_dir,
        collection_name=coll_name
    )
    return vector_store


# step 3 -  setting up the LLM
llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.3",
    task="text-generation",
    temperature=0.7,
    max_new_tokens= 100,
    huggingfacehub_api_token=hf_token   # ✅ same token
)
model = ChatHuggingFace(llm = llm)


# step 4 - retrieve relevant chunks 
def get_retriever(vector_store, model):
    # 1: Base retriever with MMR
    mmr_retriever = vector_store.as_retriever(
        search_type="mmr",  # ensures diversity
        search_kwargs={"k": 3, "fetch_k": 20}
    )
    # 2: Wrap with contextual compression
    compressor = LLMChainExtractor.from_llm(model)  # this LLM trims down chunks
    retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=mmr_retriever
    )
    return retriever


# chat template
template = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant anwering questions about a youtube video. 
     Answer ONLY from the provided transcript context and conversation history.
     If the context is insufficient, just say you didn't find the question relevant to the video.
     Conversation so far:{history}
     Transcript context:{context}"""), 
    ("human", "{question}"),
])

# helper: turn docs into context string
def docs_to_context(docs):
    return "\n\n".join([doc.page_content for doc in docs])

# step 5 - run chat history(last 3 turns)
def run_query(model, vector_store, template,user_input, chat_history):
    
    retriever = get_retriever(vector_store,model)
        
    # get relevant docs 
    docs = retriever.invoke(user_input)
    context = docs_to_context(docs)
        
    # format last 3 turns into history string
    last_turns = chat_history[-3:]
    history_str = ""
    for q, a in last_turns:
        history_str += f"User: {q}\nAI: {a}\n"
            
    # build final prompt
    final_prompt = template.invoke({
        "context":context,
        "question":user_input,
        "history":history_str
    })
    
    result = model.invoke(final_prompt)
    return result.content.strip()







"""def run_query(model, vector_store, template):
    retriever = get_retriever(vector_store,model)
    chat_history = [] # stores (user ,ai) pairs
    while True:
        query = input("You:  ")
        if query.lower() == "exit":
            print("Exiting chat ... ")
            break
        
        # get relevant docs 
        docs = retriever.invoke(query)
        context = docs_to_context(docs)
        
         # format last 5 turns into history string
        last_turns = chat_history[-5:]
        history_str = ""
        for q, a in last_turns:
            history_str += f"User: {q}\nAI: {a}\n"
            
        # build final prompt
        final_prompt = template.invoke({
            "context":context,
            "question":query,
            "history":history_str
        })
        result = model.invoke(final_prompt)
        print("AI bot:  ", result.content)
        
        chat_history.append((query, result.content))
"""