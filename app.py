import sys
import os
# Point to current directory
sys.path.append(os.path.abspath("."))

import streamlit as st
import pandas as pd
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from inventory_check import InventoryManager
# We use OpenAI for the Cloud version
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

# 1. Page Config
st.set_page_config(page_title="GenAI Stylist", page_icon="👗")
st.title("👗 Stella: AI Personal Stylist (Cloud Edition)")

# 2. Get API Key from Streamlit Secrets (Best Practice for Deployment)
# If running locally, it looks for .env. If on Cloud, it looks at Secrets.
api_key = st.secrets.get("OPENAI_API_KEY") 
if not api_key:
    # Fallback for local run if .env exists
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    st.error("⚠️ OpenAI API Key missing! Please add it to Streamlit Secrets.")
    st.stop()

# 3. Load Resources
@st.cache_resource
def load_resources():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    index = faiss.read_index('models/faiss_index.bin')
    with open('models/index_metadata.pkl', 'rb') as f:
        df = pickle.load(f)
    inventory = InventoryManager()
    return model, index, df, inventory

model, index, df, inventory = load_resources()

# 4. Initialize OpenAI (The Cloud Brain)
llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7, openai_api_key=api_key)

st.sidebar.header("🔧 Engineer View")
st.sidebar.write("RAG Pipeline internals:")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What are you looking for today?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- RAG STEP 1: RETRIEVAL ---
    query_vector = model.encode([prompt]).astype('float32')
    D, I = index.search(query_vector, k=5)
    
    retrieved_context = ""
    valid_items = []
    
    st.sidebar.subheader(f"Search: '{prompt}'")
    
    for i in range(len(I[0])):
        idx = I[0][i]
        item = df.iloc[idx]
        article_id = item['article_id']
        stock = inventory.check_stock(article_id)
        st.sidebar.text(f"ID {article_id}: {stock} left")
        
        if stock > 0:
            item_details = f"- {item['prod_name']}: {item['detail_desc']}"
            retrieved_context += item_details + "\n"
            valid_items.append(item)

    # --- RAG STEP 2: GENERATION (OpenAI) ---
    if valid_items:
        system_prompt = """You are a helpful fashion stylist assistant. 
        Use the provided IN-STOCK product details to recommend items. 
        Do not hallucinate items outside this list."""
        
        user_message = f"User Request: {prompt}\n\nAvailable Products:\n{retrieved_context}"
        
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]
        response = llm.invoke(messages)
        response_text = response.content
    else:
        response_text = "I checked our inventory, but unfortunately, those items are out of stock!"

    with st.chat_message("assistant"):
        st.markdown(response_text)
    st.session_state.messages.append({"role": "assistant", "content": response_text})