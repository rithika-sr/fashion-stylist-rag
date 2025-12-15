import pandas as pd
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer

# 1. Load the Data
print("Loading data...")
df = pd.read_csv('data/articles.csv')
# Create a rich text field for the AI to understand
df['content'] = df['prod_name'] + ": " + df['detail_desc']
documents = df['content'].tolist()
ids = df['article_id'].tolist()

print(f"Loaded {len(documents)} items.")

# 2. Load the Embedding Model
# We use a small, fast model from Hugging Face
print("Loading embedding model (all-MiniLM-L6-v2)...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Create Embeddings (The "Vectorization")
print("Creating embeddings... this might take a minute.")
embeddings = model.encode(documents)

# FAISS expects float32
embeddings = np.array(embeddings).astype('float32')
print(f"Embeddings shape: {embeddings.shape}")

# 4. Create the FAISS Index (The Database)
dimension = embeddings.shape[1] # 384 dimensions for this model
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print(f"Built FAISS index with {index.ntotal} vectors.")

# 5. Save everything to disk
# We save the Index (math) and the Metadata (text) separately
faiss.write_index(index, 'models/faiss_index.bin')

# Save the dataframe metadata so we can look up product names later
with open('models/index_metadata.pkl', 'wb') as f:
    pickle.dump(df, f)

print("SUCCESS! Vector Database saved to 'models/' folder.")