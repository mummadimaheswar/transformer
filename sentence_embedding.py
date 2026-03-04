
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity #Used to compare two vectors
import numpy as np

# ----------------------------------------
# Page Config
# ----------------------------------------
st.set_page_config(page_title="Sentence Embedding Demo")
st.title("🧠 Sentence Embedding & Similarity App")

st.write("This app converts sentences into embeddings and finds the most similar sentence.")

# ----------------------------------------
# Load Model (Cached)
# ----------------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ----------------------------------------
# Sample Sentences (Database)
# ----------------------------------------
sentences = [
    "Machine learning is amazing.",
    "Deep learning is a branch of AI.",
    "I love teaching data science.",
    "Artificial Intelligence is the future.",
    "Dogs are very loyal animals."
]

# Generate embeddings for stored sentences
sentence_embeddings = model.encode(sentences)

# ----------------------------------------
# User Input
# ----------------------------------------
user_input = st.text_input("Enter a sentence:")

if user_input:
    # Encode user sentence
    user_embedding = model.encode([user_input])

    # Calculate similarity
    similarity_scores = cosine_similarity(user_embedding, sentence_embeddings)

    # Find best match
    best_match_index = np.argmax(similarity_scores)
    best_score = similarity_scores[0][best_match_index]

    st.subheader("🔍 Most Similar Sentence:")
    st.success(sentences[best_match_index])

    st.write(f"Similarity Score: {best_score:.4f}")

