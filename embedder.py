from sentence_transformers import SentenceTransformer

# Load the model once
model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(text: str):
    """Generates normalized embeddings for the given text."""
    if not text.strip():
        # Handle empty text to avoid issues with cosine similarity later
        return model.encode(" ", normalize_embeddings=True)
    return model.encode(text, normalize_embeddings=True)
