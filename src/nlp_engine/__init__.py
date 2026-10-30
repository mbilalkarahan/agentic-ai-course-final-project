"""
NLP Engine Paketi
=================
Bu paket, NLP işlemleri için hem klasik (TF-IDF) hem de 
Hugging Face Transformers tabanlı modelleri içerir.

Klasik Modüller:
- Tokenizer: Metin ön işleme
- TFIDF: TF-IDF vektörleştirme (sıfırdan implementasyon)
- VectorSearch: Cosine Similarity arama

Hugging Face Modülleri:
- HFEmbedding: Sentence Transformers ile embedding
- IntentClassifier: BERT tabanlı niyet analizi
- TextGenerator: LLM ile cevap üretimi
- HFRAGAgent: RAG (Retrieval-Augmented Generation)
"""

# Klasik NLP modülleri
from .tokenizer import Tokenizer
from .tfidf import TFIDF
from .vector_search import VectorSearch

# Hugging Face modülleri (opsiyonel - yüklüyse kullanılır)
try:
    from .hf_embedding import HFEmbedding
    from .hf_intent_classifier import IntentClassifier
    from .hf_text_generator import TextGenerator
    from .hf_rag_agent import HFRAGAgent
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    HFEmbedding = None
    IntentClassifier = None
    TextGenerator = None
    HFRAGAgent = None

__all__ = [
    # Klasik
    "Tokenizer",
    "TFIDF", 
    "VectorSearch",
    # Hugging Face
    "HFEmbedding",
    "IntentClassifier",
    "TextGenerator",
    "HFRAGAgent",
    # Feature flag
    "HF_AVAILABLE"
]
