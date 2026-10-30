"""
Hugging Face Embedding Modülü
==============================
Sentence Transformers ile güçlü semantik embedding'ler üretir.
"""

import os
from typing import List, Dict, Any, Optional, Union
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    SentenceTransformer = None


class HFEmbedding:
    """
    Hugging Face Sentence Transformers tabanlı embedding.
    Türkçe metinler için optimize edilmiş modeller kullanır.
    """
    
    # Önerilen Türkçe destekli modeller
    RECOMMENDED_MODELS = {
        "multilingual": "paraphrase-multilingual-MiniLM-L12-v2",
        "turkish": "dbmdz/bert-base-turkish-cased",
        "fast": "paraphrase-MiniLM-L3-v2",
        "large": "paraphrase-multilingual-mpnet-base-v2"
    }
    
    def __init__(self, model_name: str = "paraphrase-multilingual-MiniLM-L12-v2", 
                 cache_dir: Optional[str] = None,
                 device: str = "cpu"):
        """
        HFEmbedding başlatıcı metodu.
        
        Args:
            model_name: Hugging Face model adı veya yolu
            cache_dir: Model cache dizini. Varsayılan: ~/.cache/huggingface
            device: "cpu" veya "cuda"
        """
        if not HF_AVAILABLE:
            raise ImportError(
                "sentence-transformers kütüphanesi yüklü değil. "
                "Lütfen 'pip install sentence-transformers' ile yükleyin."
            )
        
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir
        
        # Model cache dizini
        if cache_dir is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # Model'i yükle
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """Model'i Hugging Face'den yükle veya cache'den al."""
        try:
            print(f"Model yükleniyor: {self.model_name}")
            self.model = SentenceTransformer(
                self.model_name,
                cache_folder=self.cache_dir,
                device=self.device
            )
            print(f"✓ Model başarıyla yüklendi: {self.model_name}")
        except Exception as e:
            print(f"⚠ Model yükleme hatası: {e}")
            print("Fallback: TF-IDF kullanılabilir.")
            raise
    
    def encode(self, texts: Union[str, List[str]], 
               normalize_embeddings: bool = True,
               show_progress_bar: bool = False) -> np.ndarray:
        """
        Metinleri embedding vektörlerine dönüştür.
        
        Args:
            texts: Tek metin veya metin listesi
            normalize_embeddings: Vektörleri normalize et (L2 norm)
            show_progress_bar: İlerleme çubuğu göster
            
        Returns:
            Numpy array: (n_texts, embedding_dim) şeklinde
        """
        if self.model is None:
            raise ValueError("Model yüklenmedi!")
        
        # Tek metin ise listeye çevir
        if isinstance(texts, str):
            texts = [texts]
        
        # Embedding üret
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True
        )
        
        return embeddings
    
    def encode_queries(self, queries: Union[str, List[str]]) -> np.ndarray:
        """
        Sorguları embedding'e dönüştür (query-specific encoding).
        
        Args:
            queries: Sorgu metni veya listesi
            
        Returns:
            Numpy array: (n_queries, embedding_dim)
        """
        # Bazı modeller query/document için farklı encoding yapar
        if isinstance(queries, str):
            queries = [queries]
        
        # Sentence Transformers otomatik handle eder
        return self.encode(queries, normalize_embeddings=True)
    
    def encode_documents(self, documents: Union[str, List[str]]) -> np.ndarray:
        """
        Belgeleri embedding'e dönüştür (document-specific encoding).
        
        Args:
            documents: Belge metni veya listesi
            
        Returns:
            Numpy array: (n_docs, embedding_dim)
        """
        if isinstance(documents, str):
            documents = [documents]
        
        return self.encode(documents, normalize_embeddings=True)
    
    def get_embedding_dim(self) -> int:
        """Embedding boyutunu döndür."""
        if self.model is None:
            return 0
        return self.model.get_sentence_embedding_dimension()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Model bilgilerini döndür."""
        return {
            "model_name": self.model_name,
            "embedding_dim": self.get_embedding_dim(),
            "device": self.device,
            "cache_dir": self.cache_dir,
            "available": HF_AVAILABLE
        }
    
    def save_embeddings(self, embeddings: np.ndarray, filepath: str) -> None:
        """Embedding'leri dosyaya kaydet."""
        np.save(filepath, embeddings)
        print(f"Embedding'ler kaydedildi: {filepath}")
    
    def load_embeddings(self, filepath: str) -> np.ndarray:
        """Embedding'leri dosyadan yükle."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Embedding dosyası bulunamadı: {filepath}")
        return np.load(filepath)
    
    def similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        İki embedding arasındaki cosine similarity'yi hesapla.
        
        Args:
            emb1: İlk embedding vektörü
            emb2: İkinci embedding vektörü
            
        Returns:
            Cosine similarity skoru (0-1)
        """
        # Normalize edilmiş vektörler için dot product = cosine similarity
        if emb1.ndim == 1:
            emb1 = emb1.reshape(1, -1)
        if emb2.ndim == 1:
            emb2 = emb2.reshape(1, -1)
        
        similarity = np.dot(emb1, emb2.T)
        return float(similarity[0][0])
    
    def batch_encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Büyük metin listelerini batch'ler halinde encode et.
        
        Args:
            texts: Metin listesi
            batch_size: Batch boyutu
            
        Returns:
            Numpy array: (n_texts, embedding_dim)
        """
        if self.model is None:
            raise ValueError("Model yüklenmedi!")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        return embeddings
