"""
VectorSearch - Vektör Arama Modülü
===================================
Bu modül, Cosine Similarity kullanarak vektör benzerlik hesaplaması yapar.
math kütüphanesi ile sıfırdan uygulanmıştır.
"""

import math
from typing import List, Dict, Tuple
from .tokenizer import Tokenizer
from .tfidf import TFIDF


class VectorSearch:
    """
    Vektör benzerlik arama.
    Cosine Similarity ile metin benzerliği hesaplar.
    """
    
    def __init__(self, tokenizer: Tokenizer = None, tfidf: TFIDF = None):
        """
        VectorSearch başlatıcı metodu.
        
        Args:
            tokenizer: Tokenizer nesnesi. Varsayılan: None
            tfidf: TFIDF nesnesi. Varsayılan: None
        """
        self.tokenizer = tokenizer or Tokenizer()
        self.tfidf = tfidf or TFIDF(self.tokenizer)
        self.corpus_tfidf_vectors: List[Dict[str, float]] = []
        self.corpus_documents: List[str] = []
    
    def _dot_product(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """
        İki vektörün dot product'ını hesapla.
        
        Args:
            vec1: İlk vektör ({terim: skor})
            vec2: İkinci vektör ({terim: skor})
            
        Returns:
            Dot product skoru
        """
        dot = 0.0
        # Ortak terimler üzerinden çarp
        common_terms = set(vec1.keys()) & set(vec2.keys())
        for term in common_terms:
            dot += vec1[term] * vec2[term]
        return dot
    
    def _magnitude(self, vec: Dict[str, float]) -> float:
        """
        Vektörün büyüklüğünü (magnitude) hesapla.
        
        |v| = sqrt(sum(v_i^2))
        
        Args:
            vec: Vektör ({terim: skor})
            
        Returns:
            Vektör büyüklüğü
        """
        sum_squares = sum(score ** 2 for score in vec.values())
        return math.sqrt(sum_squares)
    
    def cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """
        İki vektör arasındaki Cosine Similarity'yi hesapla.
        
        cos(θ) = (A · B) / (|A| * |B|)
        
        Args:
            vec1: İlk vektör ({terim: skor})
            vec2: İkinci vektör ({terim: skor})
            
        Returns:
            Benzerlik skoru (0-1 arası, 1: tamamen benzer)
        """
        # Dot product hesapla
        dot = self._dot_product(vec1, vec2)
        
        # Büyüklükleri hesapla
        mag1 = self._magnitude(vec1)
        mag2 = self._magnitude(vec2)
        
        # Sıfıra bölme hatasını önle
        if mag1 == 0 or mag2 == 0:
            return 0.0
        
        # Cosine similarity hesapla
        similarity = dot / (mag1 * mag2)
        
        return similarity
    
    def fit(self, corpus: List[str]) -> 'VectorSearch':
        """
        Arama motorunu korpus ile eğit.
        
        Args:
            corpus: Referans belgeler listesi
            
        Returns:
            self
        """
        self.corpus_documents = corpus
        
        # TF-IDF vektörlerini hesapla
        self.tfidf.fit(corpus)
        self.corpus_tfidf_vectors = self.tfidf.fit_transform(corpus)
        
        return self
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float, str]]:
        """
        Sorguya en benzer belgeleri bul.
        
        Args:
            query: Arama sorgusu
            top_k: Dönecek sonuç sayısı. Varsayılan: 5
            
        Returns:
            [(index, similarity_score, document), ...] listesi
        """
        if not self.corpus_documents:
            raise ValueError("Model eğitilmedi. Önce fit() metodunu çağırın.")
        
        # Sorguyu TF-IDF vektörüne dönüştür
        query_vector = self.tfidf.transform([query])[0]
        
        # Her belge ile benzerlik hesapla
        similarities = []
        for idx, doc_vector in enumerate(self.corpus_tfidf_vectors):
            sim = self.cosine_similarity(query_vector, doc_vector)
            if sim > 0:  # Sadece pozitif benzerlikleri al
                similarities.append((idx, sim, self.corpus_documents[idx]))
        
        # Benzerliğe göre sırala (azalan)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # En yüksek top_k sonucu döndür
        return similarities[:top_k]
    
    def find_most_similar(self, query: str) -> Tuple[int, float, str]:
        """
        Sorguya en benzer belgeyi bul.
        
        Args:
            query: Arama sorgusu
            
        Returns:
            (index, similarity_score, document) veya (None, 0, None)
        """
        results = self.search(query, top_k=1)
        if results:
            return results[0]
        return (None, 0.0, None)
    
    def get_relevant_paragraphs(self, query: str, threshold: float = 0.1) -> List[str]:
        """
        Sorguyla alakalı paragrafları bul (eşik değerinin üzerinde).
        
        Args:
            query: Arama sorgusu
            threshold: Minimum benzerlik eşiği. Varsayılan: 0.1
            
        Returns:
            Alakalı paragraflar listesi
        """
        results = self.search(query, top_k=len(self.corpus_documents))
        
        # Eşik değerinin üzerindeki sonuçları filtrele
        relevant = [doc for idx, sim, doc in results if sim >= threshold]
        
        return relevant
