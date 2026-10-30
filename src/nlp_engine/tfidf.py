"""
TFIDF - TF-IDF Vektörleştirme Modülü
=====================================
Bu modül, TF-IDF (Term Frequency-Inverse Document Frequency) 
algoritmasını math kütüphanesi ile sıfırdan uygular.
"""

import math
from typing import List, Dict
from .tokenizer import Tokenizer


class TFIDF:
    """
    TF-IDF vektörleştirici.
    Metinleri TF-IDF vektörlerine dönüştürür.
    """
    
    def __init__(self, tokenizer: Tokenizer = None):
        """
        TFIDF başlatıcı metodu.
        
        Args:
            tokenizer: Tokenizer nesnesi. Varsayılan: None (yeni oluşturulur)
        """
        self.tokenizer = tokenizer or Tokenizer()
        self.idf_scores: Dict[str, float] = {}
        self.vocabulary: List[str] = []
        self.documents: List[List[str]] = []
    
    def _calculate_tf(self, tokens: List[str]) -> Dict[str, float]:
        """
        Term Frequency (TF) hesapla.
        
        TF = (Terimin belgedeki sayısı) / (Belgedeki toplam terim sayısı)
        
        Args:
            tokens: Tokenize edilmiş metin
            
        Returns:
            {terim: tf_skoru} sözlüğü
        """
        if not tokens:
            return {}
        
        # Terim sayımları
        term_counts: Dict[str, int] = {}
        for token in tokens:
            term_counts[token] = term_counts.get(token, 0) + 1
        
        # TF hesapla
        total_terms = len(tokens)
        tf_scores = {term: count / total_terms for term, count in term_counts.items()}
        
        return tf_scores
    
    def _calculate_idf(self, documents: List[List[str]]) -> Dict[str, float]:
        """
        Inverse Document Frequency (IDF) hesapla.
        
        IDF = log(Toplam belge sayısı / Terimi içeren belge sayısı)
        
        Args:
            documents: Tokenize edilmiş belgeler listesi
            
        Returns:
            {terim: idf_skoru} sözlüğü
        """
        if not documents:
            return {}
        
        # Toplam belge sayısı
        n_documents = len(documents)
        
        # Her terimin kaç belgede geçtiğini say
        doc_frequency: Dict[str, int] = {}
        for doc_tokens in documents:
            unique_tokens = set(doc_tokens)
            for token in unique_tokens:
                doc_frequency[token] = doc_frequency.get(token, 0) + 1
        
        # IDF hesapla
        idf_scores = {}
        for term, doc_count in doc_frequency.items():
            # log(N / df) formülü
            idf_scores[term] = math.log(n_documents / doc_count)
        
        return idf_scores
    
    def fit(self, documents: List[str]) -> 'TFIDF':
        """
        TF-IDF modelini eğit.
        
        Args:
            documents: Metin belgeleri listesi
            
        Returns:
            self
        """
        # Belgeleri tokenize et
        self.documents = [self.tokenizer.tokenize(doc) for doc in documents]
        
        # Kelime dağarcığını oluştur
        self.vocabulary = self.tokenizer.get_unique_tokens(documents)
        
        # IDF skorlarını hesapla
        self.idf_scores = self._calculate_idf(self.documents)
        
        return self
    
    def transform(self, documents: List[str]) -> List[Dict[str, float]]:
        """
        Belgeleri TF-IDF vektörlerine dönüştür.
        
        Args:
            documents: Metin belgeleri listesi
            
        Returns:
            TF-IDF vektörleri listesi (her vektör {terim: skor} sözlüğü)
        """
        if not self.vocabulary:
            raise ValueError("Model eğitilmedi. Önce fit() metodunu çağırın.")
        
        tfidf_vectors = []
        
        for doc in documents:
            # Tokenize et
            tokens = self.tokenizer.tokenize(doc)
            
            # TF hesapla
            tf_scores = self._calculate_tf(tokens)
            
            # TF-IDF hesapla: TF * IDF
            tfidf_vector = {}
            for term, tf_score in tf_scores.items():
                idf_score = self.idf_scores.get(term, 0)
                tfidf_vector[term] = tf_score * idf_score
            
            tfidf_vectors.append(tfidf_vector)
        
        return tfidf_vectors
    
    def fit_transform(self, documents: List[str]) -> List[Dict[str, float]]:
        """
        Modeli eğit ve dönüştür.
        
        Args:
            documents: Metin belgeleri listesi
            
        Returns:
            TF-IDF vektörleri listesi
        """
        self.fit(documents)
        return self.transform(documents)
    
    def get_feature_names(self) -> List[str]:
        """
        Kelime dağarcığını döndür.
        
        Returns:
            Kelime listesi
        """
        return self.vocabulary
