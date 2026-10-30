"""
Tokenizer - Metin Ön İşleme Modülü
===================================
Bu modül, metinleri tokenize eder ve NLP işlemleri için hazırlar.
"""

import re
import string
from typing import List


class Tokenizer:
    """
    Metin tokenize edici.
    Türkçe metinler için temel ön işleme işlemlerini yapar.
    """
    
    def __init__(self, lowercase: bool = True, remove_punctuation: bool = True,
                 remove_numbers: bool = True, min_word_length: int = 2):
        """
        Tokenizer başlatıcı metodu.
        
        Args:
            lowercase: Küçük harfe çevir. Varsayılan: True
            remove_punctuation: Noktalama işaretlerini kaldır. Varsayılan: True
            remove_numbers: Sayıları kaldır. Varsayılan: True
            min_word_length: Minimum kelime uzunluğu. Varsayılan: 2
        """
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_numbers = remove_numbers
        self.min_word_length = min_word_length
        
        # Türkçe stop words (gereksiz kelimeler)
        self.stop_words = {
            've', 'veya', 'ama', 'fakat', 'ile', 'için', 'olarak', 'bir', 'bu', 'şu',
            'o', 'de', 'da', 'ki', 'mı', 'mi', 'mu', 'mü', 'ne', 'nasıl', 'neden',
            'çünkü', 'eğer', 'ise', 'da', 'de', 'ki', 'mı', 'mi', 'mu', 'mü',
            'ben', 'sen', 'o', 'biz', 'siz', 'onlar',
            'var', 'yok', 'bir', 'tüm', 'her', 'bazı', 'hiç',
            'çok', 'az', 'daha', 'en', 'gibi', 'kadar', 'sonra', 'önce'
        }
    
    def _remove_punctuation(self, text: str) -> str:
        """Noktalama işaretlerini kaldır."""
        # Türkçe karakterleri koruyarak noktalama işaretlerini kaldır
        return re.sub(r'[^\w\sğüşöçıĞÜŞÖÇİ]', '', text)
    
    def _remove_numbers(self, text: str) -> str:
        """Sayıları kaldır."""
        return re.sub(r'\d+', '', text)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Metni kelimelere ayır.
        
        Args:
            text: İşlenecek metin
            
        Returns:
            Kelime listesi
        """
        # Boşluklara göre ayır
        tokens = text.split()
        
        # Minimum uzunluk kontrolü
        tokens = [t for t in tokens if len(t) >= self.min_word_length]
        
        return tokens
    
    def _remove_stop_words(self, tokens: List[str]) -> List[str]:
        """
        Stop words'i kaldır.
        
        Args:
            tokens: Kelime listesi
            
        Returns:
            Stop words temizlenmiş liste
        """
        return [t for t in tokens if t.lower() not in self.stop_words]
    
    def tokenize(self, text: str, remove_stop_words: bool = True) -> List[str]:
        """
        Metni tokenize et.
        
        Args:
            text: İşlenecek metin
            remove_stop_words: Stop words kaldır. Varsayılan: True
            
        Returns:
            Tokenize edilmiş kelime listesi
        """
        if not text:
            return []
        
        # Küçük harfe çevir
        if self.lowercase:
            text = text.lower()
        
        # Noktalama işaretlerini kaldır
        if self.remove_punctuation:
            text = self._remove_punctuation(text)
        
        # Sayıları kaldır
        if self.remove_numbers:
            text = self._remove_numbers(text)
        
        # Tokenize et
        tokens = self._tokenize(text)
        
        # Stop words kaldır
        if remove_stop_words:
            tokens = self._remove_stop_words(tokens)
        
        return tokens
    
    def get_unique_tokens(self, texts: List[str]) -> List[str]:
        """
        Metin listesinden benzersiz token'ları çıkar.
        
        Args:
            texts: Metin listesi
            
        Returns:
            Benzersiz token listesi
        """
        all_tokens = set()
        for text in texts:
            tokens = self.tokenize(text)
            all_tokens.update(tokens)
        return sorted(list(all_tokens))
