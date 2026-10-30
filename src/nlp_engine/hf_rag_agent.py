"""
Hugging Face RAG Agent
=======================
Sentence Transformers ile güçlü Retrieval-Augmented Generation.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

from .hf_embedding import HFEmbedding
from .hf_text_generator import TextGenerator


class HFRAGAgent:
    """
    Hugging Face tabanlı RAG (Retrieval-Augmented Generation) Agent.
    Sentence Transformers ile embedding + LLM ile cevap üretimi.
    """
    
    def __init__(self, 
                 knowledge_base_file: Optional[str] = None,
                 embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
                 generation_model: str = "google/flan-t5-base",
                 cache_dir: Optional[str] = None,
                 top_k: int = 3,
                 similarity_threshold: float = 0.5):
        """
        HFRAGAgent başlatıcı metodu.
        
        Args:
            knowledge_base_file: Bilgi tabanı dosya yolu
            embedding_model: Embedding model adı
            generation_model: Text generation model adı
            cache_dir: Model cache dizini
            top_k: Kaç paragraf döndürülecek
            similarity_threshold: Benzerlik eşiği
        """
        # Dizinler
        if cache_dir is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        
        self.cache_dir = cache_dir
        self.knowledge_base_file = knowledge_base_file
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        
        # Bilgi tabanı
        self.paragraphs: List[str] = []
        self.section_titles: List[str] = []
        self.paragraph_embeddings: Optional[np.ndarray] = None
        
        # Modeller
        self.embedding_model = None
        self.generation_model = None
        
        # Modelleri yükle
        self._load_models(embedding_model, generation_model)
        
        # Bilgi tabanını yükle
        if knowledge_base_file:
            self._load_knowledge_base()
    
    def _load_models(self, embedding_model: str, generation_model: str) -> None:
        """Embedding ve generation modellerini yükle."""
        try:
            # Embedding model
            print(f"Embedding modeli yükleniyor: {embedding_model}")
            self.embedding_model = HFEmbedding(
                model_name=embedding_model,
                cache_dir=self.cache_dir
            )
            print(f"✓ Embedding modeli hazır: {embedding_model}")
        except Exception as e:
            print(f"⚠ Embedding model yüklenemedi: {e}")
            self.embedding_model = None
        
        try:
            # Generation model
            print(f"Generation modeli yükleniyor: {generation_model}")
            self.generation_model = TextGenerator(
                model_name=generation_model,
                cache_dir=self.cache_dir,
                max_length=512,
                temperature=0.7
            )
            print(f"✓ Generation modeli hazır: {generation_model}")
        except Exception as e:
            print(f"⚠ Generation model yüklenemedi: {e}")
            self.generation_model = None
    
    def _load_knowledge_base(self) -> None:
        """
        Bilgi tabanını yükle ve embedding'lerini hesapla.
        """
        if not os.path.exists(self.knowledge_base_file):
            print(f"⚠ Bilgi tabanı dosyası bulunamadı: {self.knowledge_base_file}")
            return
        
        try:
            with open(self.knowledge_base_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"⚠ Bilgi tabanı okuma hatası: {e}")
            return
        
        # İçeriği paragraflara ayır
        self._parse_content(content)
        
        # Embedding'leri hesapla
        if self.paragraphs and self.embedding_model:
            self._compute_embeddings()
    
    def _parse_content(self, content: str) -> None:
        """İçeriği bölümlere ayır."""
        current_title = ""
        current_content = []
        
        for line in content.split('\n'):
            line = line.strip()
            if not line:
                continue
            
            # Başlık satırı
            if line.startswith('=') or line.endswith('=') or (len(line) > 3 and line == line[0] * len(line)):
                if current_title and current_content:
                    # Önceki bölümü kaydet
                    paragraph = f"{current_title}: {' '.join(current_content)}"
                    self.paragraphs.append(paragraph)
                    self.section_titles.append(current_title)
                
                current_title = line.replace('=', '').replace('-', '').strip()
                current_content = []
            else:
                # İçerik satırı
                if current_title:
                    current_content.append(line)
        
        # Son bölümü kaydet
        if current_title and current_content:
            paragraph = f"{current_title}: {' '.join(current_content)}"
            self.paragraphs.append(paragraph)
            self.section_titles.append(current_title)
        
        print(f"✓ Bilgi tabanı yüklendi: {len(self.paragraphs)} paragraf")
    
    def _compute_embeddings(self) -> None:
        """Paragrafların embedding'lerini hesapla."""
        if not self.embedding_model:
            return
        
        print("Embedding'ler hesaplanıyor...")
        try:
            self.paragraph_embeddings = self.embedding_model.encode_documents(
                self.paragraphs,
                show_progress_bar=True
            )
            print(f"✓ Embedding'ler hesaplandı: {self.paragraph_embeddings.shape}")
            
            # Cache'e kaydet
            self._save_embeddings_cache()
        except Exception as e:
            print(f"⚠ Embedding hesaplama hatası: {e}")
            self.paragraph_embeddings = None
    
    def _save_embeddings_cache(self) -> None:
        """Embedding'leri cache'e kaydet."""
        if self.paragraph_embeddings is None:
            return
        
        cache_file = os.path.join(
            self.cache_dir,
            "knowledge_base_embeddings.npy"
        )
        
        try:
            np.save(cache_file, self.paragraph_embeddings)
            
            # Meta information
            meta_file = cache_file.replace(".npy", ".json")
            with open(meta_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "n_paragraphs": len(self.paragraphs),
                    "embedding_dim": self.paragraph_embeddings.shape[1] if len(self.paragraph_embeddings.shape) > 1 else 0,
                    "model": self.embedding_model.model_name if self.embedding_model else None
                }, f, ensure_ascii=False, indent=2)
            
            print(f"✓ Embedding cache kaydedildi: {cache_file}")
        except Exception as e:
            print(f"⚠ Cache kaydetme hatası: {e}")
    
    def _load_embeddings_cache(self) -> bool:
        """Embedding cache'ini yükle."""
        cache_file = os.path.join(
            self.cache_dir,
            "knowledge_base_embeddings.npy"
        )
        
        if not os.path.exists(cache_file):
            return False
        
        try:
            self.paragraph_embeddings = np.load(cache_file)
            print(f"✓ Embedding cache yüklendi: {cache_file}")
            return True
        except Exception as e:
            print(f"⚠ Cache yükleme hatası: {e}")
            return False
    
    def _find_similar_paragraphs(self, query: str) -> List[Tuple[int, float, str]]:
        """
        Sorguya en benzer paragrafları bul.
        
        Args:
            query: Kullanıcı sorusu
            
        Returns:
            [(index, similarity_score, paragraph), ...]
        """
        if self.paragraph_embeddings is None or not self.embedding_model:
            return []
        
        # Sorgu embedding'i
        query_embedding = self.embedding_model.encode_queries([query])[0]
        
        # Similarity hesapla
        similarities = []
        for idx, para_embedding in enumerate(self.paragraph_embeddings):
            sim = self.embedding_model.similarity(query_embedding, para_embedding)
            if sim >= self.similarity_threshold:
                similarities.append((idx, sim, self.paragraphs[idx]))
        
        # Sırala
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:self.top_k]
    
    def query(self, question: str, use_llm: bool = True) -> Dict[str, Any]:
        """
        Bilgi tabanında sorgu yap.
        
        Args:
            question: Kullanıcı sorusu
            use_llm: LLM ile cevap üret
            
        Returns:
            {
                "found": bool,
                "answer": str,
                "sections": [(title, content, score), ...],
                "confidence": float,
                "model_used": str
            }
        """
        if not self.paragraphs:
            return {
                "found": False,
                "answer": "Bilgi tabanı yüklenemedi.",
                "sections": [],
                "confidence": 0.0,
                "model_used": "none"
            }
        
        # Benzer paragrafları bul
        results = self._find_similar_paragraphs(question)
        
        if not results:
            return {
                "found": False,
                "answer": "Bu konuda bilgi bulamadım. Başka bir soru sorabilir misiniz?",
                "sections": [],
                "confidence": 0.0,
                "model_used": "embedding"
            }
        
        # Sonuçları formatla
        sections = []
        for idx, score, paragraph in results:
            title, content = self._extract_section_content(paragraph)
            sections.append((title, content, score))
        
        # En iyi sonuç
        best_title, best_content, best_score = sections[0]
        
        # Cevap üret
        if use_llm and self.generation_model:
            # LLM ile doğal cevap
            context = "\n".join([content for _, content, _ in results[:2]])
            answer = self.generation_model.generate(
                prompt=question,
                context=context,
                max_new_tokens=128
            )
            model_used = "embedding+llm"
        else:
            # Sadece retrieved içerik
            answer = f"[{best_title}]\n{best_content}"
            model_used = "embedding_only"
        
        return {
            "found": True,
            "answer": answer,
            "sections": sections,
            "confidence": float(best_score),
            "model_used": model_used
        }
    
    def _extract_section_content(self, paragraph: str) -> Tuple[str, str]:
        """Paragraftan bölüm başlığı ve içeriği çıkar."""
        if ':' in paragraph:
            parts = paragraph.split(':', 1)
            return parts[0].strip(), parts[1].strip()
        return "", paragraph
    
    def get_answer(self, question: str, use_llm: bool = True) -> str:
        """
        Soruya kısa cevap döndür.
        
        Args:
            question: Kullanıcı sorusu
            use_llm: LLM kullan
            
        Returns:
            Cevap metni
        """
        result = self.query(question, use_llm=use_llm)
        return result["answer"]
    
    def reload_knowledge_base(self) -> None:
        """Bilgi tabanını tekrar yükle."""
        self.paragraphs = []
        self.section_titles = []
        self.paragraph_embeddings = None
        
        if self.knowledge_base_file:
            self._load_knowledge_base()
    
    def get_statistics(self) -> Dict[str, Any]:
        """İstatistikleri döndür."""
        return {
            "n_paragraphs": len(self.paragraphs),
            "n_sections": len(self.section_titles),
            "embedding_dim": self.paragraph_embeddings.shape[1] if self.paragraph_embeddings is not None else 0,
            "embedding_model": self.embedding_model.model_name if self.embedding_model else None,
            "generation_model": self.generation_model.model_name if self.generation_model else None,
            "cache_dir": self.cache_dir
        }


# JSON import için
import json
