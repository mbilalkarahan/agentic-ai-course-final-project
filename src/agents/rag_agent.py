"""
RAG Agent - Bilgi Asistanı (Hibrit: TF-IDF + Hugging Face)
===========================================================
Bu agent, kullanıcı prosedür soruları sorduğunda devreye girer.
Hem klasik TF-IDF + Cosine Similarity hem de Hugging Face 
Sentence Transformers kullanabilir.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
from ..nlp_engine import Tokenizer, TFIDF, VectorSearch, HF_AVAILABLE, HFRAGAgent


class RAGAgent:
    """
    Hibrit RAG (Retrieval-Augmented Generation) Agent.
    
    İki mod destekler:
    1. Klasik mod: TF-IDF + Cosine Similarity (her zaman çalışır)
    2. HF modu: Sentence Transformers + LLM (Hugging Face yüklüyse)
    """
    
    def __init__(self, knowledge_base_file: str = None,
                 use_huggingface: bool = True,
                 embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
                 generation_model: str = "google/flan-t5-base",
                 cache_dir: Optional[str] = None):
        """
        RAGAgent başlatıcı metodu.
        
        Args:
            knowledge_base_file: Bilgi tabanı dosya yolu
            use_huggingface: Hugging Face modellerini kullan
            embedding_model: Embedding model adı
            generation_model: Text generation model adı
            cache_dir: Model cache dizini
        """
        if knowledge_base_file is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            knowledge_base_file = os.path.join(base_dir, "data", "knowledge_base", "procedures.txt")
        
        self.knowledge_base_file = knowledge_base_file
        self.use_huggingface = use_huggingface and HF_AVAILABLE
        
        # Klasik NLP
        self.vector_search = VectorSearch()
        self.paragraphs: List[str] = []
        self.section_titles: List[str] = []
        
        # Hugging Face RAG
        self.hf_rag: Optional[HFRAGAgent] = None
        
        if self.use_huggingface:
            try:
                print("Hugging Face RAG Agent yükleniyor...")
                self.hf_rag = HFRAGAgent(
                    knowledge_base_file=knowledge_base_file,
                    embedding_model=embedding_model,
                    generation_model=generation_model,
                    cache_dir=cache_dir
                )
                print("✓ Hugging Face RAG Agent hazır")
            except Exception as e:
                print(f"⚠ Hugging Face RAG yüklenemedi: {e}")
                print("Fallback: Klasik TF-IDF kullanılacak")
                self.use_huggingface = False
        
        # Bilgi tabanını yükle (klasik mod için)
        if not self.use_huggingface or self.hf_rag is None:
            self._load_knowledge_base()
    
    def _load_knowledge_base(self) -> None:
        """
        Bilgi tabanını yükle ve paragraflara ayır.
        """
        try:
            with open(self.knowledge_base_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except FileNotFoundError:
            self.paragraphs = []
            self.section_titles = []
            return
        
        # İçeriği bölümlere ayır (==== ile ayrılmış)
        sections = content.split('\n\n')
        
        current_title = ""
        current_content = []
        
        for line in content.split('\n'):
            line = line.strip()
            if not line:
                continue
            
            # Başlık satırı (==== ile biten)
            if line.startswith('=') or line.endswith('='):
                if current_title and current_content:
                    # Önceki bölümü kaydet
                    paragraph = f"{current_title}: {' '.join(current_content)}"
                    self.paragraphs.append(paragraph)
                    self.section_titles.append(current_title)
                
                current_title = line.replace('=', '').strip()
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
        
        # Vektör arama motorunu eğit
        if self.paragraphs:
            self.vector_search.fit(self.paragraphs)
    
    def _extract_section_content(self, paragraph: str) -> Tuple[str, str]:
        """
        Paragraftan bölüm başlığı ve içeriği çıkar.
        
        Args:
            paragraph: "BAŞLIK: içerik" formatında metin
            
        Returns:
            (başlık, içerik) tuple'ı
        """
        if ':' in paragraph:
            parts = paragraph.split(':', 1)
            return parts[0].strip(), parts[1].strip()
        return "", paragraph
    
    def query(self, question: str, top_k: int = 3, use_llm: bool = True) -> Dict[str, Any]:
        """
        Bilgi tabanında sorgu yap.
        
        Args:
            question: Kullanıcı sorusu
            top_k: Dönecek sonuç sayısı
            use_llm: LLM ile cevap üret (sadece HF modunda)
            
        Returns:
            {
                "found": bool,
                "answer": str,
                "sections": [(title, content, score), ...],
                "confidence": float,
                "model_used": str
            }
        """
        # Hugging Face modu
        if self.use_huggingface and self.hf_rag:
            try:
                result = self.hf_rag.query(question, use_llm=use_llm)
                return result
            except Exception as e:
                print(f"⚠ HF RAG hatası: {e}, fallback: klasik mod")
        
        # Klasik mod (TF-IDF + Cosine Similarity)
        if not self.paragraphs:
            return {
                "found": False,
                "answer": "Bilgi tabanı yüklenemedi.",
                "sections": [],
                "confidence": 0.0,
                "model_used": "none"
            }
        
        # En alakalı paragrafları bul
        results = self.vector_search.search(question, top_k=top_k)
        
        if not results or results[0][1] < 0.05:  # Çok düşük benzerlik
            return {
                "found": False,
                "answer": "Bu konuda bilgi bulamadım. Başka bir soru sorabilir misiniz?",
                "sections": [],
                "confidence": 0.0,
                "model_used": "tfidf"
            }
        
        # Sonuçları formatla
        sections = []
        for idx, score, paragraph in results:
            title, content = self._extract_section_content(paragraph)
            sections.append((title, content, score))
        
        # En alakalı bölümün içeriğini cevap olarak döndür
        best_title, best_content, best_score = sections[0]
        
        answer = f"[{best_title}]\n{best_content}"
        
        return {
            "found": True,
            "answer": answer,
            "sections": sections,
            "confidence": best_score,
            "model_used": "tfidf"
        }
    
    def get_answer(self, question: str, use_llm: bool = True) -> str:
        """
        Soruya kısa cevap döndür.
        
        Args:
            question: Kullanıcı sorusu
            use_llm: LLM kullan (sadece HF modunda)
            
        Returns:
            Cevap metni
        """
        result = self.query(question, use_llm=use_llm)
        return result["answer"]
    
    def reload_knowledge_base(self) -> None:
        """Bilgi tabanını tekrar yükle."""
        self.paragraphs = []
        self.section_titles = []
        
        if self.use_huggingface and self.hf_rag:
            self.hf_rag.reload_knowledge_base()
        else:
            self._load_knowledge_base()
    
    def get_statistics(self) -> Dict[str, Any]:
        """İstatistikleri döndür."""
        stats = {
            "n_paragraphs": len(self.paragraphs),
            "n_sections": len(self.section_titles),
            "use_huggingface": self.use_huggingface
        }
        
        if self.use_huggingface and self.hf_rag:
            stats.update(self.hf_rag.get_statistics())
        
        return stats
