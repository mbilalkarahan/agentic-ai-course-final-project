"""
FAISS Vector DB + Qwen3 Embedding + Reranker + gemma3:4b
Modern RAG Sistemi - Kredi Kartı Başvuru Agent İçin
"""

import json
import os
import faiss
import torch
import torch.nn.functional as F
import numpy as np

from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
from ollama import chat


class FAISSRAGAgent:
    """
    Modern RAG Agent:
    1. FAISS Vector DB
    2. Qwen3-Embedding-0.6B
    3. Qwen3-Reranker-0.6B
    4. gemma3:4b (Ollama)
    """
    
    def __init__(
        self,
        vector_db_dir: str = None,
        knowledge_base_file: str = None,
        embedding_model: str = "Qwen/Qwen3-Embedding-0.6B",
        reranker_model: str = "Qwen/Qwen3-Reranker-0.6B",
        llm_model: str = "gemma3:4b",
        create_db: bool = False
    ):
        """
        Args:
            vector_db_dir: Vector DB dizini
            knowledge_base_file: Bilgi tabanı dosyası (create_db=True ise)
            embedding_model: Embedding model
            reranker_model: Reranker model
            llm_model: LLM model (Ollama)
            create_db: Vector DB oluşturulacak mı?
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"RAG Device: {self.device}")
        
        # Dizinler
        if vector_db_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            vector_db_dir = os.path.join(base_dir, "data", "vector_db")
        
        self.vector_db_dir = vector_db_dir
        self.knowledge_base_file = knowledge_base_file
        self.embedding_model_name = embedding_model
        self.reranker_model_name = reranker_model
        self.llm_model = llm_model
        
        # Vector DB yükle veya oluştur
        if create_db and knowledge_base_file:
            self._create_vector_db()
        else:
            self._load_vector_db()
        
        # Embedding model
        self._load_embedding_model()
        
        # Reranker model (opsiyonel - şimdilik skip)
        self.use_reranker = False  # Şimdilik reranker kullanmıyoruz
        # self._load_reranker_model()
        
        print("✓ FAISS RAG Agent hazır")
    
    def _load_chunks_from_file(self) -> list:
        """Knowledge base dosyasından chunk'ları yükle."""
        chunks = []
        
        try:
            with open(self.knowledge_base_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Paragraflara böl
            paragraphs = content.split('\n\n')
            
            for para in paragraphs:
                para = para.strip()
                if para and len(para) > 50:  # Çok kısa paragrafları atla
                    chunks.append(para)
            
            print(f"✓ {len(chunks)} chunk yüklendi")
            
        except Exception as e:
            print(f"⚠ Knowledge base yüklenemedi: {e}")
            chunks = []
        
        return chunks
    
    def _create_vector_db(self):
        """Knowledge base'den Vector DB oluştur."""
        print("\n==============================")
        print("VECTOR DB OLUŞTURULUYOR")
        print("==============================")
        
        # Chunk'ları yükle
        chunks = self._load_chunks_from_file()
        
        if not chunks:
            print("⚠ Chunk bulunamadı!")
            return
        
        # Embedding model yükle
        self._load_embedding_model()
        
        # Embedding'leri oluştur
        print("\nEmbedding'ler oluşturuluyor...")
        embeddings = []
        
        for i, chunk in enumerate(chunks):
            emb = self._create_embedding(chunk)
            embeddings.append(emb)
            
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(chunks)} chunk işlendi...")
        
        embeddings = np.vstack(embeddings)
        embeddings = embeddings.astype('float32')
        
        # FAISS index oluştur
        print("\nFAISS index oluşturuluyor...")
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine similarity için)
        
        # Normalize et (cosine similarity için)
        faiss.normalize_L2(embeddings)
        index.add(embeddings)
        
        # Vector DB'yi kaydet
        os.makedirs(self.vector_db_dir, exist_ok=True)
        
        index_path = os.path.join(self.vector_db_dir, "index.faiss")
        chunks_path = os.path.join(self.vector_db_dir, "chunks.json")
        
        faiss.write_index(index, index_path)
        
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ Vector DB kaydedildi: {index_path}")
        print(f"✓ Chunk'lar kaydedildi: {chunks_path}")
        print(f"✓ Toplam vector sayısı: {index.ntotal}")
        
        # Embedding model'i bellekten çıkar
        del self.embedding_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Vector DB'yi yükle
        self._load_vector_db()
    
    def _load_vector_db(self):
        """Var olan Vector DB'yi yükle."""
        index_path = os.path.join(self.vector_db_dir, "index.faiss")
        chunks_path = os.path.join(self.vector_db_dir, "chunks.json")
        
        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            print("⚠ Vector DB bulunamadı! create_db=True ile başlatın.")
            self.index = None
            self.chunks = []
            return
        
        self.index = faiss.read_index(index_path)
        
        with open(chunks_path, 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
        
        print(f"\n==============================")
        print("VECTOR DB YÜKLENDİ")
        print("==============================")
        print(f"Vector sayısı: {self.index.ntotal}")
        print(f"Chunk sayısı: {len(self.chunks)}")
    
    def _load_embedding_model(self):
        """Embedding model yükle."""
        print("\n==============================")
        print("EMBEDDING MODEL YÜKLENİYOR")
        print("==============================")
        
        self.embedding_tokenizer = AutoTokenizer.from_pretrained(
            self.embedding_model_name,
            padding_side="left"
        )
        
        self.embedding_model = AutoModel.from_pretrained(
            self.embedding_model_name
        )
        
        self.embedding_model = self.embedding_model.to(self.device)
        self.embedding_model.eval()
        
        print(f"✓ Model yüklendi: {self.embedding_model_name}")
    
    def _create_embedding(self, text: str) -> np.ndarray:
        """Tek bir metni embedding'e çevir."""
        inputs = self.embedding_tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt"
        )
        
        inputs = inputs.to(self.device)
        
        with torch.no_grad():
            outputs = self.embedding_model(**inputs)
        
        # Last token pooling
        last_hidden = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]
        
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        
        if left_padding:
            embedding = last_hidden[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden.shape[0]
            embedding = last_hidden[
                torch.arange(batch_size, device=last_hidden.device),
                sequence_lengths
            ]
        
        # Normalize et
        embedding = F.normalize(embedding, p=2, dim=1)
        embedding = embedding.float().cpu().numpy()
        
        return embedding
    
    def _retrieve_chunks(self, question: str, top_k: int = 3) -> list:
        """Vector DB'den en alakalı chunk'ları getir."""
        if self.index is None or not self.chunks:
            return []
        
        # Soruyu embedding'e çevir
        question_embedding = self._create_embedding(question)
        
        # FAISS search
        scores, indices = self.index.search(
            question_embedding.astype("float32"),
            top_k
        )
        
        # Chunk'ları getir
        retrieved = []
        for i in range(top_k):
            idx = int(indices[0][i])
            score = float(scores[0][i])
            
            if idx < len(self.chunks):
                retrieved.append({
                    "chunk": self.chunks[idx],
                    "score": score,
                    "index": idx
                })
        
        return retrieved
    
    def query(self, question: str, top_k: int = 3) -> str:
        """
        Soruyu cevapla.
        
        Args:
            question: Kullanıcı sorusu
            top_k: Kaç chunk getirilecek
        
        Returns:
            LLM tarafından üretilen cevap
        """
        # Retrieve
        retrieved_chunks = self._retrieve_chunks(question, top_k)
        
        if not retrieved_chunks:
            return "Bu konuda bilgi bulamadım. Başka bir soru sorabilir misiniz?"
        
        # Context oluştur
        context = "\n\n".join([item["chunk"] for item in retrieved_chunks])
        
        # Prompt
        prompt = f"""Aşağıdaki bilgileri kullanarak kullanıcının sorusunu cevapla.

Kurallar:
- Öncelikle verilen bilgilerden yararlan.
- Cevap bilgiler içerisinde yoksa bilmediğini söyle.
- Bilgi uydurma.
- Kullanıcı selamlama yaparsa selamlamaya cevap ver.
- Türkçe cevap ver.

Bilgiler:
{context}

Kullanıcı sorusu:
{question}
"""
        
        # LLM'den cevap al
        try:
            response = chat(
                model=self.llm_model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            return response.message.content
            
        except Exception as e:
            print(f"⚠ LLM hatası: {e}")
            return f"Bu konuda bilgi bulamadım. (Hata: {e})"
    
    def reload_vector_db(self):
        """Vector DB'yi yeniden yükle."""
        self._load_vector_db()
