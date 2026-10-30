# Hugging Face Kurulum Rehberi

## Genel Bakış

Bu proje artık **Hugging Face Transformers** entegrasyonu ile geliyor. Klasik TF-IDF + Cosine Similarity yöntemlerine ek olarak, artık daha güçlü NLP modelleri kullanabilirsiniz.

## Özellikler

### ✨ Yeni Eklenenler

1. **Sentence Transformers Embedding**
   - Model: `paraphrase-multilingual-MiniLM-L12-v2`
   - Türkçe dahil 50+ dil desteği
   - Semantik benzerlik hesaplama

2. **BERT Intent Classification**
   - Model: `bert-base-multilingual-cased`
   - Kullanıcı niyeti analizi (soru, başvuru, onay, vb.)
   - Zero-shot classification

3. **LLM Text Generation**
   - Model: `google/flan-t5-base`
   - Doğal dil cevap üretimi
   - Knowledge base entegrasyonu

4. **Hugging Face RAG Agent**
   - Embedding + Retrieval + Generation
   - Daha akıcı ve doğal cevaplar

5. **Model Manager**
   - Otomatik model indirme
   - Cache yönetimi
   - Durum takibi

## Kurulum

### 1. Python Sürümü

**Gereksinim:** Python 3.8+

```bash
python --version
```

### 2. Bağımlılıkları Yükle

#### Temel Kurulum (CPU)

```bash
pip install -r requirements.txt
```

Bu komut şunları yükler:
- `transformers>=4.35.0`
- `sentence-transformers>=2.2.2`
- `torch>=2.0.0` (CPU versiyonu)
- `tokenizers>=0.15.0`

#### GPU Kurulumu (Önerilen)

Eğer NVIDIA GPU'nuz varsa:

```bash
# Önce PyTorch GPU versiyonunu yükle
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Sonra diğer bağımlılıkları
pip install transformers sentence-transformers accelerate
```

### 3. İlk Çalıştırma

İlk çalıştırmada modeller otomatik olarak indirilecek:

```bash
python main.py
```

**İndirilen Modeller:**
- `paraphrase-multilingual-MiniLM-L12-v2` (~420 MB)
- `bert-base-multilingual-cased` (~710 MB)
- `google/flan-t5-base` (~990 MB)

**Toplam:** ~2.1 GB

### 4. Model İndirme Durumunu Kontrol Et

```bash
python -c "from src.utils import ModelManager; m = ModelManager(); m.print_status()"
```

## Kullanım

### Klasik vs Hugging Face Modu

Proje artık **hibrit** çalışır:

- **Hugging Face yüklüyse**: Embedding + LLM kullanır
- **Yükül değilse**: TF-IDF + Cosine Similarity kullanır (fallback)

### Örnek Kullanım

```python
from src.orchestrator import OrchestratorAgent

# Orchestrator'ı başlat
agent = OrchestratorAgent()

# Niyet analizi ile
response = agent.handle_input("Kartımı nasıl aktif ederim?")
print(response)

# Başvuru süreci
response = agent.handle_input("Başvuru yapmak istiyorum")
print(response)
```

### RAG Agent Kullanımı

```python
from src.agents import RAGAgent

# Hugging Face ile
rag = RAGAgent(
    knowledge_base_file="data/knowledge_base/procedures.txt",
    use_huggingface=True,
    embedding_model="paraphrase-multilingual-MiniLM-L12-v2",
    generation_model="google/flan-t5-base"
)

# Soru sor
cevap = rag.get_answer("Kartımı nasıl aktif ederim?", use_llm=True)
print(cevap)
```

### Intent Classification

```python
from src.nlp_engine import IntentClassifier

classifier = IntentClassifier()

result = classifier.predict("Kredi kartı başvurusu yapmak istiyorum")
print(f"Niyet: {result['intent']}")
print(f"Güven: {result['confidence']:.2f}")
```

## Model Yönetimi

### Cache Dizini

Modeller varsayılan olarak şu dizinde saklanır:

- **Windows:** `C:\Users\<kullanici>\.cache\huggingface`
- **Linux/Mac:** `~/.cache/huggingface`

### Cache Temizleme

```python
from src.utils import ModelManager

manager = ModelManager()

# Tüm cache'i temizle (son 7 günü koru)
deleted = manager.clear_cache(keep_recent=True)
print(f"{deleted} model silindi")

# Cache boyutu
print(f"Cache boyutu: {manager.get_cache_size_human()}")
```

### Özel Cache Dizini

```python
from src.orchestrator import OrchestratorAgent

agent = OrchestratorAgent(
    data_dir="data",
    db_dir="db"
)

# RAG Agent için özel cache
agent.rag_agent = RAGAgent(
    knowledge_base_file="data/knowledge_base/procedures.txt",
    cache_dir="C:\\ozel\\cache\\dizini"
)
```

## Test

### Hugging Face Testleri

```bash
cd tests
python test_huggingface.py
```

### Klasik MCP Testleri

```bash
cd tests
python test_mcp_tools.py
```

## Performans

### CPU vs GPU

| İşlem | CPU | GPU (RTX 3060) |
|-------|-----|----------------|
| Embedding (1 metin) | ~50ms | ~10ms |
| Intent Classification | ~100ms | ~20ms |
| LLM Generation | ~500ms | ~100ms |

### Bellek Kullanımı

- **Embedding Model:** ~500 MB RAM
- **Intent Classifier:** ~800 MB RAM
- **LLM Generator:** ~1.2 GB RAM
- **Toplam:** ~2.5 GB RAM

## Sorun Giderme

### Model İndirme Hatası

```bash
# Proxy arkadaysanız
export HTTP_PROXY=http://proxy:port
export HTTPS_PROXY=http://proxy:port

# Veya doğrudan
pip install --proxy=http://proxy:port transformers
```

### CUDA Uyumsuzluğu

```bash
# CPU-only kurulum
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Out of Memory

```python
# Daha küçük modeller kullan
rag = RAGAgent(
    embedding_model="paraphrase-MiniLM-L3-v2",  # Daha küçük
    generation_model="google/flan-t5-small"  # Daha küçük
)
```

## Model Önerileri

### Türkçe İçin En İyi Modeller

1. **Embedding:**
   - `paraphrase-multilingual-MiniLM-L12-v2` (önerilen)
   - `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (daha büyük)

2. **Intent Classification:**
   - `bert-base-multilingual-cased` (önerilen)
   - `dbmdz/bert-base-turkish-cased` (Türkçe özel)

3. **Text Generation:**
   - `google/flan-t5-base` (önerilen)
   - `mistralai/Mistral-7B-Instruct-v0.1` (daha güçlü, daha büyük)

## Lisans

Hugging Face modelleri kendi lisanslarına tabidir. Detaylar için:
- https://huggingface.co/models

## İletişim

Sorularınız için lütfen README.md dosyasını inceleyin.
