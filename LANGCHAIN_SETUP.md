# LangChain + Ollama Kurulumu

## Gereksinimler

1. **Ollama** yüklü olmalı: https://ollama.com
2. **Python 3.10+**
3. **llama3.2** modeli (veya başka bir model)

## Kurulum Adımları

### 1. Ollama'yı Kurun

**Mac için:**
```bash
brew install ollama
```

**Windows için:**
- https://ollama.com/download adresinden indirin

### 2. Model İndirin

```bash
ollama pull llama3.2
```

Alternatif modeller:
```bash
ollama pull mistral        # Mistral 7B
ollama pull gemma2         # Google Gemma 2
ollama pull phi3           # Microsoft Phi-3
```

### 3. Python Bağımlılıklarını Yükleyin

```bash
cd credit_card_agent
pip install -r requirements.txt
```

### 4. Ollama Server'ı Başlatın

```bash
ollama serve
```

Varsayılan olarak `http://localhost:11434` adresinde çalışır.

### 5. Agent'ı Çalıştırın

```bash
python main.py
```

## Kullanım

### Soru Sorma
```
Siz: Kartımı nasıl aktif ederim?
Agent: Kartınızı aktif etmek için...
```

### Başvuru Yapma
```
Siz: Başvuru yapmak istiyorum
Agent: Lütfen 4 haneli müşteri numaranızı girin.

Siz: 1001
Agent: Hoşgeldiniz Sayın Ahmet Yılmaz...
```

## Model Değiştirme

`main.py` içinde model_name parametresini değiştirin:

```python
orchestrator = LangChainOrchestrator(
    model_name="mistral",  # veya "gemma2", "phi3"
    base_url="http://localhost:11434"
)
```

## Sorun Giderme

### "Connection refused" hatası
Ollama server çalışmıyor. Başlatın:
```bash
ollama serve
```

### "Model not found" hatası
Modeli indirin:
```bash
ollama pull llama3.2
```

### Yavaş yanıt
Daha küçük model deneyin:
```bash
ollama pull phi3
```

## LangChain Araçları

Agent şu araçları kullanabilir:

- `get_customer_info`: Müşteri bilgilerini getir
- `check_eligibility`: Uygunluk kontrolü yap
- `calculate_limit`: Kredi limiti hesapla
- `get_products`: Uygun kartları listele
- `submit_application`: Başvuruyu tamamla
- `get_session_status`: Oturum durumunu göster
- `reset_session`: Oturumu sıfırla

## Avantajlar

✅ **LLM tabanlı niyet analizi** - Keyword yok
✅ **Doğal dil anlama** - Her türlü soruyu anlar
✅ **Araç kullanımı** - MCP server'ları akıllıca kullanır
✅ **Esneklik** - Farklı Ollama modelleri ile çalışır
✅ **Açıklanabilirlik** - Agent ne yaptığını anlatır
