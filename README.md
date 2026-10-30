# Kredi Kartı Başvuru Agent Sistemi

## Genel Bakış

Bu proje, **Multi-Agent yapısı** ve **MCP (Model Context Protocol) benzeri Tool Kullanımı** ile kurumsal düzeyde bir orkestrasyon sergileyen CLI (Command Line Interface) uygulamasıdır.

## Temel Felsefe: MCP Simülasyonu

Bu sistemde Agent'lar işi kendileri yapmaz. Bunun yerine, sanki farklı birer MCP Sunucusuymuş gibi davranan **Tool Sınıflarını** çağırırlar:

- **Orchestrator Agent**: Kullanıcı niyetini anlar ve doğru Tool'u (MCP Server'ı) seçer.
- **Tool'lar (MCP Servers)**: Bağımsız, izole fonksiyonlardır. Sadece girdi alır, işler ve JSON çıktısı dönerler.
- **Sanal Veri Kaynağı**: Gerçek bir veritabanı olmadığı için, `data/customers.json` dosyasında önceden tanımlanmış sahte müşteri verileri kullanılır.

## Proje Yapısı

```
credit_card_agent/
├── main.py                 # Giriş noktası. CLI döngüsünü başlatır.
├── README.md               # Bu dosya
├── requirements.txt        # Bağımlılıklar (boş - sadece stdlib)
├── data/
│   ├── customers.json      # 50 sahte müşteri verisi
│   ├── products.json       # 12 kredi kartı ürünü
│   ├── rules.json          # İş kuralları (çarpan, yaş sınırı)
│   ├── templates/
│   │   ├── genel_sozlesme.txt
│   │   └── mercedes_ozel_sozlesme.txt
│   └── knowledge_base/
│       └── procedures.txt  # RAG için bilgi tabanı
├── db/
│   ├── applications.sqlite # Başvuru veritabanı
│   └── contracts/          # Oluşturulan sözleşmeler
├── src/
│   ├── __init__.py
│   ├── orchestrator.py     # Ana Agent. 5 Tool + RAG yönetir.
│   ├── agents/
│   │   └── rag_agent.py    # Bilgi asistanı
│   ├── mcp_servers/
│   │   ├── __init__.py
│   │   ├── customer_server.py      # Müşteri bilgi servisi
│   │   ├── eligibility_server.py   # Uygunluk kontrolü
│   │   ├── limit_server.py         # Limit hesaplama
│   │   ├── product_server.py       # Ürün kataloğu
│   │   └── processor_server.py     # Başvuru işleme
│   ├── nlp_engine/
│   │   ├── tokenizer.py    # Metin ön işleme
│   │   ├── tfidf.py        # TF-IDF vektörleştirme
│   │   └── vector_search.py # Cosine Similarity arama
│   └── utils/
│       ├── logger.py       # Loglama utility
│       └── db_manager.py   # Veritabanı yönetimi
└── tests/
    └── test_mcp_tools.py   # MCP Server testleri
```

## MCP Server (Tool) Tasarımı

### 1. CustomerInfoServer (Müşteri Bilgi Servisi)
- **Girdi**: `{"musteri_no": "1001"}`
- **İş Mantığı**: `data/customers.json` dosyasını okur, müşteri no ile eşleşen kaydı bulur.
- **Çıktı**: 
  ```json
  {
    "success": true,
    "data": {
      "musteri_no": "1001",
      "ad_soyad": "Ahmet Yılmaz",
      "dogum_tarihi": "1985-03-15",
      "cep_tel": "05321234567",
      "ev_adresi": "...",
      "calisma_durumu": "Sigortalı"
    }
  }
  ```

### 2. EligibilityServer (Uygunluk Kontrol Tool'u)
- **Girdi**: `{yas, calisma_durumu, cep_tel}`
- **İş Mantığı**:
  - Yaş < 18 mi? → `{"eligible": false, "reason": "Yaş sınırı"}`
  - Çalışma durumu "Belirsiz" mi? → `{"eligible": false, "reason": "Çalışma belirsiz"}`
  - Telefon geçerli mi? → Değilse `{"eligible": false, "reason": "Telefon eksik/geçersiz"}`

### 3. LimitCalculatorServer (Limit Hesaplama Tool'u)
- **Girdi**: `{gelir, musteri_risk_skoru}`
- **İş Mantığı**: `limit = gelir × çarpan × risk_skoru`
- **Çıktı**: `{"calculated_limit": 50000, "currency": "TRY", "status": "PRE_APPROVED"}`

### 4. ProductCatalogServer (Ürün Kataloğu Tool'u)
- **Girdi**: `{hesaplanan_limit, show_all}`
- **İş Mantığı**: Limit aralığına uygun kartları filtreler.
- **Çıktı**: Kart listesi (logo, limit aralıkları, aidat)

### 5. ApplicationProcessorServer (Başvuru İşlem Tool'u)
- **Girdi**: `{musteri_bilgileri, secilen_kart_id, hesaplanan_limit}`
- **İş Mantığı**:
  - Benzersiz `basvuru_no` üret
  - SQLite'a kaydet
  - Sözleşme üret (Mercedes Kart için 2 sözleşme)
- **Çıktı**: `{"success": true, "basvuru_no": "BAS...", "sozlesme_yollari": [...]}`

## Agent Mimarisi

### 1. Orchestrator Agent (Ana Beyin)
Kullanıcı etkileşimini yönetir:
1. Müşteri No ister → CustomerInfoServer'ı çağırır
2. Uygunluk kontrolü → EligibilityServer'ı çağırır
3. Gelir bilgisi ister → LimitCalculatorServer'ı çağırır
4. Kart listesi → ProductCatalogServer'ı çağırır
5. Kart seçimi → ApplicationProcessorServer'ı çağırır

### 2. RAG Agent (Bilgi Asistanı)
Kullanıcı prosedür soruları sorduğunda devreye girer:
- "Başvuru ne zaman sonuçlanır?"
- "Kartımı nasıl aktif ederim?"
- `data/knowledge_base/procedures.txt` dosyasını TF-IDF + Cosine Similarity ile tarar.

## Kurulum

### Gereksinimler
- Python 3.7+
- Ek bağımlılık yok (sadece standart kütüphaneler)

### Çalıştırma

```bash
cd credit_card_agent
python main.py
```

## Test Senaryoları

### Başarılı Başvuru Senaryosu

**Müşteri No: 1001** (Yetişkin, Sigortalı, Telefonlu)

```
Agent: Lütfen Müşteri Numaranızı girin.
Siz: 1001
Agent: Hoşgeldiniz Sayın Ahmet Yılmaz! Uygunluk kontrolünüz onaylandı.
      Şimdi aylık gelirinizi beyan eder misiniz?
Siz: 25000
Agent: Sizin için hesaplanan ön onaylı limit: 62.500 TL
      Bu limite uygun kartlar: ...
Siz: Mercedes Kart
Agent: Başvurunuz alındı. Başvuru No: BAS20231029_A4B2
      Genel sözleşme ve Mercedes Kart'a özel sözleşmeniz oluşturuldu.
```

### Test Müşteri Numaraları

| Müşteri No | Senaryo | Sonuç |
|------------|---------|-------|
| 1001 | Yetişkin, Sigortalı, Telefonlu | ✅ BAŞARILI |
| 1002 | 17 Yaşında | ❌ RED (Yaş) |
| 1003 | Çalışma durumu "Belirsiz" | ❌ RED (Çalışma) |
| 1004 | Telefonu boş/geçersiz | ❌ RED (Telefon) |
| 1005 | Yetişkin, Emekli, Telefonlu | ✅ BAŞARILI |

## Testleri Çalıştırma

```bash
cd credit_card_agent
python tests/test_mcp_tools.py
```

## NLP Motoru

Proje, harici kütüphane kullanmadan **sıfırdan** uygulanmış NLP motoru içerir:

### Tokenizer
- Metni kelimelere ayırır
- Stop words temizleme
- Noktalama ve sayı kaldırma

### TF-IDF
- Term Frequency hesapla: `TF = terim sayısı / toplam terim`
- Inverse Document Frequency: `IDF = log(N / df)`
- TF-IDF skoru: `TF × IDF`

### VectorSearch (Cosine Similarity)
- Dot product: `A · B = Σ(Ai × Bi)`
- Magnitude: `|A| = √(Σ(Ai²))`
- Cosine Similarity: `cos(θ) = (A · B) / (|A| × |B|)`

## Sözleşme Mantığı

### Genel Sözleşme
Tüm kartlar için oluşturulur:
- Müşteri bilgileri
- Kart bilgileri
- Genel hükümler

### Özel Hizmet Sözleşmesi (Sadece Mercedes Kart)
Mercedes Kart seçildiğinde ek olarak oluşturulur:
- VIP müşteri hizmetleri
- Havaalanı lounge erişimi
- Sağlık hizmetleri
- Alışveriş ayrıcalıkları
- Seyahat ayrıcalıkları

## Örnek Kullanım

```
============================================================
KREDİ KARTI BAŞVURU AGENT SİSTEMİ
============================================================

Hoşgeldiniz! Ben kredi kartı başvuru asistanınızım.

Siz: başvuru yapmak istiyorum
Agent: Lütfen Müşteri Numaranızı girin.

Siz: 1001
Agent: Hoşgeldiniz Sayın Ahmet Yılmaz!
       Sisteminizde kayıtlı bilgilerinizle uygunluk kontrolünüz yapıldı ve onaylandı.
       Şimdi aylık gelirinizi beyan eder misiniz? (örn: 25000)

Siz: 25000
Agent: Sizin için hesaplanan ön onaylı limit: 62.500 TL

       Bu limite uygun kartlar:
       - 🚗 Mercedes Kart (Limit: 20,000 - 100,000 TL, Aidat: 1,000 TL)
       - 🏆 Gold Kart (Limit: 10,000 - 50,000 TL, Aidat: 500 TL)
       - 💎 Platinum Kart (Limit: 15,000 - 75,000 TL, Aidat: 750 TL)

       Lütfen bir kart seçin (örn: Mercedes Kart, k1, Gold Kart).

Siz: Mercedes Kart
Agent: Harika! 🚗 Mercedes Kart kartını seçtiniz.
       Başvurunuzu tamamlamak için 'onayla' veya 'tamamla' yazın.

Siz: onayla
Agent: 🎉 Başvurunuz başarıyla alındı!

       Başvuru No: BAS20231029_X7Y2
       Kart: 🚗 Mercedes Kart
       Limit: 62,500 TL

       Genel sözleşme ve Özel Hizmet Sözleşmesi oluşturuldu.
       Sözleşme dosyaları kaydedildi.
```

## Soru-Cevap Özelliği

```
Siz: Başvuru ne zaman sonuçlanır?
Agent: [BAŞVURU NE ZAMAN SONUÇLANIR?]
       Kredi kartı başvuruları genellikle anında değerlendirilir.
       Uygunluk kriterlerini sağlayan müşteriler için başvuru sonucu hemen bildirilir.
       Kartınız 5-7 iş günü içinde adresinize gönderilir.

Siz: Kartımı nasıl aktif ederim?
Agent: [KARTIMI NASIL AKTİF EDERİM?]
       Kartınız elinize ulaştığında, kartın arkasında bulunan aktivasyon
       numarasını arayarak veya internet şubesi üzerinden kartınızı
       aktif edebilirsiniz.
```

## Teknik Özellikler

- **Modüler Yapı**: Her MCP Server bağımsız bir sınıf
- **Türkçe Yorumlar**: Kod içi açıklamalar Türkçe
- **Hata Yakalama**: Try-except blokları ile güvenli kod
- **SQLite**: Başvurular kalıcı olarak saklanır
- **Logger**: Detaylı loglama sistemi

## Lisans

Bu proje eğitim ve demonstrasyon amaçlıdır.

## İletişim

Proje hakkında sorularınız için lütfen README.md dosyasını inceleyin.
