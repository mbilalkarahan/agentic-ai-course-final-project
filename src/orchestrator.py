"""
Orchestrator Agent - Ana Beyin
===============================
Bu agent, kullanıcı niyetini anlar ve doğru Tool'u (MCP Server'ı) seçer.
Tüm iş akışını yönetir.
"""

import os
import re
from typing import Dict, Any, List, Optional
from datetime import datetime

from .mcp_servers import (
    CustomerInfoServer,
    EligibilityServer,
    LimitCalculatorServer,
    ProductCatalogServer,
    ApplicationProcessorServer
)
from .agents import RAGAgent
from .utils import Logger

# Hugging Face Intent Classifier (opsiyonel)
try:
    from .nlp_engine import IntentClassifier, HF_AVAILABLE
except ImportError:
    HF_AVAILABLE = False
    IntentClassifier = None


class OrchestratorAgent:
    """
    Ana orkestrasyon agent'ı.
    Kullanıcı etkileşimini yönetir ve MCP server'ları çağırır.
    """
    
    def __init__(self, data_dir: str = None, db_dir: str = None):
        """
        OrchestratorAgent başlatıcı metodu.
        
        Args:
            data_dir: Veri dosyaları dizini
            db_dir: Veritabanı dizini
        """
        # Dizinleri ayarla
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
            db_dir = os.path.join(base_dir, "db")
        
        if db_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            db_dir = os.path.join(base_dir, "db")
        
        # MCP Server'ları başlat
        self.customer_server = CustomerInfoServer(data_dir=data_dir)
        self.eligibility_server = EligibilityServer()
        self.limit_server = LimitCalculatorServer(rules_file=os.path.join(data_dir, "rules.json"))
        self.product_server = ProductCatalogServer(products_file=os.path.join(data_dir, "products.json"))
        self.processor_server = ApplicationProcessorServer(db_dir=db_dir, data_dir=data_dir)
        
        # RAG Agent'ı başlat (Hugging Face desteği ile)
        self.rag_agent = RAGAgent(
            knowledge_base_file=os.path.join(data_dir, "knowledge_base", "procedures.txt"),
            use_huggingface=True
        )
        
        # Intent Classifier (Hugging Face - opsiyonel)
        self.intent_classifier = None
        if HF_AVAILABLE and IntentClassifier:
            try:
                print("Intent Classifier yükleniyor...")
                cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
                self.intent_classifier = IntentClassifier(
                    model_name="bert-base-multilingual-cased",
                    cache_dir=cache_dir
                )
                print("✓ Intent Classifier hazır")
            except Exception as e:
                print(f"⚠ Intent Classifier yüklenemedi: {e}")
                print("Fallback: Basit keyword-based niyet analizi kullanılacak")
        
        # Logger
        log_file = os.path.join(db_dir, "orchestrator.log")
        self.logger = Logger(log_file=log_file, log_level="INFO")
        
        # Oturum durumu
        self.session = {
            "musteri_no": None,
            "musteri_bilgileri": None,
            "hesaplanan_limit": None,
            "secilen_kart_id": None,
            "basvuru_tamamlandi": False
        }
        
        self.logger.info("OrchestratorAgent başlatıldı.")
        if HF_AVAILABLE:
            self.logger.info("Hugging Face modülleri aktif")
    
    def _calculate_age(self, dogum_tarihi: str) -> int:
        """Doğum tarihinden yaş hesapla."""
        try:
            from datetime import datetime
            dogum = datetime.strptime(dogum_tarihi, "%Y-%m-%d")
            today = datetime.today()
            age = today.year - dogum.year
            if (today.month, today.day) < (dogum.month, dogum.day):
                age -= 1
            return age
        except:
            return 0
    
    def _parse_gelir(self, gelir_text: str) -> Optional[float]:
        """
        Gelir metnini sayıya çevir.
        
        Args:
            gelir_text: "25000", "25.000", "25000 TL" vb.
            
        Returns:
            Float değer veya None
        """
        try:
            # TL, ₺ gibi ifadeleri kaldır
            temiz = re.sub(r'[^\d,.\s]', '', gelir_text)
            # Virgülü noktaya çevir
            temiz = temiz.replace(',', '.')
            # Noktaları kaldır (binlik ayraç)
            temiz = re.sub(r'(\d)\.(\d{3})', r'\1\2', temiz)
            return float(temiz.strip())
        except:
            return None
    
    def _detect_intent(self, text: str) -> Dict[str, Any]:
        """
        Metnin niyetini tespit et (Keyword-based - güvenilir).
        
        Hugging Face Intent Classifier çok fazla hatalı tahmin yapıyor
        (örn: "kart ne zaman gelir" -> NAVIGATION).
        Bu yüzden sadece keyword-based analiz kullanıyoruz.
        
        Args:
            text: Kullanıcı metni
            
        Returns:
            {
                "intent": "QUESTION" | "APPLICATION" | "GREETING" | "GOODBYE" | "CONFIRMATION" | "REJECTION" | "UNKNOWN",
                "confidence": float,
                "model_used": "keyword"
            }
        """
        text_lower = text.lower()
        
        # 1. SORU - ÖNCELİKLİ (soru işaretleri ve soru kelimeleri)
        soru_kelimeleri = ['nasıl', 'ne zaman', 'nerede', 'kim', 'neden', 'hangi', 'nedir', 'mı', 'mi', 'mu', 'mü', 'kaç', 'ne']
        if '?' in text or any(word in text_lower for word in soru_kelimeleri):
            return {"intent": "QUESTION", "confidence": 0.9, "model_used": "keyword"}
        
        # 2. SELAMLAMA
        greeting_words = ['merhaba', 'selam', 'günaydın', 'iyi günler', 'hoşgeldin', 'hey', 'hi', 'hello']
        if any(word in text_lower for word in greeting_words):
            return {"intent": "GREETING", "confidence": 0.9, "model_used": "keyword"}
        
        # 3. VEDALAŞMA
        goodbye_words = ['görüşürüz', 'bay bay', 'çıkış', 'bitir', 'sonlandır', 'güle güle', 'kapat', 'çık']
        if any(word in text_lower for word in goodbye_words):
            return {"intent": "GOODBYE", "confidence": 0.9, "model_used": "keyword"}
        
        # 4. ONAYLAMA
        confirm_words = ['evet', 'onaylıyorum', 'tamam', 'olur', 'yes', 'onayla', 'devam', 'ileri', 'tabii', 'kesinlikle']
        if any(word in text_lower for word in confirm_words):
            return {"intent": "CONFIRMATION", "confidence": 0.9, "model_used": "keyword"}
        
        # 5. REDDETME
        reject_words = ['hayır', 'iptal', 'vazgeçtim', 'no', 'cancel', 'dur', 'yeter', 'sadece', 'değil']
        if any(word in text_lower for word in reject_words):
            return {"intent": "REJECTION", "confidence": 0.9, "model_used": "keyword"}
        
        # 6. BAŞVURU (sadece yukarıdakiler değilse)
        application_words = ['başvuru', 'kart almak', 'kredi kartı', 'yeni kart', 'başvur', 'almak istiyorum', 'yapmak istiyorum']
        if any(word in text_lower for word in application_words):
            return {"intent": "APPLICATION", "confidence": 0.8, "model_used": "keyword"}
        
        # 7. BİLİNMEYEN
        return {"intent": "UNKNOWN", "confidence": 0.5, "model_used": "keyword"}
    
    def _is_question(self, text: str) -> bool:
        """
        Metnin soru olup olmadığını kontrol et.
        
        Args:
            text: Kullanıcı metni
            
        Returns:
            Soru ise True
        """
        intent_result = self._detect_intent(text)
        return intent_result["intent"] == "QUESTION"
    
    def reset_session(self) -> None:
        """Oturumu sıfırla."""
        self.session = {
            "musteri_no": None,
            "musteri_bilgileri": None,
            "hesaplanan_limit": None,
            "secilen_kart_id": None,
            "basvuru_tamamlandi": False
        }
        self.logger.info("Oturum sıfırlandı.")
    
    def handle_input(self, user_input: str) -> str:
        """
        Kullanıcı girdisini işle (LLM niyet analizi ile).
        
        Args:
            user_input: Kullanıcı mesajı
            
        Returns:
            Agent cevabı
        """
        user_input = user_input.strip()
        self.logger.info(f"Kullanıcı girdisi: {user_input}")
        
        # Boş girdi
        if not user_input:
            return "Lütfen bir şeyler yazın."
        
        # Niyet analizi yap
        intent_result = self._detect_intent(user_input)
        intent = intent_result["intent"]
        confidence = intent_result["confidence"]
        model_used = intent_result["model_used"]
        
        self.logger.debug(f"Niyet: {intent} (güven: {confidence:.2f}, model: {model_used})")
        
        # Selamlama
        if intent == "GREETING":
            return "Merhaba! Ben kredi kartı başvuru asistanınızım. Size nasıl yardımcı olabilirim?\n\nBaşvuru yapmak için 'başvuru yapmak istiyorum' yazabilir veya prosedür soruları sorabilirsiniz."
        
        # Vedalaşma
        if intent == "GOODBYE":
            return "Teşekkürler! İyi günler dileriz. Hoşça kalın!"
        
        # Reddetme (başvuru sürecindeyse)
        if intent == "REJECTION":
            if self.session["musteri_no"] and not self.session["basvuru_tamamlandi"]:
                self.reset_session()
                return "Anladım, başvuru sürecini iptal ettim. Yeni bir başvuru yapmak isterseniz lütfen Müşteri Numaranızı girin."
            else:
                return "Anladım. Başka bir konuda yardımcı olabilir miyim?"
        
        # Soru (RAG Agent devreye girer) - Müşteri no gerekmez!
        if intent == "QUESTION":
            # LLM ile daha doğal cevap
            rag_response = self.rag_agent.get_answer(user_input, use_llm=True)
            return rag_response
        
        # Başvuru süreci yönetimi (sadece APPLICATION intent'i için)
        if self.session["basvuru_tamamlandi"]:
            # Yeni başvuru için sıfırla
            if user_input.lower() in ["yeni başvuru", "yeni basvuru", "başka başvuru", "başka basvuru", "evet", "e"]:
                self.reset_session()
                return "Yeni başvuru için lütfen Müşteri Numaranızı girin."
            else:
                return "Başvuru süreci tamamlandı. Yeni başvuru için 'yeni başvuru' yazabilirsiniz."
        
        # Adım 1: Müşteri no alınmadıysa (sadece APPLICATION intent'i için)
        if not self.session["musteri_no"]:
            # APPLICATION intent'i değilse, soruyu cevapla
            if intent != "APPLICATION":
                rag_response = self.rag_agent.get_answer(user_input, use_llm=True)
                return rag_response
            
            # Müşteri no'yu提取 et
            musteri_no_match = re.search(r'\d{4}', user_input)
            if musteri_no_match:
                musteri_no = musteri_no_match.group()
                return self._process_musteri_no(musteri_no)
            else:
                return "Lütfen 4 haneli Müşteri Numaranızı girin (örn: 1001)."
        
        # Adım 2: Müşteri bilgileri alındı, uygunluk kontrolü yapılacak
        if self.session["musteri_bilgileri"] and not self.session["hesaplanan_limit"]:
            # Bu aşamada gelir bilgisi istenir
            gelir = self._parse_gelir(user_input)
            if gelir is None:
                return "Lütfen geçerli bir gelir tutarı girin (örn: 25000)."
            return self._process_gelir(gelir)
        
        # Adım 3: Limit hesaplandı, kart seçimi yapılacak
        if self.session["hesaplanan_limit"] and not self.session["secilen_kart_id"]:
            return self._process_kart_secimi(user_input)
        
        # Adım 4: Kart seçildi, başvuru tamamlanacak
        if self.session["secilen_kart_id"]:
            return self._process_basvuru_tamamla()
        
        return "Anlamadım. Lütfen tekrar deneyin."
    
    def _process_musteri_no(self, musteri_no: str) -> str:
        """
        Müşteri numarasını işle.
        
        Args:
            musteri_no: Müşteri numarası
            
        Returns:
            Agent cevabı
        """
        # CustomerInfoServer'ı çağır
        customer_response = self.customer_server.call({"musteri_no": musteri_no})
        
        if not customer_response["success"]:
            self.logger.warning(f"Müşteri bulunamadı: {musteri_no}")
            return f"Müşteri bulunamadı. Lütfen geçerli bir müşteri numarası girin.\n\nHata: {customer_response.get('error', 'Bilinmeyen hata')}"
        
        # Müşteri bilgilerini kaydet
        musteri_data = customer_response["data"]
        self.session["musteri_no"] = musteri_no
        self.session["musteri_bilgileri"] = musteri_data
        
        self.logger.info(f"Müşteri bilgileri alındı: {musteri_data['ad_soyad']}")
        
        # Yaş hesapla
        yas = self._calculate_age(musteri_data["dogum_tarihi"])
        
        # EligibilityServer'ı çağır
        eligibility_input = {
            "yas": yas,
            "calisma_durumu": musteri_data["calisma_durumu"],
            "cep_tel": musteri_data["cep_tel"]
        }
        eligibility_response = self.eligibility_server.call(eligibility_input)
        
        if not eligibility_response["eligible"]:
            reason = eligibility_response["reason"]
            aciklama = eligibility_response.get("details", {}).get("aciklama", "")
            
            self.logger.warning(f"Uygunluk sağlanmadı: {reason}")
            
            # Kullanıcı dostu mesaj
            if reason == "Yaş sınırı":
                return f"Sayın {musteri_data['ad_soyad']}, yaşınız {yas} olduğu için başvuru yapamazsınız. (Minimum yaş: 18)"
            elif reason == "Çalışma belirsiz":
                return f"Sayın {musteri_data['ad_soyad']}, çalışma durumunuz belirsiz olduğu için başvuru yapamazsınız."
            elif reason == "Telefon eksik/geçersiz":
                return f"Sayın {musteri_data['ad_soyad']}, sisteminizde geçerli bir telefon numarası bulunamadı."
            else:
                return f"Sayın {musteri_data['ad_soyad']}, {aciklama}"
        
        # Uygunluk onaylandı
        self.logger.info("Uygunluk onaylandı.")
        
        return (
            f"Hoşgeldiniz Sayın {musteri_data['ad_soyad']}!\n\n"
            f"Sisteminizde kayıtlı bilgilerinizle uygunluk kontrolünüz yapıldı ve onaylandı.\n\n"
            f"Şimdi aylık gelirinizi beyan eder misiniz? (örn: 25000)"
        )
    
    def _process_gelir(self, gelir: float) -> str:
        """
        Gelir bilgisini işle.
        
        Args:
            gelir: Aylık gelir
            
        Returns:
            Agent cevabı
        """
        # LimitCalculatorServer'ı çağır
        limit_response = self.limit_server.call({
            "gelir": gelir,
            "musteri_risk_skoru": 1.0  # Varsayılan risk skoru
        })
        
        hesaplanan_limit = limit_response["calculated_limit"]
        self.session["hesaplanan_limit"] = hesaplanan_limit
        
        self.logger.info(f"Gelir: {gelir}, Hesaplanan limit: {hesaplanan_limit}")
        
        # ProductCatalogServer'ı çağır (filtrelenmiş kartlar)
        products_response = self.product_server.call({
            "hesaplanan_limit": hesaplanan_limit,
            "show_all": False
        })
        
        # Kartları formatla
        kart_listesi = []
        for kart in products_response["products"]:
            kart_listesi.append(f"  - {kart['logo']} {kart['name']} (Limit: {kart['min_limit']:,} - {kart['max_limit']:,} TL, Aidat: {kart['aidat']:,} TL)")
        
        if not kart_listesi:
            return (
                f"Sizin için hesaplanan ön onaylı limit: {hesaplanan_limit:,} TL\n\n"
                f"Ancak bu limite uygun kart bulunamadı. 'tüm kartları göster' yazarak diğer seçenekleri görebilirsiniz."
            )
        
        return (
            f"Sizin için hesaplanan ön onaylı limit: {hesaplanan_limit:,} TL\n\n"
            f"Bu limite uygun kartlar:\n\n"
            + "\n".join(kart_listesi) +
            f"\n\nLütfen bir kart seçin (örn: Mercedes Kart, k1, Gold Kart).\n"
            f"Tüm kartları görmek için 'tüm kartları göster' yazabilirsiniz."
        )
    
    def _process_kart_secimi(self, user_input: str) -> str:
        """
        Kart seçimini işle.
        
        Args:
            user_input: Kullanıcı girdisi
            
        Returns:
            Agent cevabı
        """
        user_input_lower = user_input.lower()
        
        # Tüm kartları göster
        if "tüm kartları göster" in user_input_lower or "tum kartlari goster" in user_input_lower:
            products_response = self.product_server.call({
                "hesaplanan_limit": 0,
                "show_all": True
            })
            
            kart_listesi = []
            for kart in products_response["products"]:
                kart_listesi.append(f"  - {kart['id']}: {kart['logo']} {kart['name']} (Limit: {kart['min_limit']:,} - {kart['max_limit']:,} TL, Aidat: {kart['aidat']:,} TL)")
            
            return (
                "Tüm kartlar:\n\n"
                + "\n".join(kart_listesi) +
                f"\n\nLütfen bir kart seçin (örn: Mercedes Kart, k1)."
            )
        
        # Kart ara (ID veya isim)
        secilen_kart = None
        
        # Önce ID ile ara
        kart_id_match = re.search(r'k\d+', user_input_lower)
        if kart_id_match:
            kart_id = kart_id_match.group()
            secilen_kart = self.product_server.get_product_by_id(kart_id)
        
        # İsim ile ara (eğer ID bulunamadıysa)
        if not secilen_kart:
            for kart in self.product_server.products:
                if kart["name"].lower() in user_input_lower:
                    secilen_kart = kart
                    break
        
        if not secilen_kart:
            return "Kart bulunamadı. Lütfen geçerli bir kart ID'si veya adı girin (örn: k1, Mercedes Kart)."
        
        # Limit kontrolü
        hesaplanan_limit = self.session["hesaplanan_limit"]
        if hesaplanan_limit < secilen_kart["min_limit"]:
            return (
                f"Üzgünüz, seçtiğiniz {secilen_kart['name']} için minimum limit {secilen_kart['min_limit']:,} TL.\n"
                f"Sizin limitiniz: {hesaplanan_limit:,} TL\n\n"
                f"Lütfen daha düşük limitli bir kart seçin."
            )
        
        if hesaplanan_limit > secilen_kart["max_limit"]:
            return (
                f"Üzgünüz, seçtiğiniz {secilen_kart['name']} için maksimum limit {secilen_kart['max_limit']:,} TL.\n"
                f"Sizin limitiniz: {hesaplanan_limit:,} TL\n\n"
                f"Lütfen daha yüksek limitli bir kart seçin."
            )
        
        # Kart seçimi kaydet
        self.session["secilen_kart_id"] = secilen_kart["id"]
        
        self.logger.info(f"Kart seçildi: {secilen_kart['name']}")
        
        return (
            f"Harika! {secilen_kart['logo']} {secilen_kart['name']} kartını seçtiniz.\n\n"
            f"Başvurunuzu tamamlamak için 'onayla' veya 'tamamla' yazın."
        )
    
    def _process_basvuru_tamamla(self) -> str:
        """
        Başvuruyu tamamla.
        
        Returns:
            Agent cevabı
        """
        # ApplicationProcessorServer'ı çağır
        processor_response = self.processor_server.call({
            "musteri_bilgileri": self.session["musteri_bilgileri"],
            "secilen_kart_id": self.session["secilen_kart_id"],
            "hesaplanan_limit": self.session["hesaplanan_limit"]
        })
        
        if not processor_response["success"]:
            self.logger.error(f"Başvuru başarısız: {processor_response.get('error')}")
            return f"Başvuru sırasında bir hata oluştu: {processor_response.get('error', 'Bilinmeyen hata')}"
        
        # Başvuru başarılı
        self.session["basvuru_tamamlandi"] = True
        
        basvuru_no = processor_response["basvuru_no"]
        sozlesme_yollari = processor_response["sozlesme_yollari"]
        kart_adi = processor_response["kart_adi"]
        kart_logo = processor_response["kart_logo"]
        limit = processor_response["limit"]
        
        self.logger.info(f"Başvuru tamamlandı: {basvuru_no}")
        
        sozlesme_bilgisi = ""
        if len(sozlesme_yollari) == 2:
            sozlesme_bilgisi = "Genel sözleşme ve Özel Hizmet Sözleşmesi oluşturuldu."
        else:
            sozlesme_bilgisi = "Genel sözleşme oluşturuldu."
        
        return (
            f"🎉 Başvurunuz başarıyla alındı!\n\n"
            f"Başvuru No: {basvuru_no}\n"
            f"Kart: {kart_logo} {kart_adi}\n"
            f"Limit: {limit:,} TL\n\n"
            f"{sozlesme_bilgisi}\n\n"
            f"Sözleşme dosyaları kaydedildi.\n\n"
            f"Yeni başvuru için 'yeni başvuru' yazabilirsiniz."
        )
    
    def get_session_status(self) -> Dict[str, Any]:
        """
        Oturum durumunu getir.
        
        Returns:
            Oturum bilgileri
        """
        return {
            "musteri_no": self.session["musteri_no"],
            "musteri_ad_soyad": self.session["musteri_bilgileri"].get("ad_soyad") if self.session["musteri_bilgileri"] else None,
            "hesaplanan_limit": self.session["hesaplanan_limit"],
            "secilen_kart_id": self.session["secilen_kart_id"],
            "basvuru_tamamlandi": self.session["basvuru_tamamlandi"]
        }
