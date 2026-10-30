"""
Hugging Face Text Generation Modülü
=====================================
LLM ile doğal dil cevapları üretir.
"""

import os
from typing import Dict, Any, List, Optional, Tuple
import json

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    HF_GENERATION_AVAILABLE = True
except ImportError:
    HF_GENERATION_AVAILABLE = False
    AutoTokenizer = None
    AutoModelForCausalLM = None
    pipeline = None


class TextGenerator:
    """
    LLM tabanlı metin üretici.
    Knowledge base'ten alınan bilgileri doğal dile çevirir.
    """
    
    # Önerilen Türkçe destekli modeller
    RECOMMENDED_MODELS = {
        "turkish_small": "dbmdz/bert-base-turkish-cased",
        "turkish_medium": "airesearch/dolphin-turkish-7b",
        "multilingual": "google/flan-t5-base",
        "instruction": "mistralai/Mistral-7B-Instruct-v0.1"
    }
    
    # Cevap şablonları
    RESPONSE_TEMPLATES = {
        "greeting": "Merhaba! Ben kredi kartı başvuru asistanınızım. Size nasıl yardımcı olabilirim?",
        "goodbye": "Teşekkürler! İyi günler dileriz.",
        "confirmation": "Harika! İşleminiz başarıyla tamamlandı.",
        "apology": "Üzgünüm, bu konuda size yardımcı olamıyorum.",
        "clarification": "Daha fazla bilgi verebilir misiniz?"
    }
    
    def __init__(self, model_name: str = "google/flan-t5-base",
                 cache_dir: Optional[str] = None,
                 max_length: int = 512,
                 temperature: float = 0.7):
        """
        TextGenerator başlatıcı metodu.
        
        Args:
            model_name: Hugging Face model adı
            cache_dir: Model cache dizini
            max_length: Maksimum cevap uzunluğu
            temperature: Cevap çeşitliliği (0-1 arası)
        """
        if not HF_GENERATION_AVAILABLE:
            raise ImportError(
                "transformers kütüphanesi yüklü değil. "
                "Lütfen 'pip install transformers' ile yükleyin."
            )
        
        self.model_name = model_name
        self.cache_dir = cache_dir or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface"
        )
        os.makedirs(self.cache_dir, exist_ok=True)
        
        self.max_length = max_length
        self.temperature = temperature
        
        # Model ve tokenizer
        self.tokenizer = None
        self.model = None
        self.generator = None
        
        # Model'i yükle
        self._load_model()
    
    def _load_model(self) -> None:
        """Model ve tokenizer'ı yükle."""
        try:
            print(f"Text generation modeli yükleniyor: {self.model_name}")
            
            # Tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                trust_remote_code=True
            )
            
            # Model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                device_map="auto" if self._has_cuda() else None,
                trust_remote_code=True
            )
            
            # Generation pipeline
            self.generator = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                cache_dir=self.cache_dir,
                device=0 if self._has_cuda() else -1,
                max_length=self.max_length,
                temperature=self.temperature,
                do_sample=True,
                top_p=0.95,
                repetition_penalty=1.2
            )
            
            print(f"✓ Text generation modeli başarıyla yüklendi")
        except Exception as e:
            print(f"⚠ Model yükleme hatası: {e}")
            print("Fallback: Template-based cevaplar kullanılacak.")
            raise
    
    def _has_cuda(self) -> bool:
        """CUDA mevcut mu kontrol et."""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def generate(self, prompt: str, 
                 context: Optional[str] = None,
                 max_new_tokens: int = 128) -> str:
        """
        Cevap üret.
        
        Args:
            prompt: Kullanıcı prompt'u
            context: Ek bağlam (knowledge base paragrafı vb.)
            max_new_tokens: Maksimum yeni token sayısı
            
        Returns:
            Üretilen cevap metni
        """
        if self.generator is None:
            # Fallback: Template-based cevap
            return self._fallback_generate(prompt, context)
        
        try:
            # Prompt'u oluştur
            if context:
                full_prompt = f"""
Bağlam: {context}

Soru: {prompt}

Cevap: """
            else:
                full_prompt = f"Soru: {prompt}\n\nCevap: "
            
            # Generation
            result = self.generator(
                full_prompt,
                max_new_tokens=max_new_tokens,
                num_return_sequences=1,
                truncation=True
            )
            
            # Cevabı çıkar
            generated_text = result[0]["generated_text"]
            
            # Prompt'u çıkar ve sadece cevabı al
            if "Cevap: " in generated_text:
                answer = generated_text.split("Cevap: ")[-1].strip()
            else:
                answer = generated_text.strip()
            
            # Temizle
            answer = self._clean_response(answer)
            
            return answer
        
        except Exception as e:
            print(f"⚠ Generation hatası: {e}")
            return self._fallback_generate(prompt, context)
    
    def _clean_response(self, text: str) -> str:
        """Cevabı temizle (gereksiz karakterleri kaldır)."""
        # Fazla boşlukları temizle
        text = " ".join(text.split())
        
        # Özel karakterleri temizle (ama Türkçe karakterleri koru)
        import re
        text = re.sub(r'[^\w\s.,!?;:ğüşöçıĞÜŞÖÇİ-]', '', text)
        
        return text
    
    def _fallback_generate(self, prompt: str, 
                          context: Optional[str] = None) -> str:
        """
        Fallback: Template-based cevap üretimi.
        Model yüklenemediğinde kullanılır.
        """
        prompt_lower = prompt.lower()
        
        # Basit keyword eşleştirme
        if any(word in prompt_lower for word in ["merhaba", "selam", "günaydın"]):
            return self.RESPONSE_TEMPLATES["greeting"]
        
        if any(word in prompt_lower for word in ["görüşürüz", "çıkış", "bay bay"]):
            return self.RESPONSE_TEMPLATES["goodbye"]
        
        if any(word in prompt_lower for word in ["evet", "onaylıyorum", "tamam"]):
            return self.RESPONSE_TEMPLATES["confirmation"]
        
        # Context varsa kullan
        if context:
            return f"[Bilgi]\n{context}\n\nBu konuda başka sorunuz var mı?"
        
        return self.RESPONSE_TEMPLATES["apology"]
    
    def generate_with_templates(self, intent: str, 
                               context: Optional[str] = None,
                               variables: Optional[Dict[str, str]] = None) -> str:
        """
        Intent'e göre template-based cevap üret.
        
        Args:
            intent: Niyet kategorisi
            context: Ek bağlam
            variables: Template değişkenleri
            
        Returns:
            Cevap metni
        """
        templates = {
            "APPLICATION_START": "Harika! Başvuru sürecini başlatalım. Lütfen Müşteri Numaranızı girin.",
            "ELIGIBILITY_APPROVED": "Tebrikler! Uygunluk kontrolünüz onaylandı. Şimdi gelir bilgilerinizi girelim.",
            "ELIGIBILITY_REJECTED": "Üzgünüm, uygunluk kriterlerini sağlayamadınız. {reason}",
            "LIMIT_CALCULATED": "Sizin için hesaplanan limit: {limit} TL. Bu limite uygun kartları gösteriyorum.",
            "CARD_SELECTED": "Mükemmel! {card_name} kartını seçtiniz. Başvurunuzu tamamlamak için 'onayla' yazın.",
            "APPLICATION_COMPLETE": "🎉 Başvurunuz başarıyla alındı! Başvuru No: {basvuru_no}",
            "QUESTION_ANSWER": "{context}",
            "GREETING": "Merhaba! Size nasıl yardımcı olabilirim?",
            "GOODBYE": "Teşekkürler! İyi günler dileriz.",
            "CONFIRMATION": "İşleminiz onaylandı.",
            "REJECTION": "Anladım, işlemi iptal ediyorum.",
            "UNKNOWN": "Anlamadım. Lütfen daha açık ifade eder misiniz?"
        }
        
        template = templates.get(intent, templates["UNKNOWN"])
        
        # Değişkenleri yerine koy
        if variables:
            for key, value in variables.items():
                template = template.replace("{" + key + "}", str(value))
        
        # Context ekle
        if context and "{context}" in template:
            template = template.replace("{context}", context)
        
        return template
    
    def paraphrase(self, text: str) -> str:
        """
        Metni yeniden ifade et (paraphrase).
        
        Args:
            text: Yeniden ifade edilecek metin
            
        Returns:
            Paraphrased metin
        """
        prompt = f"Bu metni farklı kelimelerle ifade et: {text}"
        return self.generate(prompt, max_new_tokens=64)
    
    def summarize(self, text: str, max_length: int = 50) -> str:
        """
        Metni özetle.
        
        Args:
            text: Özetlenecek metin
            max_length: Maksimum özet uzunluğu
            
        Returns:
            Özet metin
        """
        prompt = f"Bu metni kısaca özetle: {text}"
        return self.generate(prompt, max_new_tokens=max_length)
    
    def explain(self, concept: str, level: str = "basit") -> str:
        """
        Bir kavramı açıkla.
        
        Args:
            concept: Açıklanacak kavram
            level: Açıklama seviyesi ("basit", "orta", "ileri")
            
        Returns:
            Açıklama metni
        """
        prompt = f"{concept} kavramını {level} bir dille açıkla."
        return self.generate(prompt, max_new_tokens=128)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Model bilgilerini döndür."""
        return {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "temperature": self.temperature,
            "cache_dir": self.cache_dir,
            "available": HF_GENERATION_AVAILABLE,
            "cuda_available": self._has_cuda()
        }
    
    def save_model(self, save_dir: str) -> None:
        """Model'i kaydet."""
        if self.model:
            os.makedirs(save_dir, exist_ok=True)
            self.model.save_pretrained(save_dir)
            self.tokenizer.save_pretrained(save_dir)
            print(f"Model kaydedildi: {save_dir}")
