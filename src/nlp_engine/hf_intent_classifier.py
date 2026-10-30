"""
Hugging Face Intent Classification Modülü
==========================================
BERT tabanlı niyet analizi için sınıflandırma modeli.
"""

import os
import json
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from transformers import pipeline
    HF_TRANSFORMERS_AVAILABLE = True
except ImportError:
    HF_TRANSFORMERS_AVAILABLE = False
    AutoTokenizer = None
    AutoModelForSequenceClassification = None
    pipeline = None


class IntentClassifier:
    """
    BERT tabanlı niyet (intent) sınıflandırıcı.
    Kullanıcı girdisinin niyetini analiz eder.
    """
    
    # Önerilen Türkçe destekli modeller
    RECOMMENDED_MODELS = {
        "multilingual": "bert-base-multilingual-cased",
        "turkish": "dbmdz/bert-base-turkish-cased",
        "turkish_sentiment": "savasy/bert-base-turkish-sentiment-cased"
    }
    
    # Niyet kategorileri
    INTENT_CATEGORIES = {
        "APPLICATION": "başvuru",  # Kredi kartı başvurusu
        "QUESTION": "soru",  # Bilgi sorusu
        "GREETING": "selamlama",  # Merhaba, hoşgeldin
        "GOODBYE": "vedalaşma",  # Görüşürüz, çıkış
        "CONFIRMATION": "onaylama",  # Evet, onaylıyorum
        "REJECTION": "reddetme",  # Hayır, iptal
        "NAVIGATION": "navigasyon",  # Geri dön, ileri git
        "UNKNOWN": "bilinmeyen"
    }
    
    def __init__(self, model_name: str = "bert-base-multilingual-cased",
                 cache_dir: Optional[str] = None,
                 custom_labels: Optional[Dict[str, str]] = None):
        """
        IntentClassifier başlatıcı metodu.
        
        Args:
            model_name: Hugging Face model adı
            cache_dir: Model cache dizini
            custom_labels: Özel niyet etiketleri
        """
        if not HF_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers kütüphanesi yüklü değil. "
                "Lütfen 'pip install transformers' ile yükleyin."
            )
        
        self.model_name = model_name
        self.cache_dir = cache_dir or os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface"
        )
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # Özel etiketler
        self.labels = custom_labels or self.INTENT_CATEGORIES
        
        # Model ve tokenizer
        self.tokenizer = None
        self.model = None
        self.classifier = None
        
        # Model'i yükle
        self._load_model()
    
    def _load_model(self) -> None:
        """Model ve tokenizer'ı yükle."""
        try:
            print(f"Intent classifier yükleniyor: {self.model_name}")
            
            # Tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            # Zero-shot classification için pipeline
            self.classifier = pipeline(
                "zero-shot-classification",
                model=self.model_name,
                tokenizer=self.tokenizer,
                cache_dir=self.cache_dir,
                device=0 if self._has_cuda() else -1
            )
            
            print(f"✓ Intent classifier başarıyla yüklendi")
        except Exception as e:
            print(f"⚠ Model yükleme hatası: {e}")
            print("Fallback: Basit keyword-based niyet analizi kullanılacak.")
            raise
    
    def _has_cuda(self) -> bool:
        """CUDA mevcut mu kontrol et."""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def predict(self, text: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Metnin niyetini tahmin et.
        
        Args:
            text: Kullanıcı metni
            top_k: En yüksek kaç tahmini döndür
            
        Returns:
            {
                "intent": "QUESTION",
                "confidence": 0.95,
                "all_predictions": [
                    {"label": "QUESTION", "score": 0.95},
                    {"label": "APPLICATION", "score": 0.03},
                    ...
                ]
            }
        """
        if self.classifier is None:
            # Fallback: Basit keyword-based analiz
            return self._fallback_predict(text)
        
        try:
            # Zero-shot classification
            candidate_labels = list(self.labels.values())
            
            result = self.classifier(
                text,
                candidate_labels=candidate_labels,
                top_k=top_k,
                truncation=True
            )
            
            # Türkçe label'dan İngilizce key'e çevir
            predictions = []
            for label, score in zip(result["labels"], result["scores"]):
                intent_key = self._label_to_key(label)
                predictions.append({
                    "label": intent_key,
                    "score": float(score)
                })
            
            # En yüksek skorlu niyet
            best_intent = predictions[0]["label"]
            best_confidence = predictions[0]["score"]
            
            return {
                "intent": best_intent,
                "confidence": best_confidence,
                "all_predictions": predictions,
                "model_used": "huggingface"
            }
        
        except Exception as e:
            print(f"⚠ Intent tahmin hatası: {e}")
            return self._fallback_predict(text)
    
    def _label_to_key(self, label: str) -> str:
        """Türkçe label'dan İngilizce key'e çevir."""
        label_lower = label.lower()
        for key, value in self.labels.items():
            if value.lower() in label_lower or label_lower in value.lower():
                return key
        return "UNKNOWN"
    
    def _fallback_predict(self, text: str) -> Dict[str, Any]:
        """
        Fallback: Basit keyword-based niyet analizi.
        Model yüklenemediğinde kullanılır.
        """
        text_lower = text.lower()
        
        # Keyword mapping
        keywords = {
            "APPLICATION": ["başvuru", "kart almak", "kredi kartı", "yeni kart"],
            "QUESTION": ["nasıl", "ne zaman", "nerede", "kim", "neden", "hangi", "nedir", "mı", "mi"],
            "GREETING": ["merhaba", "selam", "günaydın", "iyi günler", "hoşgeldin"],
            "GOODBYE": ["görüşürüz", "bay bay", "çıkış", "bitir", "sonlandır"],
            "CONFIRMATION": ["evet", "onaylıyorum", "tamam", "olur", "yes"],
            "REJECTION": ["hayır", "iptal", "vazgeçtim", "no", "cancel"],
            "NAVIGATION": ["geri", "ileri", "önceki", "sonraki", "menü"]
        }
        
        scores = {}
        for intent, words in keywords.items():
            score = sum(1 for word in words if word in text_lower)
            scores[intent] = score
        
        # En yüksek skorlu niyet
        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]
        
        # Normalized confidence
        total = sum(scores.values()) + 1
        confidence = (best_score + 1) / (total + len(scores))
        
        return {
            "intent": best_intent,
            "confidence": confidence,
            "all_predictions": [
                {"label": intent, "score": (score + 1) / (total + len(scores))}
                for intent, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
            ],
            "model_used": "fallback_keyword"
        }
    
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Birden fazla metnin niyetini tahmin et.
        
        Args:
            texts: Metin listesi
            
        Returns:
            Tahminler listesi
        """
        return [self.predict(text) for text in texts]
    
    def add_custom_intent(self, intent_key: str, label_tr: str) -> None:
        """
        Özel niyet kategorisi ekle.
        
        Args:
            intent_key: İngilizce anahtar (örn: "COMPLAINT")
            label_tr: Türkçe etiket (örn: "şikayet")
        """
        self.labels[intent_key] = label_tr
        print(f"Yeni niyet eklendi: {intent_key} -> {label_tr}")
    
    def get_intent_description(self, intent_key: str) -> str:
        """Niyet anahtarının açıklamasını döndür."""
        return self.labels.get(intent_key, "Bilinmeyen niyet")
    
    def save_model(self, save_dir: str) -> None:
        """Model'i kaydet."""
        if self.model:
            os.makedirs(save_dir, exist_ok=True)
            self.model.save_pretrained(save_dir)
            self.tokenizer.save_pretrained(save_dir)
            print(f"Model kaydedildi: {save_dir}")
    
    def load_model_from_dir(self, model_dir: str) -> None:
        """Kaydedilmiş model'i yükle."""
        if not os.path.exists(model_dir):
            raise FileNotFoundError(f"Model dizini bulunamadı: {model_dir}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.classifier = pipeline(
            "zero-shot-classification",
            model=self.model,
            tokenizer=self.tokenizer
        )
        print(f"Model yüklendi: {model_dir}")
