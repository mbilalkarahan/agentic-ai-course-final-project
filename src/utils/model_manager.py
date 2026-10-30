"""
Model Manager - Hugging Face Model Yönetimi
============================================
Modelleri indirir, cache'ler ve yönetir.
"""

import os
import json
from typing import Dict, Any, List, Optional
from datetime import datetime


class ModelManager:
    """
    Hugging Face modelleri için yönetim sınıfı.
    Model indirme, cache yönetimi ve durum takibi yapar.
    """
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        ModelManager başlatıcı metodu.
        
        Args:
            cache_dir: Model cache dizini
        """
        if cache_dir is None:
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        
        self.cache_dir = cache_dir
        self.models_dir = os.path.join(cache_dir, "models")
        self.metadata_file = os.path.join(cache_dir, "models_metadata.json")
        
        # Dizinleri oluştur
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Metadata yükle
        self.models_metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Model metadata'sını yükle."""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                pass
        return {}
    
    def _save_metadata(self) -> None:
        """Model metadata'sını kaydet."""
        with open(self.metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.models_metadata, f, ensure_ascii=False, indent=2)
    
    def register_model(self, model_name: str, model_type: str, 
                      status: str = "downloading") -> None:
        """
        Model'i metadata'ya kaydet.
        
        Args:
            model_name: Model adı (örn: "paraphrase-multilingual-MiniLM-L12-v2")
            model_type: Model tipi ("embedding", "intent", "generation")
            status: Durum ("downloading", "ready", "failed")
        """
        safe_name = model_name.replace("/", "_")
        
        self.models_metadata[safe_name] = {
            "model_name": model_name,
            "model_type": model_type,
            "status": status,
            "download_start": datetime.now().isoformat(),
            "cache_path": os.path.join(self.models_dir, safe_name)
        }
        
        self._save_metadata()
    
    def mark_model_ready(self, model_name: str) -> None:
        """Model'i hazır olarak işaretle."""
        safe_name = model_name.replace("/", "_")
        
        if safe_name in self.models_metadata:
            self.models_metadata[safe_name]["status"] = "ready"
            self.models_metadata[safe_name]["download_end"] = datetime.now().isoformat()
            self._save_metadata()
    
    def mark_model_failed(self, model_name: str, error: str) -> None:
        """Model indirmesini başarısız olarak işaretle."""
        safe_name = model_name.replace("/", "_")
        
        if safe_name in self.models_metadata:
            self.models_metadata[safe_name]["status"] = "failed"
            self.models_metadata[safe_name]["error"] = error
            self._save_metadata()
    
    def get_model_status(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Model durumunu getir."""
        safe_name = model_name.replace("/", "_")
        return self.models_metadata.get(safe_name)
    
    def list_models(self) -> List[Dict[str, Any]]:
        """Tüm modelleri listele."""
        return list(self.models_metadata.values())
    
    def get_cache_size(self) -> int:
        """Cache boyutunu hesapla (byte)."""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(self.cache_dir):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                if os.path.exists(filepath):
                    total_size += os.path.getsize(filepath)
        return total_size
    
    def get_cache_size_human(self) -> str:
        """Cache boyutunu insan dostu formatta döndür."""
        size = self.get_cache_size()
        
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size < 1024.0:
                return f"{size:.2f} {unit}"
            size /= 1024.0
        
        return f"{size:.2f} PB"
    
    def clear_cache(self, keep_recent: bool = True) -> int:
        """
        Cache'i temizle.
        
        Args:
            keep_recent: Son 7 gün içinde indirilenleri koru
            
        Returns:
            Silinen dosya sayısı
        """
        import shutil
        from datetime import timedelta
        
        deleted_count = 0
        now = datetime.now()
        
        for model_name, metadata in list(self.models_metadata.items()):
            # Son 7 gün içinde indirilenleri koru
            if keep_recent:
                try:
                    download_time = datetime.fromisoformat(metadata["download_end"])
                    if now - download_time < timedelta(days=7):
                        continue
                except:
                    pass
            
            # Model dizinini sil
            model_path = metadata.get("cache_path")
            if model_path and os.path.exists(model_path):
                try:
                    shutil.rmtree(model_path)
                    deleted_count += 1
                except Exception as e:
                    print(f"⚠ Silme hatası: {model_path} - {e}")
            
            # Metadata'dan çıkar
            del self.models_metadata[model_name]
        
        self._save_metadata()
        return deleted_count
    
    def download_progress(self, model_name: str) -> Dict[str, Any]:
        """
        İndirme ilerlemesini hesapla.
        
        Args:
            model_name: Model adı
            
        Returns:
            {
                "status": "downloading" | "ready" | "failed",
                "progress": 0-100,
                "size_mb": float
            }
        """
        safe_name = model_name.replace("/", "_")
        metadata = self.models_metadata.get(safe_name)
        
        if not metadata:
            return {"status": "not_found", "progress": 0, "size_mb": 0}
        
        status = metadata.get("status", "unknown")
        
        # Model dizini boyutu
        model_path = metadata.get("cache_path")
        size_mb = 0
        
        if model_path and os.path.exists(model_path):
            for dirpath, dirnames, filenames in os.walk(model_path):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.exists(filepath):
                        size_mb += os.path.getsize(filepath) / (1024 * 1024)
        
        # İlerleme tahmini
        if status == "ready":
            progress = 100
        elif status == "downloading":
            # Basit tahmin: 500MB tam, şu anki boyut / 500
            progress = min(100, (size_mb / 500) * 100)
        else:
            progress = 0
        
        return {
            "status": status,
            "progress": round(progress, 1),
            "size_mb": round(size_mb, 2)
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """Model istatistiklerini döndür."""
        models = self.list_models()
        
        ready_count = sum(1 for m in models if m.get("status") == "ready")
        failed_count = sum(1 for m in models if m.get("status") == "failed")
        downloading_count = sum(1 for m in models if m.get("status") == "downloading")
        
        return {
            "total_models": len(models),
            "ready": ready_count,
            "failed": failed_count,
            "downloading": downloading_count,
            "cache_size": self.get_cache_size_human(),
            "cache_dir": self.cache_dir
        }
    
    def print_status(self) -> None:
        """Model durumunu konsola yazdır."""
        stats = self.get_statistics()
        
        print("\n" + "=" * 50)
        print("HUGGING FACE MODEL DURUMU")
        print("=" * 50)
        print(f"Toplam Model: {stats['total_models']}")
        print(f"✓ Hazır: {stats['ready']}")
        print(f"⚠ Başarısız: {stats['failed']}")
        print(f"⏳ İndiriliyor: {stats['downloading']}")
        print(f"💾 Cache Boyutu: {stats['cache_size']}")
        print(f"📁 Cache Dizini: {stats['cache_dir']}")
        print("=" * 50)
        
        # Model detayları
        models = self.list_models()
        if models:
            print("\nMODELLER:")
            for model in models:
                status_icon = "✓" if model.get("status") == "ready" else "⚠" if model.get("status") == "failed" else "⏳"
                print(f"  {status_icon} {model['model_name']} ({model['model_type']})")
        print()
