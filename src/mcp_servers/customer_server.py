"""
CustomerInfoServer - Müşteri Bilgi Servisi (MCP Server Simülasyonu)
===================================================================
Bu sınıf, bir MCP sunucusu gibi davranarak müşteri veritabanından
müşteri bilgilerini sorgular ve JSON formatında döndürür.
"""

import json
import os
from typing import Dict, Any


class CustomerInfoServer:
    """
    Müşteri bilgi sorgulama MCP sunucusu simülasyonu.
    data/customers.json dosyasından müşteri bilgilerini okur.
    """
    
    def __init__(self, data_dir: str = None):
        """
        CustomerInfoServer başlatıcı metodu.
        
        Args:
            data_dir: Veri dosyalarının bulunduğu dizin. Varsayılan: data/
        """
        if data_dir is None:
            # Proje kök dizinini bul
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            data_dir = os.path.join(base_dir, "data")
        
        self.customers_file = os.path.join(data_dir, "customers.json")
        self._load_customers()
    
    def _load_customers(self) -> None:
        """Müşteri verilerini JSON dosyasından yükle."""
        try:
            with open(self.customers_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.customers = data.get("customers", [])
        except FileNotFoundError:
            self.customers = []
        except json.JSONDecodeError:
            self.customers = []
    
    def call(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        MCP sunucusu call metodu - Müşteri bilgilerini sorgular.
        
        Args:
            input_data: {"musteri_no": "1001"} formatında girdi
            
        Returns:
            Başarılı ise: {"success": True, "data": {...}}
            Başarısız ise: {"success": False, "error": "..."}
        """
        musteri_no = input_data.get("musteri_no")
        
        if not musteri_no:
            return {
                "success": False,
                "error": "Müşteri numarası belirtilmedi."
            }
        
        # Müşteri no'ya göre ara
        for customer in self.customers:
            if customer.get("musteri_no") == musteri_no:
                return {
                    "success": True,
                    "data": {
                        "musteri_no": customer.get("musteri_no"),
                        "ad_soyad": customer.get("ad_soyad"),
                        "dogum_tarihi": customer.get("dogum_tarihi"),
                        "cep_tel": customer.get("cep_tel"),
                        "ev_adresi": customer.get("ev_adresi"),
                        "calisma_durumu": customer.get("calisma_durumu")
                    }
                }
        
        # Müşteri bulunamadı
        return {
            "success": False,
            "error": "Müşteri bulunamadı."
        }
    
    def reload_data(self) -> None:
        """Müşteri verilerini tekrar yükle (test amaçlı)."""
        self._load_customers()
