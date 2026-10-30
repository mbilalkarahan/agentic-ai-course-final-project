"""
LimitCalculatorServer - Limit Hesaplama Tool'u (MCP Server Simülasyonu)
========================================================================
Bu sınıf, bir MCP sunucusu gibi davranarak müşterinin gelirine göre
kredi kartı limitini hesaplar.
"""

import json
import os
from typing import Dict, Any


class LimitCalculatorServer:
    """
    Limit hesaplama MCP sunucusu simülasyonu.
    Gelir ve risk skoruna göre limit hesaplar.
    """
    
    def __init__(self, rules_file: str = None):
        """
        LimitCalculatorServer başlatıcı metodu.
        
        Args:
            rules_file: Kurallar dosyasının yolu. Varsayılan: data/rules.json
        """
        if rules_file is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            rules_file = os.path.join(base_dir, "data", "rules.json")
        
        self.rules_file = rules_file
        self._load_rules()
    
    def _load_rules(self) -> None:
        """Kuralları JSON dosyasından yükle."""
        try:
            with open(self.rules_file, 'r', encoding='utf-8') as f:
                self.rules = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            # Varsayılan kurallar
            self.rules = {
                "limit_carpan": 2.5,
                "yas_siniri": 18,
                "minimum_gelir": 5000,
                "risk_skoru_varsayilan": 1.0
            }
    
    def call(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        MCP sunucusu call metodu - Limit hesaplar.
        
        Args:
            input_data: {
                "gelir": float,
                "musteri_risk_skoru": float (opsiyonel, varsayılan: 1.0)
            } formatında girdi
            
        Returns:
            {"calculated_limit": float, "currency": "TRY", "status": "PRE_APPROVED"}
        """
        gelir = input_data.get("gelir", 0)
        risk_skoru = input_data.get("musteri_risk_skoru", self.rules.get("risk_skoru_varsayilan", 1.0))
        
        # Limit çarpanını al
        carpan = self.rules.get("limit_carpan", 2.5)
        
        # Limit hesapla: limit = gelir * çarpan * risk_skoru
        calculated_limit = gelir * carpan * risk_skoru
        
        # Limiti yuvarla (en yakın 1000 TL'ye)
        calculated_limit = round(calculated_limit / 1000) * 1000
        
        # Minimum gelir kontrolü
        minimum_gelir = self.rules.get("minimum_gelir", 5000)
        status = "PRE_APPROVED"
        
        if gelir < minimum_gelir:
            status = "LOW_INCOME"
            calculated_limit = max(calculated_limit, 5000)  # Minimum 5000 TL
        
        return {
            "calculated_limit": calculated_limit,
            "currency": "TRY",
            "status": status,
            "details": {
                "gelir": gelir,
                "carpan": carpan,
                "risk_skoru": risk_skoru,
                "hesaplama": f"{gelir} x {carpan} x {risk_skoru} = {calculated_limit}"
            }
        }
    
    def reload_rules(self) -> None:
        """Kuralları tekrar yükle (test amaçlı)."""
        self._load_rules()
