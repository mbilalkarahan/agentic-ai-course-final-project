"""
EligibilityServer - Uygunluk Kontrol Tool'u (MCP Server Simülasyonu)
=====================================================================
Bu sınıf, bir MCP sunucusu gibi davranarak müşterinin kredi kartı
başvurusu için uygunluk kontrolünü yapar.
"""

import re
from typing import Dict, Any
from datetime import datetime


class EligibilityServer:
    """
    Uygunluk kontrolü MCP sunucusu simülasyonu.
    Yaş, çalışma durumu ve telefon validasyonu yapar.
    """
    
    def __init__(self, yas_siniri: int = 18):
        """
        EligibilityServer başlatıcı metodu.
        
        Args:
            yas_siniri: Başvuru için minimum yaş. Varsayılan: 18
        """
        self.yas_siniri = yas_siniri
    
    def _calculate_age(self, dogum_tarihi: str) -> int:
        """
        Doğum tarihinden yaş hesapla.
        
        Args:
            dogum_tarihi: "YYYY-MM-DD" formatında doğum tarihi
            
        Returns:
            Hesaplanan yaş
        """
        try:
            dogum = datetime.strptime(dogum_tarihi, "%Y-%m-%d")
            today = datetime.today()
            age = today.year - dogum.year
            # Doğum günü henüz gelmediyse 1 yıl çıkar
            if (today.month, today.day) < (dogum.month, dogum.day):
                age -= 1
            return age
        except (ValueError, TypeError):
            return 0
    
    def _validate_phone(self, phone: str) -> bool:
        """
        Telefon numarasını valide et.
        
        Args:
            phone: Telefon numarası
            
        Returns:
            Geçerli ise True, değilse False
        """
        if not phone:
            return False
        
        # Türk telefon formatı: 05XX XXX XX XX (10 hane)
        pattern = r'^05\d{9}$'
        return bool(re.match(pattern, phone.replace(" ", "")))
    
    def call(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        MCP sunucusu call metodu - Uygunluk kontrolü yapar.
        
        Args:
            input_data: {
                "yas": int,
                "calisma_durumu": str,
                "cep_tel": str
            } formatında girdi
            
        Returns:
            {"eligible": True/False, "reason": "...", "details": {...}}
        """
        yas = input_data.get("yas", 0)
        calisma_durumu = input_data.get("calisma_durumu", "")
        cep_tel = input_data.get("cep_tel", "")
        
        details = {
            "yas": yas,
            "calisma_durumu": calisma_durumu,
            "cep_tel": cep_tel,
            "yas_siniri": self.yas_siniri
        }
        
        # Kontrol 1: Yaş kontrolü
        if yas < self.yas_siniri:
            return {
                "eligible": False,
                "reason": "Yaş sınırı",
                "details": {
                    **details,
                    "aciklama": f"18 yaşından küçük olduğunuz için başvuru yapamazsınız. (Yaşınız: {yas})"
                }
            }
        
        # Kontrol 2: Çalışma durumu kontrolü
        if calisma_durumu == "Belirsiz":
            return {
                "eligible": False,
                "reason": "Çalışma belirsiz",
                "details": {
                    **details,
                    "aciklama": "Çalışma durumunuz belirsiz olduğu için başvuru yapamazsınız."
                }
            }
        
        # Kontrol 3: Telefon validasyonu
        if not self._validate_phone(cep_tel):
            return {
                "eligible": False,
                "reason": "Telefon eksik/geçersiz",
                "details": {
                    **details,
                    "aciklama": "Geçerli bir telefon numarası bulunamadı."
                }
            }
        
        # Tüm kontroller başarılı
        return {
            "eligible": True,
            "reason": "Başarılı",
            "details": {
                **details,
                "aciklama": "Tüm uygunluk kriterleri sağlandı."
            }
        }
