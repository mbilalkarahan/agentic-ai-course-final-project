"""
ApplicationProcessorServer - Başvuru İşlem Tool'u (MCP Server Simülasyonu)
============================================================================
Bu sınıf, bir MCP sunucusu gibi davranarak kredi kartı başvurusunu
işler, SQLite'a kaydeder ve sözleşme dosyalarını oluşturur.
"""

import json
import os
import sqlite3
import random
import string
from datetime import datetime
from typing import Dict, Any, List


class ApplicationProcessorServer:
    """
    Başvuru işleme MCP sunucusu simülasyonu.
    Başvuruları SQLite'a kaydeder ve sözleşme dosyaları oluşturur.
    """
    
    def __init__(self, db_dir: str = None, data_dir: str = None):
        """
        ApplicationProcessorServer başlatıcı metodu.
        
        Args:
            db_dir: Veritabanı dizini. Varsayılan: db/
            data_dir: Veri dosyaları dizini. Varsayılan: data/
        """
        if db_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            db_dir = os.path.join(base_dir, "db")
        
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            data_dir = os.path.join(base_dir, "data")
        
        self.db_dir = db_dir
        self.contracts_dir = os.path.join(db_dir, "contracts")
        self.templates_dir = os.path.join(data_dir, "templates")
        self.products_file = os.path.join(data_dir, "products.json")
        
        # SQLite veritabanı yolu
        self.db_file = os.path.join(db_dir, "applications.sqlite")
        
        # Ürünleri yükle
        self._load_products()
        
        # Veritabanını oluştur
        self._init_database()
    
    def _load_products(self) -> None:
        """Ürünleri yükle."""
        try:
            with open(self.products_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.products = data.get("products", [])
        except (FileNotFoundError, json.JSONDecodeError):
            self.products = []
    
    def _init_database(self) -> None:
        """SQLite veritabanını oluştur."""
        # Dizinleri oluştur
        os.makedirs(self.db_dir, exist_ok=True)
        os.makedirs(self.contracts_dir, exist_ok=True)
        
        # Veritabanı bağlantısı
        conn = sqlite3.connect(self.db_file)
        cursor = conn.cursor()
        
        # Başvurular tablosu
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                musteri_no TEXT NOT NULL,
                basvuru_no TEXT UNIQUE NOT NULL,
                ad_soyad TEXT NOT NULL,
                kart_id TEXT NOT NULL,
                kart_adi TEXT NOT NULL,
                kart_logo TEXT NOT NULL,
                limit_amount REAL NOT NULL,
                basvuru_tarihi TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                statu TEXT DEFAULT 'ONAYLI',
                sozlesme_ids TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def _generate_basvuru_no(self) -> str:
        """
        Benzersiz başvuru numarası üret.
        
        Returns:
            "BAS20231026_A4B2" formatında başvuru no
        """
        today = datetime.today()
        date_str = today.strftime("%Y%m%d")
        random_suffix = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))
        return f"BAS{date_str}_{random_suffix}"
    
    def _generate_sozlesme_id(self) -> str:
        """
        Benzersiz sözleşme ID'si üret.
        
        Returns:
            "SOZ_A4B2C1" formatında sözleşme ID
        """
        random_suffix = ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))
        return f"SOZ_{random_suffix}"
    
    def _load_template(self, template_name: str) -> str:
        """
        Sözleşme şablonunu yükle.
        
        Args:
            template_name: Şablon dosya adı
            
        Returns:
            Şablon içeriği
        """
        template_path = os.path.join(self.templates_dir, template_name)
        try:
            with open(template_path, 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            return ""
    
    def _create_contract(self, template: str, replacements: Dict[str, str]) -> str:
        """
        Şablondan sözleşme oluştur.
        
        Args:
            template: Şablon içeriği
            replacements: Yerine konulacak değerler {placeholder: value}
            
        Returns:
            Oluşturulan sözleşme dosyasının yolu
        """
        # Placeholders'ları değiştir
        content = template
        for key, value in replacements.items():
            content = content.replace(f"{{{key}}}", str(value))
        
        # Dosya adı oluştur
        basvuru_no = replacements.get("BASVURU_NO", "UNKNOWN")
        filename = f"sozlesme_{basvuru_no}.txt"
        filepath = os.path.join(self.contracts_dir, filename)
        
        # Dosyaya yaz
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        
        return filepath
    
    def call(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        MCP sunucusu call metodu - Başvuruyu işler.
        
        Args:
            input_data: {
                "musteri_bilgileri": {...},
                "secilen_kart_id": str,
                "hesaplanan_limit": float
            } formatında girdi
            
        Returns:
            {"success": True, "basvuru_no": "...", "sozlesme_yollari": [...], "statu": "ONAYLI"}
        """
        try:
            musteri_bilgileri = input_data.get("musteri_bilgileri", {})
            secilen_kart_id = input_data.get("secilen_kart_id")
            hesaplanan_limit = input_data.get("hesaplanan_limit", 0)
            
            # Kart bilgilerini bul (büyük/küçük harf duyarsız)
            kart_bilgisi = None
            secilen_kart_id_lower = secilen_kart_id.lower() if secilen_kart_id else ""
            for product in self.products:
                if product.get("id", "").lower() == secilen_kart_id_lower:
                    kart_bilgisi = product
                    break
            
            if not kart_bilgisi:
                return {
                    "success": False,
                    "error": "Seçilen kart bulunamadı."
                }
            
            # Başvuru no üret
            basvuru_no = self._generate_basvuru_no()
            sozlesme_id = self._generate_sozlesme_id()
            
            # Müşteri bilgileri
            musteri_no = musteri_bilgileri.get("musteri_no", "")
            ad_soyad = musteri_bilgileri.get("ad_soyad", "")
            adres = musteri_bilgileri.get("ev_adresi", "")
            
            # Kart bilgileri
            kart_adi = kart_bilgisi.get("name", "")
            kart_logo = kart_bilgisi.get("logo", "")
            kart_aidat = kart_bilgisi.get("aidat", 0)
            
            # Sözleşme oluştur
            today_str = datetime.today().strftime("%Y-%m-%d")
            template_replacements = {
                "TARIH": today_str,
                "BASVURU_NO": basvuru_no,
                "MUSTERI_NO": musteri_no,
                "AD_SOYAD": ad_soyad,
                "ADRES": adres,
                "KART_ADI": kart_adi,
                "KART_LOGO": kart_logo,
                "LIMIT": f"{hesaplanan_limit:,.0f}",
                "AIDAT": f"{kart_aidat:,.0f}"
            }
            
            sozlesme_yollari = []
            
            # Genel sözleşme oluştur
            genel_template = self._load_template("genel_sozlesme.txt")
            if genel_template:
                genel_sozlesme_path = self._create_contract(genel_template, template_replacements)
                sozlesme_yollari.append(genel_sozlesme_path)
            
            # Mercedes Kart için özel sözleşme oluştur
            if kart_adi == "Mercedes Kart":
                ozel_template = self._load_template("mercedes_ozel_sozlesme.txt")
                if ozel_template:
                    ozel_sozlesme_path = self._create_contract(ozel_template, template_replacements)
                    sozlesme_yollari.append(ozel_sozlesme_path)
            
            # SQLite'a kaydet
            conn = sqlite3.connect(self.db_file)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO applications 
                (musteri_no, basvuru_no, ad_soyad, kart_id, kart_adi, kart_logo, limit_amount, statu, sozlesme_ids)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                musteri_no,
                basvuru_no,
                ad_soyad,
                secilen_kart_id,
                kart_adi,
                kart_logo,
                hesaplanan_limit,
                "ONAYLI",
                json.dumps(sozlesme_yollari)
            ))
            
            conn.commit()
            conn.close()
            
            return {
                "success": True,
                "basvuru_no": basvuru_no,
                "sozlesme_yollari": sozlesme_yollari,
                "statu": "ONAYLI",
                "kart_adi": kart_adi,
                "kart_logo": kart_logo,
                "limit": hesaplanan_limit,
                "message": f"Başvurunuz başarıyla alındı. {len(sozlesme_yollari)} sözleşme oluşturuldu."
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
