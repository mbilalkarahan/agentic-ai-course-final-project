"""
Database Manager - Veritabanı Yönetim Modülü
=============================================
SQLite veritabanı işlemleri için utility sınıfı.
"""

import sqlite3
import os
from typing import List, Dict, Any, Optional
from datetime import datetime


class DatabaseManager:
    """
    SQLite veritabanı yöneticisi.
    Başvuru veritabanı için CRUD işlemleri yapar.
    """
    
    def __init__(self, db_file: str):
        """
        DatabaseManager başlatıcı metodu.
        
        Args:
            db_file: SQLite dosya yolu
        """
        self.db_file = db_file
        
        # Dizin oluştur
        os.makedirs(os.path.dirname(db_file), exist_ok=True)
        
        # Veritabanını başlat
        self._init_db()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Veritabanı bağlantısı al."""
        conn = sqlite3.connect(self.db_file)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_db(self) -> None:
        """Veritabanı tablolarını oluştur."""
        conn = self._get_connection()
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
    
    def insert_application(self, musteri_no: str, basvuru_no: str,
                          ad_soyad: str, kart_id: str, kart_adi: str,
                          kart_logo: str, limit_amount: float,
                          statu: str = "ONAYLI",
                          sozlesme_ids: str = None) -> bool:
        """
        Yeni başvuru ekle.
        
        Args:
            musteri_no: Müşteri numarası
            basvuru_no: Başvuru numarası
            ad_soyad: Ad soyad
            kart_id: Kart ID
            kart_adi: Kart adı
            kart_logo: Kart logo
            limit_amount: Limit tutarı
            statu: Başvuru durumu
            sozlesme_ids: Sözleşme ID'leri (JSON)
            
        Returns:
            Başarılı ise True
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO applications 
                (musteri_no, basvuru_no, ad_soyad, kart_id, kart_adi, kart_logo, limit_amount, statu, sozlesme_ids)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                musteri_no, basvuru_no, ad_soyad, kart_id, kart_adi,
                kart_logo, limit_amount, statu, sozlesme_ids
            ))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Database error: {e}")
            return False
    
    def get_application(self, basvuru_no: str) -> Optional[Dict[str, Any]]:
        """
        Başvuru getir.
        
        Args:
            basvuru_no: Başvuru numarası
            
        Returns:
            Başvuru bilgileri veya None
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM applications WHERE basvuru_no = ?
        ''', (basvuru_no,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def get_all_applications(self) -> List[Dict[str, Any]]:
        """
        Tüm başvuruları getir.
        
        Returns:
            Başvuru listesi
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM applications ORDER BY basvuru_tarihi DESC')
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_applications_by_customer(self, musteri_no: str) -> List[Dict[str, Any]]:
        """
        Müşteriye göre başvuruları getir.
        
        Args:
            musteri_no: Müşteri numarası
            
        Returns:
            Başvuru listesi
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM applications 
            WHERE musteri_no = ? 
            ORDER BY basvuru_tarihi DESC
        ''', (musteri_no,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def update_application_status(self, basvuru_no: str, statu: str) -> bool:
        """
        Başvuru durumunu güncelle.
        
        Args:
            basvuru_no: Başvuru numarası
            statu: Yeni durum
            
        Returns:
            Başarılı ise True
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE applications SET statu = ? WHERE basvuru_no = ?
            ''', (statu, basvuru_no))
            
            conn.commit()
            conn.close()
            return True
        except Exception as e:
            print(f"Database error: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        İstatistikleri getir.
        
        Returns:
            {toplam_basvuru, onayli_basvuru, bekleyen_basvuru}
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Toplam başvuru
        cursor.execute('SELECT COUNT(*) as count FROM applications')
        toplam = cursor.fetchone()['count']
        
        # Onaylı başvurular
        cursor.execute("SELECT COUNT(*) as count FROM applications WHERE statu = 'ONAYLI'")
        onayli = cursor.fetchone()['count']
        
        # Bekleyen başvurular
        cursor.execute("SELECT COUNT(*) as count FROM applications WHERE statu = 'BEKLEMEDE'")
        bekleyen = cursor.fetchone()['count']
        
        conn.close()
        
        return {
            "toplam_basvuru": toplam,
            "onayli_basvuru": onayli,
            "bekleyen_basvuru": bekleyen
        }
