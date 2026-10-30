"""
ProductCatalogServer - Ürün Kataloğu Tool'u (MCP Server Simülasyonu)
=====================================================================
Bu sınıf, bir MCP sunucusu gibi davranarak kredi kartı ürünlerini
listeler ve limit bazlı filtreleme yapar.
"""

import json
import os
from typing import Dict, Any, List


class ProductCatalogServer:
    """
    Ürün kataloğu MCP sunucusu simülasyonu.
    Kart ürünlerini listeler ve limite göre filtreler.
    """
    
    def __init__(self, products_file: str = None):
        """
        ProductCatalogServer başlatıcı metodu.
        
        Args:
            products_file: Ürünler dosyasının yolu. Varsayılan: data/products.json
        """
        if products_file is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            products_file = os.path.join(base_dir, "data", "products.json")
        
        self.products_file = products_file
        self._load_products()
    
    def _load_products(self) -> None:
        """Ürünleri JSON dosyasından yükle."""
        try:
            with open(self.products_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.products = data.get("products", [])
        except (FileNotFoundError, json.JSONDecodeError):
            self.products = []
    
    def call(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        MCP sunucusu call metodu - Ürünleri listeler/filtreler.
        
        Args:
            input_data: {
                "hesaplanan_limit": float,
                "show_all": bool (opsiyonel, varsayılan: False)
            } formatında girdi
            
        Returns:
            {"products": [...], "count": int, "filtered": bool}
        """
        hesaplanan_limit = input_data.get("hesaplanan_limit", 0)
        show_all = input_data.get("show_all", False)
        
        if show_all:
            # Tüm kartları göster
            return {
                "products": self.products,
                "count": len(self.products),
                "filtered": False,
                "message": "Tüm kartlar listeleniyor."
            }
        
        # Limit bazlı filtreleme
        filtered_products = []
        for product in self.products:
            min_limit = product.get("min_limit", 0)
            max_limit = product.get("max_limit", 0)
            
            # Hesaplanan limit, kartın limit aralığında mı?
            if min_limit <= hesaplanan_limit <= max_limit:
                filtered_products.append(product)
        
        return {
            "products": filtered_products,
            "count": len(filtered_products),
            "filtered": True,
            "hesaplanan_limit": hesaplanan_limit,
            "message": f"Limitinize uygun {len(filtered_products)} kart bulundu."
        }
    
    def get_product_by_id(self, product_id: str) -> Dict[str, Any]:
        """
        ID'ye göre ürün bul.
        
        Args:
            product_id: Ürün ID'si (örn: "k1")
            
        Returns:
            Ürün bilgileri veya None
        """
        for product in self.products:
            if product.get("id") == product_id:
                return product
        return None
    
    def reload_products(self) -> None:
        """Ürünleri tekrar yükle (test amaçlı)."""
        self._load_products()
