"""
MCP Tools Test Modülü
======================
MCP Server sınıflarını test eder.
"""

import os
import sys

# Proje kök dizinini ekle
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base_dir)

from src.mcp_servers import (
    CustomerInfoServer,
    EligibilityServer,
    LimitCalculatorServer,
    ProductCatalogServer,
    ApplicationProcessorServer
)


def test_customer_server():
    """CustomerInfoServer'ı test et."""
    print("=" * 50)
    print("TEST: CustomerInfoServer")
    print("=" * 50)
    
    server = CustomerInfoServer()
    
    # Test 1: Geçerli müşteri (1001)
    print("\nTest 1: Geçerli müşteri (1001)")
    result = server.call({"musteri_no": "1001"})
    print(f"Sonuç: {result}")
    assert result["success"] == True
    assert result["data"]["ad_soyad"] == "Ahmet Yılmaz"
    print("✓ Başarılı")
    
    # Test 2: Geçersiz müşteri
    print("\nTest 2: Geçersiz müşteri (9999)")
    result = server.call({"musteri_no": "9999"})
    print(f"Sonuç: {result}")
    assert result["success"] == False
    print("✓ Başarılı")
    
    # Test 3: Yaş sınırı (1002)
    print("\nTest 3: Yaş sınırı müşterisi (1002)")
    result = server.call({"musteri_no": "1002"})
    print(f"Sonuç: {result}")
    assert result["success"] == True
    print("✓ Başarılı")


def test_eligibility_server():
    """EligibilityServer'ı test et."""
    print("\n" + "=" * 50)
    print("TEST: EligibilityServer")
    print("=" * 50)
    
    server = EligibilityServer(yas_siniri=18)
    
    # Test 1: Uygun müşteri
    print("\nTest 1: Uygun müşteri (yas=30, calisma=Sigortalı, tel=05321234567)")
    result = server.call({
        "yas": 30,
        "calisma_durumu": "Sigortalı",
        "cep_tel": "05321234567"
    })
    print(f"Sonuç: {result}")
    assert result["eligible"] == True
    print("✓ Başarılı")
    
    # Test 2: Yaş sınırı
    print("\nTest 2: Yaş sınırı (yas=17)")
    result = server.call({
        "yas": 17,
        "calisma_durumu": "Sigortalı",
        "cep_tel": "05321234567"
    })
    print(f"Sonuç: {result}")
    assert result["eligible"] == False
    assert result["reason"] == "Yaş sınırı"
    print("✓ Başarılı")
    
    # Test 3: Çalışma belirsiz
    print("\nTest 3: Çalışma belirsiz")
    result = server.call({
        "yas": 25,
        "calisma_durumu": "Belirsiz",
        "cep_tel": "05321234567"
    })
    print(f"Sonuç: {result}")
    assert result["eligible"] == False
    assert result["reason"] == "Çalışma belirsiz"
    print("✓ Başarılı")
    
    # Test 4: Telefon yok
    print("\nTest 4: Telefon yok")
    result = server.call({
        "yas": 25,
        "calisma_durumu": "Sigortalı",
        "cep_tel": ""
    })
    print(f"Sonuç: {result}")
    assert result["eligible"] == False
    assert result["reason"] == "Telefon eksik/geçersiz"
    print("✓ Başarılı")


def test_limit_server():
    """LimitCalculatorServer'ı test et."""
    print("\n" + "=" * 50)
    print("TEST: LimitCalculatorServer")
    print("=" * 50)
    
    server = LimitCalculatorServer()
    
    # Test 1: Normal gelir
    print("\nTest 1: Gelir = 25000 TL")
    result = server.call({"gelir": 25000})
    print(f"Sonuç: {result}")
    assert result["calculated_limit"] == 62500  # 25000 * 2.5
    print("✓ Başarılı")
    
    # Test 2: Düşük gelir
    print("\nTest 2: Gelir = 3000 TL")
    result = server.call({"gelir": 3000})
    print(f"Sonuç: {result}")
    assert result["status"] == "LOW_INCOME"
    print("✓ Başarılı")


def test_product_server():
    """ProductCatalogServer'ı test et."""
    print("\n" + "=" * 50)
    print("TEST: ProductCatalogServer")
    print("=" * 50)
    
    server = ProductCatalogServer()
    
    # Test 1: Tüm kartlar
    print("\nTest 1: Tüm kartları göster")
    result = server.call({"hesaplanan_limit": 0, "show_all": True})
    print(f"Sonuç: {result['count']} kart bulundu")
    assert result["count"] == 12
    print("✓ Başarılı")
    
    # Test 2: Limit bazlı filtreleme
    print("\nTest 2: Limit = 50000 TL için filtrele")
    result = server.call({"hesaplanan_limit": 50000, "show_all": False})
    print(f"Sonuç: {result['count']} kart bulundu")
    print("✓ Başarılı")


def test_processor_server():
    """ApplicationProcessorServer'ı test et."""
    print("\n" + "=" * 50)
    print("TEST: ApplicationProcessorServer")
    print("=" * 50)
    
    server = ApplicationProcessorServer()
    
    # Test 1: Normal başvuru
    print("\nTest 1: Normal başvuru (Gold Kart)")
    result = server.call({
        "musteri_bilgileri": {
            "musteri_no": "1001",
            "ad_soyad": "Ahmet Yılmaz",
            "ev_adresi": "Test Adresi"
        },
        "secilen_kart_id": "k2",
        "hesaplanan_limit": 50000
    })
    print(f"Sonuç: {result}")
    assert result["success"] == True
    assert result["statu"] == "ONAYLI"
    print("✓ Başvuru başarılı")
    
    # Test 2: Mercedes Kart başvuru (çift sözleşme)
    print("\nTest 2: Mercedes Kart başvuru (çift sözleşme)")
    result = server.call({
        "musteri_bilgileri": {
            "musteri_no": "1005",
            "ad_soyad": "Ali Öztürk",
            "ev_adresi": "Test Adresi 2"
        },
        "secilen_kart_id": "k1",
        "hesaplanan_limit": 75000
    })
    print(f"Sonuç: {result}")
    assert result["success"] == True
    assert len(result["sozlesme_yollari"]) == 2  # 2 sözleşme
    print("✓ Mercedes Kart için 2 sözleşme oluşturuldu")


def run_all_tests():
    """Tüm testleri çalıştır."""
    print("\n" + "=" * 60)
    print("MCP TOOLS TEST SUITE")
    print("=" * 60)
    
    try:
        test_customer_server()
        test_eligibility_server()
        test_limit_server()
        test_product_server()
        test_processor_server()
        
        print("\n" + "=" * 60)
        print("TÜM TESTLER BAŞARILI! ✓")
        print("=" * 60)
        
    except AssertionError as e:
        print(f"\n❌ TEST BAŞARISIZ: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ HATA: {e}")
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()
