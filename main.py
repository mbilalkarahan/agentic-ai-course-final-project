"""
Kredi Kartı Başvuru Agent Sistemi - Giriş Noktası
==================================================
Bu script, CLI uygulamasını başlatır.
LangChain + Ollama + MCP kullanır.
"""

import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# Proje kök dizinini Python path'e ekle
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)

try:
    from src.langchain_orchestrator import LangChainOrchestrator
    LANGCHAIN_AVAILABLE = True
except ImportError as e:
    print(f"⚠ LangChain yüklenemedi: {e}")
    print("Lütfen 'pip install -r requirements.txt' çalıştırın.")
    print("Fallback: Klasik orchestrator kullanılacak.\n")
    from src.orchestrator import OrchestratorAgent
    LANGCHAIN_AVAILABLE = False


def print_welcome():
    """Karşılama mesajını yazdır."""
    print("=" * 60)
    print("KREDİ KARTI BAŞVURU AGENT SİSTEMİ")
    print("=" * 60)
    print()
    print("Hoşgeldiniz! Ben kredi kartı başvuru asistanınızım.")
    print()
    print("Nasıl yardımcı olabilirim?")
    print("  - Başvuru yapmak için 'başvuru yapmak istiyorum' yazın")
    print("  - Sorularınız için 'başvuru ne zaman sonuçlanır?' diye sorun")
    print()
    print("Test Müşteri Numaraları:")
    print("  - 1001: Başarılı başvuru (Yetişkin, Sigortalı)")
    print("  - 1002: Red (Yaş < 18)")
    print("  - 1003: Red (Çalışma belirsiz)")
    print("  - 1004: Red (Telefon yok)")
    print("  - 1005: Başarılı başvuru (Emekli)")
    print()
    print("Çıkmak için 'çıkış', 'quit' veya Ctrl+C yazın.")
    print("=" * 60)
    print()


def main():
    """Ana CLI döngüsü."""
    # Orchestrator'ı başlat
    if LANGCHAIN_AVAILABLE:
        print("🚀 LangChain Orchestrator başlatılıyor...")
        orchestrator = LangChainOrchestrator(
            model_name="gemma3:4b",  # Ollama model
            base_url="http://localhost:11434"
        )
    else:
        print("📌 Klasik Orchestrator başlatılıyor...")
        orchestrator = OrchestratorAgent()
    
    # Karşılama mesajı
    print_welcome()
    
    # Ana döngü
    while True:
        try:
            # Kullanıcı girdisi al
            user_input = input("Siz: ").strip()
            
            # Çıkış kontrolü
            if user_input.lower() in ["çıkış", "cikis", "quit", "exit", "q"]:
                print("\nTeşekkürler! İyi günler dileriz.")
                break
            
            # Girdiyi işle
            response = orchestrator.handle_input(user_input)
            
            # Cevabı yazdır
            print(f"\nAgent: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\nÇıkış yapılıyor...")
            print("Teşekkürler! İyi günler dileriz.")
            break
        except Exception as e:
            print(f"\nBir hata oluştu: {e}\n")
            print("Lütfen tekrar deneyin.\n")


if __name__ == "__main__":
    main()
