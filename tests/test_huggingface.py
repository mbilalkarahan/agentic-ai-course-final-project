"""
Hugging Face Entegrasyon Testleri
==================================
Yeni Hugging Face modüllerini test eder.
"""

import os
import sys

# Proje kök dizinini ekle
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base_dir)


def check_hf_availability():
    """Hugging Face kütüphanelerinin mevcut olup olmadığını kontrol et."""
    print("=" * 60)
    print("HUGGING FACE KÜTÜPHANE KONTROLÜ")
    print("=" * 60)
    
    try:
        from sentence_transformers import SentenceTransformer
        print("✓ sentence-transformers yüklü")
        st_available = True
    except ImportError:
        print("✗ sentence-transformers yüklü değil")
        st_available = False
    
    try:
        from transformers import AutoTokenizer, AutoModel
        print("✓ transformers yüklü")
        tf_available = True
    except ImportError:
        print("✗ transformers yüklü değil")
        tf_available = False
    
    try:
        import torch
        print(f"✓ torch yüklü (CUDA: {torch.cuda.is_available()})")
        torch_available = True
    except ImportError:
        print("✗ torch yüklü değil")
        torch_available = False
    
    return st_available and tf_available and torch_available


def test_embedding_model():
    """HFEmbedding modelini test et."""
    print("\n" + "=" * 60)
    print("TEST: HFEmbedding")
    print("=" * 60)
    
    try:
        from src.nlp_engine import HFEmbedding
        
        print("Model yükleniyor: paraphrase-multilingual-MiniLM-L12-v2")
        embedding = HFEmbedding(
            model_name="paraphrase-multilingual-MiniLM-L12-v2",
            cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        )
        
        # Test metinler
        texts = [
            "Kredi kartı başvurusu nasıl yaparım?",
            "Kartımı nasıl aktif ederim?",
            "Limit artışı talebinde bulunabilir miyim?"
        ]
        
        print(f"\nEmbedding hesaplanıyor: {len(texts)} metin")
        embeddings = embedding.encode(texts, show_progress_bar=True)
        
        print(f"✓ Embedding boyutu: {embeddings.shape}")
        print(f"✓ Embedding dim: {embedding.get_embedding_dim()}")
        
        # Similarity test
        sim = embedding.similarity(embeddings[0], embeddings[1])
        print(f"✓ Similarity (text1, text2): {sim:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Test başarısız: {e}")
        return False


def test_intent_classifier():
    """IntentClassifier'ı test et."""
    print("\n" + "=" * 60)
    print("TEST: IntentClassifier")
    print("=" * 60)
    
    try:
        from src.nlp_engine import IntentClassifier
        
        print("Model yükleniyor: bert-base-multilingual-cased")
        classifier = IntentClassifier(
            model_name="bert-base-multilingual-cased",
            cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        )
        
        # Test metinler
        test_cases = [
            ("Kartımı nasıl aktif ederim?", "QUESTION"),
            ("Başvuru yapmak istiyorum", "APPLICATION"),
            ("Merhaba", "GREETING"),
            ("Evet, onaylıyorum", "CONFIRMATION"),
            ("Çıkış yapmak istiyorum", "GOODBYE")
        ]
        
        correct = 0
        for text, expected_intent in test_cases:
            result = classifier.predict(text)
            predicted_intent = result["intent"]
            confidence = result["confidence"]
            
            match = predicted_intent == expected_intent
            if match:
                correct += 1
            
            status = "✓" if match else "✗"
            print(f"{status} '{text}' -> {predicted_intent} (güven: {confidence:.2f})")
        
        print(f"\nDoğruluk: {correct}/{len(test_cases)} ({100*correct/len(test_cases):.0f}%)")
        
        return True
        
    except Exception as e:
        print(f"✗ Test başarısız: {e}")
        return False


def test_rag_agent():
    """Hugging Face RAG Agent'ı test et."""
    print("\n" + "=" * 60)
    print("TEST: HFRAGAgent")
    print("=" * 60)
    
    try:
        from src.nlp_engine import HFRAGAgent
        
        knowledge_base = os.path.join(base_dir, "data", "knowledge_base", "procedures.txt")
        
        print(f"Bilgi tabanı yükleniyor: {knowledge_base}")
        rag = HFRAGAgent(
            knowledge_base_file=knowledge_base,
            embedding_model="paraphrase-multilingual-MiniLM-L12-v2",
            generation_model="google/flan-t5-base",
            cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        )
        
        # Test soruları
        questions = [
            "Kartımı nasıl aktif ederim?",
            "Başvuru ne zaman sonuçlanır?",
            "Limitimi nasıl artırabilirim?"
        ]
        
        for question in questions:
            print(f"\nSoru: {question}")
            result = rag.query(question, use_llm=False)  # Önce sadece retrieval
            
            if result["found"]:
                print(f"✓ Bulundu (güven: {result['confidence']:.2f}, model: {result['model_used']})")
                print(f"  Cevap: {result['answer'][:100]}...")
            else:
                print(f"✗ Bulunamadı")
        
        return True
        
    except Exception as e:
        print(f"✗ Test başarısız: {e}")
        return False


def test_model_manager():
    """ModelManager'ı test et."""
    print("\n" + "=" * 60)
    print("TEST: ModelManager")
    print("=" * 60)
    
    try:
        from src.utils import ModelManager
        
        manager = ModelManager(
            cache_dir=os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        )
        
        # İstatistikler
        stats = manager.get_statistics()
        
        print(f"Toplam Model: {stats['total_models']}")
        print(f"Hazır: {stats['ready']}")
        print(f"Cache Boyutu: {stats['cache_size']}")
        
        # Durum yazdır
        manager.print_status()
        
        return True
        
    except Exception as e:
        print(f"✗ Test başarısız: {e}")
        return False


def test_orchestrator_with_hf():
    """Orchestrator'ı Hugging Face ile test et."""
    print("\n" + "=" * 60)
    print("TEST: Orchestrator (Hugging Face Entegrasyonu)")
    print("=" * 60)
    
    try:
        from src.orchestrator import OrchestratorAgent
        
        print("Orchestrator başlatılıyor...")
        orchestrator = OrchestratorAgent()
        
        # Test girdileri
        test_inputs = [
            "Merhaba",
            "Kartımı nasıl aktif ederim?",
            "Başvuru yapmak istiyorum",
            "1001"
        ]
        
        for user_input in test_inputs:
            print(f"\nKullanıcı: {user_input}")
            response = orchestrator.handle_input(user_input)
            print(f"Agent: {response[:200]}...")
        
        return True
        
    except Exception as e:
        print(f"✗ Test başarısız: {e}")
        return False


def run_all_tests():
    """Tüm testleri çalıştır."""
    print("\n" + "=" * 60)
    print("HUGGING FACE ENTEGRASYON TEST SUITE")
    print("=" * 60)
    
    # Kütüphane kontrolü
    hf_available = check_hf_availability()
    
    if not hf_available:
        print("\n⚠ Hugging Face kütüphaneleri yüklü değil!")
        print("Lütfen şu komutu çalıştırın:")
        print("  pip install -r requirements.txt")
        print("\nTestler atlanıyor...")
        return
    
    # Testleri çalıştır
    results = []
    
    results.append(("HFEmbedding", test_embedding_model()))
    results.append(("IntentClassifier", test_intent_classifier()))
    results.append(("HFRAGAgent", test_rag_agent()))
    results.append(("ModelManager", test_model_manager()))
    results.append(("Orchestrator", test_orchestrator_with_hf()))
    
    # Özet
    print("\n" + "=" * 60)
    print("TEST ÖZET")
    print("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ BAŞARILI" if result else "✗ BAŞARISIZ"
        print(f"{status}: {name}")
    
    print(f"\nToplam: {passed}/{total} test başarılı ({100*passed/total:.0f}%)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
