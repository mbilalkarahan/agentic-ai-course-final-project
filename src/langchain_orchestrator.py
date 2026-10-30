"""
LangChain Orchestrator - LLM Tabanlı Agent (Basit)
===================================================
Ollama + LangChain kullanarak akıllı kredi kartı başvuru agent'ı.
"""

import os
import json
import re
from typing import Dict, Any, List, Optional
from datetime import datetime

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool

from .mcp_servers import (
    CustomerInfoServer,
    EligibilityServer,
    LimitCalculatorServer,
    ProductCatalogServer,
    ApplicationProcessorServer
)
from .nlp_engine.faiss_rag import FAISSRAGAgent


class LangChainOrchestrator:
    """
    LangChain tabanlı orchestrator agent.
    LLM (Ollama) kullanarak niyet analizi yapar ve araçları çağırır.
    """
    
    def __init__(self, 
                 data_dir: str = None, 
                 db_dir: str = None,
                 model_name: str = "llama3.2",
                 base_url: str = "http://localhost:11434"):
        """
        LangChainOrchestrator başlatıcı metodu.
        """
        # Dizinleri ayarla
        if data_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(base_dir, "data")
            db_dir = os.path.join(base_dir, "db")
        
        if db_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            db_dir = os.path.join(base_dir, "db")
        
        self.data_dir = data_dir
        self.db_dir = db_dir
        
        # MCP Server'ları başlat
        self.customer_server = CustomerInfoServer(data_dir=data_dir)
        self.eligibility_server = EligibilityServer()
        self.limit_server = LimitCalculatorServer(rules_file=os.path.join(data_dir, "rules.json"))
        self.product_server = ProductCatalogServer(products_file=os.path.join(data_dir, "products.json"))
        self.processor_server = ApplicationProcessorServer(db_dir=db_dir, data_dir=data_dir)
        
        # FAISS RAG Agent - Modern Vector DB tabanlı
        self.rag_agent = FAISSRAGAgent(
            vector_db_dir=os.path.join(data_dir, "vector_db"),
            knowledge_base_file=os.path.join(data_dir, "knowledge_base", "procedures.txt"),
            llm_model="gemma3:4b",
            create_db=False  # İlk çalıştırmada True - Vector DB oluşturulacak
        )
        
        # Oturum durumu
        self.session: Dict[str, Any] = {
            "musteri_no": None,
            "musteri_bilgileri": None,
            "hesaplanan_limit": None,
            "secilen_kart_id": None,
            "basvuru_tamamlandi": False
        }
        
        # LLM (Ollama)
        try:
            self.llm = ChatOllama(
                model=model_name,
                base_url=base_url,
                temperature=0.1,  # Çok düşük = çok disiplinli, adım adım ilerler
                num_predict=300,  # Kısa ve öz yanıtlar
                top_p=0.9,
            )
            print(f"✓ LLM hazır: {model_name}")
        except Exception as e:
            print(f"⚠ LLM başlatılamadı: {e}")
            print("Ollama server çalışıyor mu? (ollama serve)")
            raise
        
        # Sistem prompt
        self.system_prompt = """Sen kredi kartı başvuru asistanısın. Türkçe konuşuyorsun.

ÖNEMLİ KURAL: Tek seferde SADECE BİR SORU sor. Asla birden fazla adım atma!

BAŞVURU ADIMLARI - SIRAYLA VE TEK TEK:

ADIM 1: Sadece müşteri numarası iste (4 haneli)
  → Müşteri numarasını VERDİKTEN SONRA get_customer_info aracını çağır
  → Sonucu göster ve "Müşteri uygun mu?" diye sor

ADIM 2: Müşteri uygunsa, AYLIK GELİR sor
  → Gelir BİLGİSİNİ VERDİKTEN SONRA calculate_limit aracını çağır
  → Limiti göster

ADIM 3: Limit ile Uygun KARTLARI listele (get_products)
  → Kartları göster ve "Hangi kartı seçersiniz?" diye sor
  → Kullanıcı KART SEÇTİKTEN SONRA devam et

ADIM 4: Seçilen kart ile submit_application aracını çağır
  → Başvuru sonucunu göster

KURALLAR:
- HER MESAJDA SADECE BİR ŞEY YAP: Ya soru sor, ya araç çağır (kullanıcı verdiyse)
- Kullanıcı bir bilgiyi VERMEDEN o bilgiyi isteme
- "başvuru yapmak istiyorum" deyince SADECE şunu sor: "Lütfen 4 haneli müşteri numaranızı girer misiniz?"
- Asla otomatik ilerleme - her adımda kullanıcı yanıtını bekle

ARAÇLAR:
- get_customer_info(musteri_no) - Müşteri bilgilerini getir
- check_eligibility(yas, calisma_durumu, cep_tel) - Uygunluk kontrolü
- calculate_limit(gelir) - Limit hesapla
- get_products(hesaplanan_limit) - Kartları listele
- submit_application(musteri_json, kart_id, limit) - Başvuru tamamla
- get_session_status() - Durum göster
- reset_session() - Oturumu sıfırla

ÖRNEK DİYALOG:
Kullanıcı: başvuru yapmak istiyorum
Sen: Lütfen 4 haneli müşteri numaranızı girer misiniz?
[Kullanıcı: 1001]
Sen: [get_customer_info çağır] → Müşteri: Ahmet Yılmaz, Yaş: 35... Başvuru uygun görünüyor. Aylık geliriniz nedir?
[Kullanıcı: 15000]
Sen: [calculate_limit çağır] → Limitiniz: 50.000 TL. Bu limite uygun kartlar: [get_products çağır] → 1. Gold Kart, 2. Platinum Kart. Hangisini seçersiniz?
[Kullanıcı: Gold Kart]
Sen: [submit_application çağır] → Başvuru başarılı!

ARAÇ ÇAĞIRISI FORMATI:
Araç çağırırken şu formatı KULLAN: get_customer_info(1001)
Veya: calculate_limit(gelir=15000)
ASLA JSON kullanma, düz metin formatı kullan: fonksiyon_adi(parametre)"""
        
        print(f"✓ LangChain Orchestrator hazır (Model: {model_name})")
    
    def _get_tools_description(self) -> str:
        """Araçların açıklamasını döndür."""
        return """
Araçlar:
1. get_customer_info(musteri_no) - Müşteri bilgilerini getir
2. check_eligibility(yas, calisma_durumu, cep_tel) - Uygunluk kontrolü
3. calculate_limit(gelir) - Limit hesapla
4. get_products(hesaplanan_limit) - Kartları listele
5. submit_application(musteri_json, kart_id, limit) - Başvuru tamamla
6. get_session_status() - Durum göster
7. reset_session() - Oturumu sıfırla
"""
    
    def _call_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Aracı çağır ve sonucu döndür."""
        try:
            if tool_name == "get_customer_info":
                musteri_no = args.get("musteri_no", "")
                print(f"  [TOOL] get_customer_info çağrılıyor, musteri_no={musteri_no}")
                result = self.customer_server.call({"musteri_no": musteri_no})
                print(f"  [TOOL RESULT] success={result.get('success')}, data={result.get('data')}")
                
                if result["success"]:
                    data = result["data"]
                    # Yaş hesapla
                    dogum_tarihi = data.get("dogum_tarihi", "")
                    try:
                        from datetime import datetime
                        dogum = datetime.strptime(dogum_tarihi, "%Y-%m-%d")
                        today = datetime.today()
                        yas = today.year - dogum.year
                        if (today.month, today.day) < (dogum.month, dogum.day):
                            yas -= 1
                    except:
                        yas = 0
                    
                    self.session["musteri_no"] = musteri_no
                    self.session["musteri_bilgileri"] = data
                    print(f"  [SESSION] musteri_no={musteri_no} olarak ayarlandı")
                    
                    return (
                        f"Müşteri: {data['ad_soyad']}\n"
                        f"Yaş: {yas}\n"
                        f"Çalışma: {data['calisma_durumu']}\n"
                        f"Telefon: {data['cep_tel']}\n"
                        f"Adres: {data['ev_adresi']}"
                    )
                else:
                    return f"Müşteri bulunamadı: {result.get('error', 'Bilinmeyen hata')}"
            
            elif tool_name == "check_eligibility":
                result = self.eligibility_server.call(args)
                if result["eligible"]:
                    return "✓ Müşteri kredi kartı başvurusu için uygun."
                else:
                    return f"✗ Uygun değil: {result['reason']} - {result.get('details', {}).get('aciklama', '')}"
            
            elif tool_name == "calculate_limit":
                gelir = args.get("gelir", 0)
                result = self.limit_server.call({"gelir": gelir, "musteri_risk_skoru": 1.0})
                limit = result["calculated_limit"]
                self.session["hesaplanan_limit"] = limit
                return f"Hesaplanan limit: {limit:,.0f} TL"
            
            elif tool_name == "get_products":
                hesaplanan_limit = args.get("hesaplanan_limit", 0)
                result = self.product_server.call({
                    "hesaplanan_limit": hesaplanan_limit,
                    "show_all": False
                })
                if result["count"] == 0:
                    return "Bu limite uygun kart bulunamadı."
                
                kartlar = []
                for kart in result["products"]:
                    kartlar.append(
                        f"- {kart['name']} ({kart['id']}): "
                        f"Limit: {kart['min_limit']:,}-{kart['max_limit']:,} TL, "
                        f"Aidat: {kart['aidat']:,} TL"
                    )
                return "\n".join(kartlar)
            
            elif tool_name == "submit_application":
                musteri_json = args.get("musteri_json", "{}")
                kart_id = args.get("kart_id", "")
                limit = args.get("limit", 0)
                
                musteri = json.loads(musteri_json)
                result = self.processor_server.call({
                    "musteri_bilgileri": musteri,
                    "secilen_kart_id": kart_id,
                    "hesaplanan_limit": limit
                })
                
                if result["success"]:
                    self.session["secilen_kart_id"] = kart_id
                    self.session["basvuru_tamamlandi"] = True
                    return (
                        f"✓ Başvuru başarılı!\n"
                        f"Başvuru No: {result['basvuru_no']}\n"
                        f"Kart: {result['kart_adi']}\n"
                        f"Limit: {result['limit']:,} TL"
                    )
                else:
                    return f"✗ Başvuru başarısız: {result.get('error', 'Bilinmeyen hata')}"
            
            elif tool_name == "get_session_status":
                status = []
                if self.session["musteri_no"]:
                    status.append(f"Müşteri No: {self.session['musteri_no']}")
                if self.session["musteri_bilgileri"]:
                    status.append(f"Ad Soyad: {self.session['musteri_bilgileri']['ad_soyad']}")
                if self.session["hesaplanan_limit"]:
                    status.append(f"Limit: {self.session['hesaplanan_limit']:,} TL")
                if self.session["secilen_kart_id"]:
                    status.append(f"Kart: {self.session['secilen_kart_id']}")
                if self.session["basvuru_tamamlandi"]:
                    status.append("✓ Başvuru tamamlandı")
                return "\n".join(status) if status else "Henüz başvuru başlatılmadı."
            
            elif tool_name == "reset_session":
                self.session = {
                    "musteri_no": None,
                    "musteri_bilgileri": None,
                    "hesaplanan_limit": None,
                    "secilen_kart_id": None,
                    "basvuru_tamamlandi": False
                }
                return "✓ Oturum sıfırlandı."
            
            else:
                return f"Bilinmeyen araç: {tool_name}"
        
        except Exception as e:
            return f"Araç hatası: {str(e)}"
    
    def _parse_tool_call(self, llm_response: str) -> Optional[tuple]:
        """LLM yanıtından araç çağrısını parse et."""
        # JSON formatında araç çağrısı ara: {"tool": "name", "args": {...}}
        import re
        
        # JSON block ara
        json_pattern = r'\{[^}]*"tool"[^}]*\}'
        matches = re.findall(json_pattern, llm_response, re.DOTALL)
        
        if matches:
            try:
                call_data = json.loads(matches[0])
                tool_name = call_data.get("tool")
                args = call_data.get("args", {})
                if tool_name:
                    return (tool_name, args)
            except:
                pass
        
        # Alternatif: Düz metin formatı
        # "get_customer_info(1001)" gibi
        tool_pattern = r'(\w+)\(([^)]*)\)'
        match = re.search(tool_pattern, llm_response)
        if match:
            tool_name = match.group(1)
            args_str = match.group(2)
            
            # Argümanları parse et
            args = {}
            if args_str.strip():
                # Basit key=value formatı
                for pair in args_str.split(","):
                    if "=" in pair:
                        key, value = pair.split("=", 1)
                        key = key.strip()
                        value = value.strip().strip('"\'')
                        
                        # Tip dönüşümü
                        if value.isdigit():
                            value = int(value)
                        elif value.replace(".", "").isdigit():
                            value = float(value)
                        
                        args[key] = value
            
            return (tool_name, args)
        
        return None
    
    def handle_input(self, user_input: str) -> str:
        """
        Kullanıcı girdisini işle.
        
        Mantık:
        1. Başvuru TAMAMLANMADIYSA → Başvuru sürecini yönet (müşteri no, gelir, kart seçimi)
        2. Başvuru TAMAMLANDIYSA → 
           - "yeniden başla" derse → Session sıfırla, müşteri no iste
           - Başka bir şey derse → RAG ile cevapla (soru kabul edilir)
        """
        try:
            user_input = user_input.strip()
            user_input_lower = user_input.lower()
            
            # Session durumunu logla
            print(f"  [SESSION] musteri_no={self.session['musteri_no']}, basvuru_tamamlandi={self.session['basvuru_tamamlandi']}")
            print(f"  [DEBUG] Kullanıcı girdisi: '{user_input}'")
            
            # ÖNCE: Başvuru tamamlandı mı kontrol et
            if self.session["basvuru_tamamlandi"]:
                # Kullanıcı "yeniden başla" dedi mi?
                if "yeniden" in user_input_lower or "yeni" in user_input_lower or "başla" in user_input_lower or "başvuru" in user_input_lower and "yap" in user_input_lower:
                    # Yeni başvuru için session sıfırla
                    print("  [INFO] Yeni başvuru başlatılıyor...")
                    self.reset_session()
                    # Müşteri no iste
                    return "✓ Oturum sıfırlandı.\n\nLütfen 4 haneli müşteri numaranızı girer misiniz? (Örn: 1001)"
                
                # Başvuru tamamlandı, başka bir şey dedi → RAG ile cevapla
                print("  [INFO] Başvuru tamamlandı, RAG ile cevaplanıyor...")
                return self._answer_from_knowledge_base(user_input)
            
            # Başvuru TAMAMLANMADIYSA → Başvuru sürecini yönet
            
            # ADIM 1: Müşteri numarası kontrolü
            if self.session["musteri_no"] is None:
                print("  [STEP 1] Müşteri numarası bekleniyor...")
                if user_input.isdigit() and len(user_input) == 4:
                    print(f"  [DEBUG] Müşteri no tespit edildi: {user_input}")
                    tool_result = self._call_tool("get_customer_info", {"musteri_no": user_input})
                    print(f"  [SESSION AFTER] musteri_no={self.session['musteri_no']}")
                    return f"{tool_result}\n\n✓ Müşteri bilgileri alındı. Şimdi **aylık gelirinizi** girer misiniz?"
                else:
                    return "Lütfen 4 haneli müşteri numaranızı girer misiniz? (Örn: 1001)"
            
            # ADIM 2: Gelir bilgisi
            if self.session["hesaplanan_limit"] is None:
                print("  [STEP 2] Gelir bilgisi bekleniyor...")
                try:
                    gelir = float(user_input.replace(",", ".").replace(" ", ""))
                    if gelir > 0:
                        print(f"  [DEBUG] Gelir tespit edildi: {gelir}")
                        tool_result = self._call_tool("calculate_limit", {"gelir": gelir})
                        print(f"  [SESSION AFTER] hesaplanan_limit={self.session['hesaplanan_limit']}")
                        products_result = self._call_tool("get_products", {"hesaplanan_limit": self.session["hesaplanan_limit"]})
                        return f"{tool_result}\n\nUygun kredi kartları:\n{products_result}\n\nHangi kartı seçersiniz? (Kart adını veya ID'sini yazın)"
                except ValueError:
                    pass
                return "Lütfen aylık gelirinizi girin (örn: 15000):"
            
            # ADIM 3: Kart seçimi
            if self.session["secilen_kart_id"] is None:
                print("  [STEP 3] Kart seçimi bekleniyor...")
                kart_id = user_input.strip()
                print(f"  [DEBUG] Kart seçimi: {kart_id}")
                submit_result = self._call_tool("submit_application", {
                    "musteri_json": json.dumps(self.session["musteri_bilgileri"]),
                    "kart_id": kart_id,
                    "limit": self.session["hesaplanan_limit"]
                })
                return submit_result
            
            return "Bir sorun oluştu. Lütfen 'yeniden başla' yazarak tekrar deneyin."
        
        except Exception as e:
            return f"Bir hata oluştu: {str(e)}\n\nLütfen tekrar deneyin."
            
            return "Bir sorun oluştu. Lütfen 'yeniden başla' yazarak tekrar deneyin."
        
        except Exception as e:
            return f"Bir hata oluştu: {str(e)}\n\nLütfen tekrar deneyin."
    
    def _get_basvuru_no_from_db(self) -> str:
        """Veritabanından başvuru numarasını al."""
        try:
            from .utils.db_manager import DatabaseManager
            db = DatabaseManager(db_dir=self.db_dir)
            
            # En son başvuruyu al
            conn = db.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT basvuru_no FROM basvurular WHERE musteri_no = ? ORDER BY basvuru_tarihi DESC LIMIT 1",
                (self.session["musteri_no"],)
            )
            result = cursor.fetchone()
            db.close_connection(conn)
            
            if result:
                return result[0]
        except Exception as e:
            print(f"  [ERROR] Başvuru no alınamadı: {e}")
        
        return None
    
    def _answer_from_knowledge_base(self, question: str) -> str:
        """FAISS RAG Agent ile knowledge base'den cevap bul."""
        try:
            # FAISS RAG kullanarak cevap bul
            response = self.rag_agent.query(question, top_k=3)
            return response
        except Exception as e:
            print(f"  [ERROR] RAG cevabı alınamadı: {e}")
            return "Bu konuda daha fazla bilgi için müşteri hizmetlerimizi arayabilirsiniz."
    
    def reset_session(self) -> None:
        """Oturumu sıfırla."""
        self.session = {
            "musteri_no": None,
            "musteri_bilgileri": None,
            "hesaplanan_limit": None,
            "secilen_kart_id": None,
            "basvuru_tamamlandi": False
        }
