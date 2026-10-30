"""
Debug Test Script - Orchestrator
"""
import os
import sys

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)

from src.orchestrator import OrchestratorAgent

# Orchestrator başlat
orchestrator = OrchestratorAgent()

# Test soruları
test_inputs = [
    "Merhaba",
    "Kartımı nasıl aktif ederim?",
    "Başvuru ne zaman sonuçlanır?",
    "Başvuru yapmak istiyorum",
]

print("=" * 60)
print("DEBUG TEST BAŞLIYOR")
print("=" * 60)

for user_input in test_inputs:
    print(f"\n[Kullanıcı]: {user_input}")
    response = orchestrator.handle_input(user_input)
    print(f"[Agent]: {response}")
    print("-" * 60)

print("\nTest tamamlandı!")
