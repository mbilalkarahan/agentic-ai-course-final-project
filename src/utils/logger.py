"""
Logger - Loglama Modülü
=======================
Basit loglama utility'si.
"""

import os
from datetime import datetime
from typing import Optional


class Logger:
    """
    Basit konsol ve dosya loglayıcı.
    """
    
    def __init__(self, log_file: Optional[str] = None, log_level: str = "INFO"):
        """
        Logger başlatıcı metodu.
        
        Args:
            log_file: Log dosya yolu. None ise sadece konsol.
            log_level: Log seviyesi (DEBUG, INFO, WARNING, ERROR)
        """
        self.log_file = log_file
        self.log_level = log_level
        
        self.levels = {
            "DEBUG": 0,
            "INFO": 1,
            "WARNING": 2,
            "ERROR": 3
        }
        
        # Log dosyası oluştur
        if log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    def _should_log(self, level: str) -> bool:
        """Log seviyesi kontrolü."""
        return self.levels.get(level, 1) >= self.levels.get(self.log_level, 1)
    
    def _format_message(self, level: str, message: str) -> str:
        """Mesajı formatla."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"[{timestamp}] [{level}] {message}"
    
    def _write(self, level: str, message: str) -> None:
        """Log yaz."""
        formatted = self._format_message(level, message)
        
        # Konsola yaz
        print(formatted)
        
        # Dosyaya yaz
        if self.log_file:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(formatted + '\n')
    
    def debug(self, message: str) -> None:
        """Debug log."""
        if self._should_log("DEBUG"):
            self._write("DEBUG", message)
    
    def info(self, message: str) -> None:
        """Info log."""
        if self._should_log("INFO"):
            self._write("INFO", message)
    
    def warning(self, message: str) -> None:
        """Warning log."""
        if self._should_log("WARNING"):
            self._write("WARNING", message)
    
    def error(self, message: str) -> None:
        """Error log."""
        if self._should_log("ERROR"):
            self._write("ERROR", message)
