"""
MCP Servers Paketi
==================
Bu paket, MCP (Model Context Protocol) sunucularını simüle eden tool sınıflarını içerir.
Her sınıf, bağımsız bir MCP sunucusu gibi davranır ve call() metodu ile çalışır.
"""

from .customer_server import CustomerInfoServer
from .eligibility_server import EligibilityServer
from .limit_server import LimitCalculatorServer
from .product_server import ProductCatalogServer
from .processor_server import ApplicationProcessorServer

__all__ = [
    "CustomerInfoServer",
    "EligibilityServer",
    "LimitCalculatorServer",
    "ProductCatalogServer",
    "ApplicationProcessorServer"
]
