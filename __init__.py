"""
notion_economic 패키지 초기화 파일.

이 패키지를 외부에서 임포트할 때 사용하는 공개 API를 명시합니다.

사용 예시 (Upbit 봇에서):
    from trading.notion_economic import EconomicDataCollector
    from trading.notion_economic import AIReportGenerator
    from trading.notion_economic import NotionUpdater
    from trading.notion_economic import run_economic_update
"""

from .economic_indicators import EconomicDataCollector, AIReportGenerator, NotionUpdater
from .main import run_economic_update

__all__ = [
    "EconomicDataCollector",
    "AIReportGenerator",
    "NotionUpdater",
    "run_economic_update",
]
