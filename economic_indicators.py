"""
economic_indicators.py
======================
노션 경제 지표 자동화 시스템의 핵심 모듈.

외부에서 다음과 같이 임포트하여 사용합니다:
    from notion_economic.economic_indicators import EconomicDataCollector
    from notion_economic.economic_indicators import AIReportGenerator
    from notion_economic.economic_indicators import NotionUpdater

단일 책임 원칙에 따라 3개의 클래스로 역할을 분리합니다:
    - EconomicDataCollector : yfinance로 6대 거시경제 지표 수집
    - AIReportGenerator     : OpenAI GPT로 장단기 금리차 분석 및 시장 전망 생성
    - NotionUpdater         : 노션 REST API로 DB 컬럼 업데이트
"""

import os
import logging
from dataclasses import dataclass
from typing import Optional

import yfinance as yf
import requests
from openai import OpenAI
from dotenv import load_dotenv

# ── 환경 변수 로드 ─────────────────────────────────────────────────────────────
# 이 파일을 임포트하는 즉시 .env 파일을 탐색하여 환경 변수를 설정합니다.
# 상위 디렉터리에 .env가 있어도 찾을 수 있도록 override=False로 설정합니다.
load_dotenv(override=False)

# ── 로거 설정 ──────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── 상수 정의 (Magic Number 금지 원칙) ────────────────────────────────────────
# yfinance 데이터 조회 기간 (가장 최근 1일치만 필요)
YFINANCE_PERIOD = "1d"

# OpenAI 기본 모델 (비용 절감을 위해 mini 모델 사용)
DEFAULT_LLM_MODEL = "gpt-4o-mini"

# 노션 API 버전
NOTION_API_VERSION = "2022-06-28"

# 노션 DB 내 각 지표의 Name 컬럼 값 (노션 필터링에 사용)
INDICATOR_NOTION_NAMES = {
    "US_2Y_YIELD": "US_2Y_YIELD",
    "US_10Y_YIELD": "US_10Y_YIELD",
    "DXY": "DXY",
    "COPPER": "COPPER",
    "OIL_WTI": "OIL_WTI",
    "USD_KRW": "USD_KRW",
}

# yfinance 티커 매핑 (지표 키 → 티커 심볼)
INDICATOR_TICKERS = {
    "US_2Y_YIELD": "^IRX",       # 미국 2년물 국채 금리 (%)
    "US_10Y_YIELD": "^TNX",      # 미국 10년물 국채 금리 (%)
    "DXY": "DX-Y.NYB",           # 달러 인덱스
    "COPPER": "HG=F",            # 구리 선물 (USD/파운드)
    "OIL_WTI": "CL=F",           # WTI 원유 선물 (USD/배럴)
    "USD_KRW": "KRW=X",          # 원/달러 환율
}


# ── 데이터 구조 ────────────────────────────────────────────────────────────────
@dataclass
class IndicatorData:
    """
    단일 경제 지표 데이터를 담는 불변 데이터 컨테이너.

    Attributes:
        key     : 지표 식별자 (예: 'US_10Y_YIELD')
        name    : 사람이 읽기 쉬운 한국어 이름 (예: '미국 10년물')
        ticker  : yfinance 티커 심볼 (예: '^TNX')
        value   : 수집된 현재 가격/수치 (수집 실패 시 None)
        unit    : 단위 표기용 문자열 (예: '%', 'USD', 'KRW')
    """
    key: str
    name: str
    ticker: str
    value: Optional[float]
    unit: str


# ── 클래스 1: 데이터 수집 ────────────────────────────────────────────────────────
class EconomicDataCollector:
    """
    yfinance를 사용해 6대 거시경제 지표를 수집하는 클래스.

    사용 예시:
        collector = EconomicDataCollector()
        data = collector.fetch_all()
        # data는 dict[str, IndicatorData] 형태
    """

    # 수집 대상 지표 메타데이터 정의
    _INDICATORS_META = [
        {"key": "US_2Y_YIELD",  "name": "미국 2년물 국채 금리", "unit": "%"},
        {"key": "US_10Y_YIELD", "name": "미국 10년물 국채 금리", "unit": "%"},
        {"key": "DXY",          "name": "달러 인덱스",          "unit": "pt"},
        {"key": "COPPER",       "name": "구리 선물",            "unit": "USD"},
        {"key": "OIL_WTI",      "name": "WTI 유가",             "unit": "USD"},
        {"key": "USD_KRW",      "name": "원/달러 환율",          "unit": "KRW"},
    ]

    def fetch_all(self) -> dict[str, IndicatorData]:
        """
        모든 지표를 수집하여 dict 형태로 반환합니다.

        Returns:
            dict[str, IndicatorData]: 지표 키를 키로, IndicatorData를 값으로 갖는 딕셔너리.
                                      수집 실패한 지표는 value=None으로 포함됩니다.
        """
        result: dict[str, IndicatorData] = {}

        for meta in self._INDICATORS_META:
            key = meta["key"]
            ticker_symbol = INDICATOR_TICKERS[key]
            value = self._fetch_single(ticker_symbol, key)

            result[key] = IndicatorData(
                key=key,
                name=meta["name"],
                ticker=ticker_symbol,
                value=value,
                unit=meta["unit"],
            )

        return result

    def _fetch_single(self, ticker_symbol: str, indicator_key: str) -> Optional[float]:
        """
        단일 티커의 최신 종가를 가져옵니다. 방어적 코딩 원칙에 따라
        실패 시 None을 반환하며 예외를 전파하지 않습니다.

        Args:
            ticker_symbol  : yfinance 티커 심볼 (예: '^TNX')
            indicator_key  : 로깅용 지표 식별자 (예: 'US_10Y_YIELD')

        Returns:
            float: 성공 시 최신 종가. 실패 시 None.
        """
        try:
            ticker = yf.Ticker(ticker_symbol)
            history = ticker.history(period=YFINANCE_PERIOD)

            # 📌 방어 조건: 데이터가 비어있는 경우 (장 휴장일 등)
            if history.empty:
                logger.warning("[%s] 데이터 없음 (장 휴장일 또는 티커 오류): %s", indicator_key, ticker_symbol)
                return None

            latest_close = history["Close"].iloc[-1]
            value = round(float(latest_close), 4)
            logger.info("[%s] 수집 성공: %.4f %s", indicator_key, value, ticker_symbol)
            return value

        except Exception as error:
            # 외부 API이므로 예외를 잡아 로그만 남기고 None 반환 (전체 파이프라인 중단 방지)
            logger.error("[%s] 수집 실패: %s — %s", indicator_key, ticker_symbol, error)
            return None


# ── 클래스 2: AI 보고서 생성 ─────────────────────────────────────────────────────
class AIReportGenerator:
    """
    OpenAI GPT를 사용해 경제 지표 기반의 시장 인사이트를 생성하는 클래스.

    사용 예시:
        generator = AIReportGenerator()
        report = generator.generate(indicators_data)
        # report는 LLM이 생성한 마크다운 텍스트
    """

    def __init__(self, model: str = DEFAULT_LLM_MODEL) -> None:
        """
        Args:
            model: 사용할 OpenAI 모델 이름. 기본값은 gpt-4o-mini (비용 절감).
        """
        api_key = os.environ.get("OPENAI_API_KEY")

        # 📌 방어 조건: API 키 미설정 시 명확한 에러 메시지
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY 환경 변수가 설정되지 않았습니다. "
                ".env 파일을 확인해 주세요."
            )

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate(self, indicators: dict[str, IndicatorData]) -> str:
        """
        수집된 경제 지표를 기반으로 AI 시장 분석 리포트를 생성합니다.

        Args:
            indicators: EconomicDataCollector.fetch_all()의 반환값.

        Returns:
            str: LLM이 생성한 시장 분석 리포트 텍스트.
                 API 호출 실패 시 오류 메시지 문자열 반환.
        """
        # 1. 지표 데이터를 LLM에 전달할 프롬프트 텍스트로 변환
        indicator_text = self._build_indicator_summary(indicators)

        # 2. 장단기 금리차 계산 ( 수익률 곡선 분석의 핵심 )
        yield_spread = self._calculate_yield_spread(indicators)
        spread_text = (
            f"{yield_spread:+.3f}%p (역전: 경기침체 신호)" if yield_spread < 0
            else f"{yield_spread:+.3f}%p (정상)"
        ) if yield_spread is not None else "계산 불가"

        # 3. LLM 프롬프트 구성
        prompt = f"""당신은 글로벌 거시경제 전문 애널리스트입니다.
아래는 오늘 수집된 주요 경제 지표입니다.

## 현재 경제 지표
{indicator_text}

## 장단기 금리차 (10년 - 2년)
{spread_text}

위 데이터를 기반으로 다음 두 가지를 200자 내외의 한국어로 간결하게 분석해 주세요:

1. **장단기 금리차 해석**: 현재 금리 곡선이 의미하는 경기 사이클 위치
2. **단기 시장 전망**: 달러, 원자재, 환율 흐름의 상호작용과 향후 투자 시사점

형식: 번호 없이 두 단락으로 구분하여 서술형으로 작성하세요."""

        # 4. LLM 호출 (외부 API이므로 방어적으로 처리)
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": "당신은 거시경제 분석 전문가입니다."},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens=500,
                temperature=0.4,  # 분석 리포트이므로 낮은 temperature로 일관성 확보
            )
            report = response.choices[0].message.content.strip()
            logger.info("AI 리포트 생성 성공 (모델: %s)", self._model)
            return report

        except Exception as error:
            logger.error("OpenAI API 호출 실패: %s", error)
            return f"[AI 리포트 생성 실패] {error}"

    @staticmethod
    def _build_indicator_summary(indicators: dict[str, IndicatorData]) -> str:
        """
        경제 지표 딕셔너리를 LLM 프롬프트용 텍스트로 변환합니다.

        Args:
            indicators: EconomicDataCollector.fetch_all()의 반환값.

        Returns:
            str: 지표별 이름, 값, 단위를 나열한 텍스트.
        """
        lines = []
        for data in indicators.values():
            value_str = f"{data.value:.4f} {data.unit}" if data.value is not None else "수집 실패"
            lines.append(f"- {data.name}: {value_str}")
        return "\n".join(lines)

    @staticmethod
    def _calculate_yield_spread(indicators: dict[str, IndicatorData]) -> Optional[float]:
        """
        장단기 금리차(10년물 - 2년물)를 계산합니다.

        Args:
            indicators: EconomicDataCollector.fetch_all()의 반환값.

        Returns:
            float: 금리차 수치 (단위: %p). 어느 하나라도 None이면 None 반환.
        """
        ten_year = indicators.get("US_10Y_YIELD")
        two_year = indicators.get("US_2Y_YIELD")

        if ten_year is None or two_year is None:
            return None
        if ten_year.value is None or two_year.value is None:
            return None

        return ten_year.value - two_year.value


# ── 클래스 3: 노션 업데이터 ──────────────────────────────────────────────────────
class NotionUpdater:
    """
    노션 REST API를 사용해 데이터베이스 페이지를 업데이트하는 클래스.

    전제 조건:
        노션 DB에 다음 컬럼이 존재해야 합니다:
        - Name (title)     : 지표 식별자 (예: 'US_10Y_YIELD')
        - 현재가 (number)   : 수집된 최신 가격
        - AI 리포트 (rich_text): LLM이 생성한 분석 텍스트

    사용 예시:
        updater = NotionUpdater()
        updater.update_prices(indicators_data)
        updater.update_ai_report(report_text)
    """

    # 노션 API 엔드포인트 베이스 URL
    _BASE_URL = "https://api.notion.com/v1"

    def __init__(self) -> None:
        notion_token = os.environ.get("NOTION_TOKEN")
        database_id = os.environ.get("DATABASE_ID")

        # 📌 방어 조건: 필수 환경 변수 미설정 시 명확한 에러
        if not notion_token:
            raise EnvironmentError(
                "NOTION_TOKEN 환경 변수가 설정되지 않았습니다. "
                ".env 파일을 확인해 주세요."
            )
        if not database_id:
            raise EnvironmentError(
                "DATABASE_ID 환경 변수가 설정되지 않았습니다. "
                ".env 파일을 확인해 주세요."
            )

        self._database_id = database_id
        self._headers = {
            "Authorization": f"Bearer {notion_token}",
            "Content-Type": "application/json",
            "Notion-Version": NOTION_API_VERSION,
        }

    def update_prices(self, indicators: dict[str, IndicatorData]) -> None:
        """
        각 지표의 '현재가' 컬럼을 업데이트합니다.

        노션 DB에서 Name 컬럼 값으로 각 지표 페이지를 조회하고,
        해당 페이지의 '현재가' 속성을 갱신합니다.
        value가 None인 지표(수집 실패)는 건너뜁니다.

        Args:
            indicators: EconomicDataCollector.fetch_all()의 반환값.
        """
        for key, data in indicators.items():
            if data.value is None:
                logger.warning("[%s] 값이 None이므로 노션 업데이트 건너뜀", key)
                continue

            page_id = self._find_page_by_name(INDICATOR_NOTION_NAMES[key])
            if page_id is None:
                logger.warning("[%s] 노션 DB에서 페이지를 찾지 못함: %s", key, INDICATOR_NOTION_NAMES[key])
                continue

            self._patch_page(page_id, {"현재가": {"number": data.value}})
            logger.info("[%s] 현재가 업데이트 완료: %.4f", key, data.value)

    def update_ai_report(self, report_text: str, target_name: str = "AI_REPORT") -> None:
        """
        노션 DB의 'AI 리포트' 컬럼을 업데이트합니다.

        AI 리포트는 지표별 페이지가 아닌 별도의 요약 페이지에 저장합니다.
        해당 페이지의 Name 컬럼 값은 target_name으로 조회합니다.

        Args:
            report_text  : AIReportGenerator.generate()의 반환값.
            target_name  : AI 리포트를 저장할 노션 페이지의 Name 값.
        """
        # 📌 방어 조건: 빈 텍스트 또는 오류 텍스트 처리
        if not report_text or report_text.startswith("[AI 리포트 생성 실패]"):
            logger.warning("유효하지 않은 AI 리포트, 노션 업데이트 건너뜀")
            return

        page_id = self._find_page_by_name(target_name)
        if page_id is None:
            logger.warning("AI 리포트 저장 페이지를 찾지 못함: %s", target_name)
            return

        # 노션 rich_text는 2000자 제한이 있으므로 잘라냅니다.
        MAX_RICH_TEXT_LENGTH = 2000
        truncated_text = report_text[:MAX_RICH_TEXT_LENGTH]

        self._patch_page(
            page_id,
            {
                "AI 리포트": {
                    "rich_text": [{"type": "text", "text": {"content": truncated_text}}]
                }
            },
        )
        logger.info("AI 리포트 업데이트 완료 (%d자)", len(truncated_text))

    def _find_page_by_name(self, name_value: str) -> Optional[str]:
        """
        노션 DB에서 Name 컬럼 값으로 페이지를 조회하여 page_id를 반환합니다.

        Args:
            name_value: 조회할 Name 컬럼의 값 (예: 'US_10Y_YIELD').

        Returns:
            str: 찾은 페이지의 ID. 없거나 실패 시 None.
        """
        url = f"{self._BASE_URL}/databases/{self._database_id}/query"
        payload = {
            "filter": {
                "property": "Name",
                "title": {"equals": name_value},
            }
        }

        try:
            response = requests.post(url, headers=self._headers, json=payload, timeout=10)
            response.raise_for_status()
            results = response.json().get("results", [])

            if not results:
                return None

            return results[0]["id"]

        except requests.RequestException as error:
            logger.error("노션 DB 조회 실패 (Name=%s): %s", name_value, error)
            return None

    def _patch_page(self, page_id: str, properties: dict) -> None:
        """
        노션 페이지의 지정된 속성을 PATCH 요청으로 업데이트합니다.

        Args:
            page_id    : 업데이트할 노션 페이지 ID.
            properties : 업데이트할 속성 딕셔너리 (노션 API 형식).
        """
        url = f"{self._BASE_URL}/pages/{page_id}"
        payload = {"properties": properties}

        try:
            response = requests.patch(url, headers=self._headers, json=payload, timeout=10)
            response.raise_for_status()

        except requests.RequestException as error:
            logger.error("노션 페이지 업데이트 실패 (page_id=%s): %s", page_id, error)
