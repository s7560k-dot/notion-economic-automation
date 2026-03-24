"""
main.py
=======
노션 경제 지표 자동화 시스템 — EconomicAnalyzer 통합 클래스 버전

변경 이력:
    v2.0 : EconomicAnalyzer 단일 클래스로 통합.
           노션 DB '티커' 컬럼에서 yfinance 심볼을 동적으로 읽어옴.
           AI 리포트를 각 지표 행의 'AI리포트' 컬럼에 직접 기록.
           '신광배 팀장 보고용' 특화 프롬프트 적용.

실행 방법:
    python main.py

외부 임포트 (Upbit 봇 등):
    import sys
    sys.path.insert(0, r"f:\\Antigravity\\trading")
    from notion_economic.main import EconomicAnalyzer
    analyzer = EconomicAnalyzer()
    analyzer.run()
"""

import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests
import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ── 환경 변수 로드 ─────────────────────────────────────────────────────────────
# 이 파일(main.py)과 같은 폴더에 있는 .env를 우선 탐색합니다.
_ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)

# ── 로깅 설정 ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("economic_update.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("EconomicAnalyzer")

# ── 상수 정의 (Magic Number 금지 원칙) ────────────────────────────────────────
NOTION_API_VERSION     = "2022-06-28"
NOTION_BASE_URL        = "https://api.notion.com/v1"
YFINANCE_PERIOD        = "1mo"  # 추세 분석을 위해 1개월치 데이터 수집
DEFAULT_LLM_MODEL      = "gemini-2.0-flash"
MAX_RICH_TEXT_LENGTH   = 2000    # 노션 rich_text 컬럼 최대 글자 수
REQUEST_TIMEOUT_SECONDS = 15

# 노션 컬럼명 상수 (노션 DB 컬럼명과 반드시 일치해야 함)
COLUMN_TICKER     = "티커"
COLUMN_PRICE      = "현재가"
COLUMN_AI_REPORT  = "AI리포트"
COLUMN_SUMMARY    = "종합요약"
SUMMARY_ROW_NAME  = "시장 종합"  # 종합 분석을 기록할 전용 행 이름

# ── 데이터 컨테이너 ────────────────────────────────────────────────────────────
@dataclass
class IndicatorRow:
    """
    노션 DB의 단일 행(row) 데이터를 담는 불변 컨테이너.

    Attributes:
        page_id    : 노션 페이지 ID (업데이트 요청 시 사용)
        name       : Name 컬럼 값 (예: 'US_10Y_YIELD')
        ticker     : 티커 컬럼 값 (예: '^TNX')
        price      : yfinance로 수집된 최신 가격 (실패 시 None)
    """
    page_id : str
    name    : str
    ticker     : str
    price      : Optional[float] = None
    change_1d  : Optional[float] = None  # 전일 대비 변동률 (%)
    change_5d  : Optional[float] = None  # 5거래일 전 대비 변동률 (%)
    ai_comment : str = ""            # 지표별 개별 분석 코멘트 (v2.4 추가)


# ── 핵심 클래스 ────────────────────────────────────────────────────────────────
class EconomicAnalyzer:
    """
    노션 경제 지표 자동화 시스템의 통합 실행 클래스.

    역할:
        1. 노션 DB에서 '티커' 컬럼을 읽어 지표 목록을 동적으로 조회
        2. yfinance로 각 티커의 최신 가격 수집
        3. OpenAI GPT로 '신광배 팀장 보고용' 시장 분석 리포트 생성
        4. 각 지표 행의 '현재가' 및 'AI리포트' 컬럼 업데이트

    사용 예시:
        analyzer = EconomicAnalyzer()
        analyzer.run()
    """

    def __init__(self, llm_model: str = DEFAULT_LLM_MODEL) -> None:
        """
        Args:
            llm_model: 사용할 OpenAI 모델. 기본값 gpt-4o-mini (비용 최소화).

        Raises:
            EnvironmentError: 필수 환경 변수가 .env 파일에 없을 경우.
        """
        # 📌 필수 환경 변수 일괄 검증 (초기화 시점에 빠르게 실패하는 원칙)
        notion_token = os.environ.get("NOTION_TOKEN")
        database_id  = os.environ.get("DATABASE_ID")
        gemini_key   = os.environ.get("GEMINI_API_KEY")

        missing = [
            name for name, val in {
                "NOTION_TOKEN": notion_token,
                "DATABASE_ID":  database_id,
                "GEMINI_API_KEY": gemini_key,
            }.items() if not val
        ]
        if missing:
            raise EnvironmentError(
                f"다음 환경 변수가 .env 파일에 없습니다: {', '.join(missing)}\n"
                "f:\\Antigravity\\trading\\notion_economic\\.env 파일을 확인해 주세요."
            )

        self._database_id  = database_id
        self._database_id  = database_id
        # Google Gemini 최신 SDK 설정
        self._genai_client = genai.Client(api_key=gemini_key)
        self._llm_model    = llm_model
        self._notion_headers = {
            "Authorization":  f"Bearer {notion_token}",
            "Content-Type":   "application/json",
            "Notion-Version": NOTION_API_VERSION,
        }

    # ── 공개 메서드: 전체 파이프라인 실행 ──────────────────────────────────────
    def run(self) -> None:
        """
        전체 파이프라인을 순서대로 실행합니다.

        파이프라인 순서:
            1. 노션 DB 조회 → 지표 행(IndicatorRow) 목록 로드
            2. yfinance 가격 수집 → IndicatorRow.price 채우기
            3. OpenAI AI 리포트 생성
            4. 노션 DB '현재가' / 'AI리포트' 컬럼 업데이트
        """
        logger.info("=" * 60)
        logger.info("🚀 노션 경제 지표 자동화 시스템 시작")
        logger.info("=" * 60)

        # Step 1: 노션 DB에서 지표 목록 동적 조회
        logger.info("[1/4] 노션 DB에서 지표 목록 조회 중...")
        rows = self._fetch_indicator_rows_from_notion()
        if not rows:
            logger.error("노션 DB에서 지표 행을 하나도 읽지 못했습니다. 종료합니다.")
            return
        logger.info("[1/4] %d개 지표 행 로드 완료", len(rows))

        # Step 2: yfinance로 각 티커의 최신 가격 수집
        logger.info("[2/4] yfinance 가격 수집 중...")
        rows_with_prices = self._fetch_prices(rows)
        success = sum(1 for r in rows_with_prices if r.price is not None)
        logger.info("[2/4] 수집 완료: %d/%d 지표 성공", success, len(rows_with_prices))

        for row in rows_with_prices:
            status = f"{row.price:.4f}" if row.price is not None else "❌ 수집 실패"
            logger.info("      [%s] %s → %s", row.ticker, row.name, status)

        # Step 3: AI 시장 분석 리포트 생성 (종합 리포트 + 지표별 코멘트)
        logger.info("[3/4] AI 리포트 및 지표별 분석 생성 중 (모델: %s)...", self._llm_model)
        summary_report, updated_rows = self._generate_ai_report(rows_with_prices)
        logger.info("[3/4] AI 분석 완료 (종합 리포트 %d자)", len(summary_report))

        # Step 4: 노션 DB 업데이트
        logger.info("[4/4] 노션 DB 업데이트 중...")
        self._update_notion(updated_rows, summary_report)

        print("\n✅ 노션 대시보드 업데이트 완료\n")
        logger.info("=" * 60)
        logger.info("✅ 파이프라인 정상 종료")
        logger.info("=" * 60)

    # ── 내부 메서드: 노션 DB 조회 ──────────────────────────────────────────────
    def _fetch_indicator_rows_from_notion(self) -> list[IndicatorRow]:
        """
        노션 DB의 모든 행을 조회하여 IndicatorRow 목록으로 반환합니다.

        노션 DB의 '티커' 컬럼에서 yfinance 심볼을 읽어옵니다.
        '티커' 컬럼이 비어있는 행은 건너뜁니다.

        Returns:
            list[IndicatorRow]: 조회된 모든 지표 행 목록.
        """
        url = f"{NOTION_BASE_URL}/databases/{self._database_id}/query"
        rows: list[IndicatorRow] = []

        # 📌 페이지네이션 처리: 노션은 한번에 100개까지만 반환
        has_more = True
        next_cursor: Optional[str] = None

        while has_more:
            payload: dict = {"page_size": 100}
            if next_cursor:
                payload["start_cursor"] = next_cursor

            try:
                response = requests.post(
                    url,
                    headers=self._notion_headers,
                    json=payload,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                data = response.json()

            except requests.RequestException as error:
                logger.error("노션 DB 조회 실패: %s", error)
                return rows

            for page in data.get("results", []):
                row = self._parse_notion_page(page)
                if row is not None:
                    rows.append(row)

            has_more   = data.get("has_more", False)
            next_cursor = data.get("next_cursor")

        return rows

    def _parse_notion_page(self, page: dict) -> Optional[IndicatorRow]:
        """
        노션 페이지 딕셔너리에서 IndicatorRow를 파싱합니다.

        '티커' 컬럼이 비어있는 행은 None을 반환하여 건너뜁니다.

        Args:
            page: 노션 API가 반환한 단일 페이지 객체.

        Returns:
            IndicatorRow: 파싱 성공 시. 티커 없거나 파싱 실패 시 None.
        """
        try:
            page_id    = page["id"]
            properties = page["properties"]

            # 📌 title 타입 컬럼을 동적으로 탐색합니다.
            # 노션 DB의 제목 컬럼 키 이름은 사용자 설정에 따라 '이름', 'Name', '제목' 등
            # 다를 수 있으므로, 하드코딩 대신 타입으로 찾습니다.
            name = "UNKNOWN"
            for prop_value in properties.values():
                if prop_value.get("type") == "title":
                    title_list = prop_value.get("title", [])
                    if title_list:
                        name = title_list[0]["plain_text"]
                    break

            # 티커 컬럼 추출 (rich_text 타입)
            ticker_list = properties.get(COLUMN_TICKER, {}).get("rich_text", [])
            ticker = ticker_list[0]["plain_text"].strip() if ticker_list else ""

            # 📌 방어 조건: 티커가 없으면 건너뜀 (단, '시장 종합' 행은 제외)
            if not ticker and name != SUMMARY_ROW_NAME:
                logger.debug("[%s] 티커 없음, 건너뜀", name)
                return None

            return IndicatorRow(page_id=page_id, name=name, ticker=ticker)

        except (KeyError, IndexError) as error:
            logger.warning("페이지 파싱 실패: %s — %s", page.get("id", "?"), error)
            return None

    # ── 내부 메서드: yfinance 가격 수집 ───────────────────────────────────────
    def _fetch_prices(self, rows: list[IndicatorRow]) -> list[IndicatorRow]:
        """
        각 IndicatorRow의 ticker로 yfinance 최신 가격 및 변동률 정보를 수립합니다.
        """
        updated_rows: list[IndicatorRow] = []
        from dataclasses import replace

        for row in rows:
            data = self._fetch_historical_data(row.ticker, row.name)
            if data:
                updated_rows.append(replace(
                    row, 
                    price=data["price"], 
                    change_1d=data["change_1d"], 
                    change_5d=data["change_5d"]
                ))
            else:
                updated_rows.append(row)

        return updated_rows

    def _fetch_historical_data(self, ticker_symbol: str, name: str) -> Optional[dict]:
        """
        과거 데이터를 수집하여 현재가와 등락률을 계산합니다.
        """
        try:
            ticker  = yf.Ticker(ticker_symbol)
            history = ticker.history(period=YFINANCE_PERIOD)

            if history.empty or len(history) < 2:
                logger.warning("[%s] 데이터 부족: %s", name, ticker_symbol)
                return None

            latest_price = float(history["Close"].iloc[-1])
            
            # 전일 대비 변동률
            prev_close = float(history["Close"].iloc[-2])
            change_1d = ((latest_price - prev_close) / prev_close) * 100

            # 5거래일(1주일) 대비 변동률
            change_5d = None
            if len(history) >= 6:
                five_days_ago_close = float(history["Close"].iloc[-6])
                change_5d = ((latest_price - five_days_ago_close) / five_days_ago_close) * 100

            return {
                "price": round(latest_price, 4),
                "change_1d": round(change_1d, 2),
                "change_5d": round(change_5d, 2) if change_5d is not None else None
            }

        except Exception as error:
            logger.error("[%s] 역사적 데이터 수집 오류 (%s): %s", name, ticker_symbol, error)
            return None

    # ── 내부 메서드: AI 리포트 생성 ───────────────────────────────────────────
    def _generate_ai_report(self, rows: list[IndicatorRow]) -> tuple[str, list[IndicatorRow]]:
        """
        수집된 지표 데이터를 기반으로 종합 리포트와 지표별 개별 분석을 생성합니다.
        (v2.4: JSON 형식 응답을 유도하여 데이터 정밀 분석)

        Args:
            rows: 가격이 채워진 IndicatorRow 목록.

        Returns:
            tuple[str, list[IndicatorRow]]: (종합 리포트, 각 행에 개별 코멘트가 채워진 행 목록)
        """
        # 1. 지표 요약 데이터 준비 (변동률 포함)
        data_for_ai = {
            r.name: {
                "ticker": r.ticker, 
                "price": r.price, 
                "change_1d_pct": r.change_1d,
                "change_5d_pct": r.change_5d
            } for r in rows if r.price is not None
        }
        spread_text = self._calculate_yield_spread_text(rows)

        # 2. 고도화된 시스템 페르소나 및 지침
        system_instruction = """당신은 월가 출신의 거시경제 수석 전략가이자 수석 애널리스트입니다.
당신의 임무는 제공된 경제 지표 데이터(현재가, 전일 변동률, 주간 변동률)를 바탕으로 시장의 흐름을 날카롭게 분석하여 신광배 팀장에게 보고하는 것입니다.

[보고 형식 가이드라인]
1. 분석의 깊이: 단순히 수치를 읽어주는 수준을 넘어, 지표 간의 상관관계(예: 금리 상승이 기술주나 금 가격에 미치는 영향 등)를 반드시 언급하세요.
2. 톤앤매너: 전문적이고, 객관적이며, 통찰력이 있어야 합니다. ~인 것 같습니다 보다는 ~로 해석됩니다, ~가 전망됩니다 등의 확신 있는 어조를 사용하세요.
3. 한국어 사용: 모든 보고 내용은 한국어로 작성합니다.

반드시 다음 JSON 형식으로만 응답하세요:
{
  "summary": "핵심 시장 요약 (2~3문장). 지표들 사이의 중첩된 공통 주제만 간결하게 설명하세요.",
  "individual": {
    "지표이름1": "1) 최근 1일/5일 변동의 기술적 의미, 2) 해당 변동을 유발한 근본적인 거시경제 배경, 3) 이 지표가 타 자산군(주식, 채권, 원자재 등)에 미칠 연쇄 영향 등을 포함하여 매우 전문적이고 깊이 있게 분석하세요. (최소 4-5문장 이상의 분석 리포트 형식)",
    "지표이름2": "..."
  }
}
절대 JSON 외의 다른 텍스트를 포함하지 마세요."""

        prompt = f"현재 시장 데이터: {json.dumps(data_for_ai, ensure_ascii=False)}\n참고 데이터(장단기 금리차): {spread_text}"

        try:
            # Gemini 호출
            response = self._genai_client.models.generate_content(
                model=self._llm_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    max_output_tokens=2000,
                    temperature=0.4, # 분석적 창의성을 위해 약간 상향
                    response_mime_type="application/json"
                )
            )

            res_data = json.loads(response.text.strip())
            summary = res_data.get("summary", "분석 결과 없음")
            individual_map = res_data.get("individual", {})

            # 3. 각 행에 개별 분석 결과 매칭
            from dataclasses import replace
            updated_rows = []
            for row in rows:
                comment = individual_map.get(row.name, "")
                updated_rows.append(replace(row, ai_comment=comment))

            return summary, updated_rows

        except Exception as error:
            error_detail = str(error)
            logger.error("Gemini 분석 실패: %s", error_detail)
            print(f"\n❌ AI 분석 실패: {error_detail}\n")
            
            # 실패 시 기본값 반환
            fail_msg = f"⚠️ 분석 실패 (Gemini): {error_detail[:100]}"
            for row in rows:
                row.ai_comment = "분석 실패"
            return fail_msg, rows

    @staticmethod
    def _calculate_yield_spread_text(rows: list[IndicatorRow]) -> str:
        """
        rows에서 ^TNX(10년물)와 ^IRX(2년물)를 찾아 금리차를 계산합니다.

        Args:
            rows: 가격이 채워진 IndicatorRow 목록.

        Returns:
            str: 금리차 계산 결과 텍스트.
        """
        ten_year_row = next((r for r in rows if r.ticker == "^TNX"), None)
        two_year_row = next((r for r in rows if r.ticker == "^IRX"), None)

        if ten_year_row is None or two_year_row is None:
            return "계산 불가 (^TNX 또는 ^IRX 데이터 없음)"
        if ten_year_row.price is None or two_year_row.price is None:
            return "계산 불가 (가격 수집 실패)"

        spread = ten_year_row.price - two_year_row.price
        status = "⚠️ 역전 — 경기침체 선행 신호" if spread < 0 else "✅ 정상 (장기 > 단기)"
        return f"{spread:+.3f}%p ({status})"

    # ── 내부 메서드: 노션 업데이트 ────────────────────────────────────────────
    def _update_notion(self, rows: list[IndicatorRow], summary_report: str) -> None:
        """
        각 지표 행의 '현재가' 및 'AI리포트' 컬럼을 업데이트합니다.
        (v2.4: 개별 코멘트와 종합 보고서를 적절히 조합)

        Args:
            rows           : 개별 코멘트(ai_comment)가 포함된 행 목록.
            summary_report : 종합 시장 분석 보고서.
        """
        for row in rows:
            properties: dict = {}

            # 1. '시장 종합' 행인 경우: 종합 요약만 업데이트
            if row.name == SUMMARY_ROW_NAME:
                properties[COLUMN_SUMMARY] = {
                    "rich_text": [{"type": "text", "text": {"content": summary_report[:MAX_RICH_TEXT_LENGTH]}}]
                }
            
            # 2. 일반 지표 행인 경우: 현재가와 개별 분석만 업데이트
            else:
                if row.price is not None:
                    properties[COLUMN_PRICE] = {"number": row.price}
                
                properties[COLUMN_AI_REPORT] = {
                    "rich_text": [{"type": "text", "text": {"content": row.ai_comment[:MAX_RICH_TEXT_LENGTH]}}]
                }
                # (옵션) 기존 종합요약 내용이 있다면 비움
                properties[COLUMN_SUMMARY] = {"rich_text": []}

            if properties:
                self._patch_notion_page(row.page_id, row.name, properties)

    def _patch_notion_page(self, page_id: str, name: str, properties: dict) -> None:
        """
        노션 페이지 단건을 PATCH 요청으로 업데이트합니다.

        Args:
            page_id    : 업데이트할 노션 페이지 ID.
            name       : 로깅용 지표 이름.
            properties : 노션 API 형식의 속성 딕셔너리.
        """
        url     = f"{NOTION_BASE_URL}/pages/{page_id}"
        payload = {"properties": properties}

        try:
            response = requests.patch(
                url,
                headers=self._notion_headers,
                json=payload,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            logger.info("[%s] 노션 업데이트 성공", name)

        except requests.RequestException as error:
            logger.error("[%s] 노션 업데이트 실패: %s", name, error)


# ── 직접 실행 진입점 ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        analyzer = EconomicAnalyzer()
        analyzer.run()
    except EnvironmentError as env_error:
        print(f"\n❌ 환경 변수 오류: {env_error}\n")
        sys.exit(1)
