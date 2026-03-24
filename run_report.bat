@echo off
:: ============================================================
:: 노션 경제 지표 자동화 시스템 실행 배치 파일
:: ============================================================

echo [INFO] 경제 지표 업데이트를 시작합니다...

:: 1. 가상환경이 존재하는 경우 활성화 (venv 또는 .venv)
if exist venv\Scripts\activate (
    call venv\Scripts\activate
) else if exist .venv\Scripts\activate (
    call .venv\Scripts\activate
)

:: 2. 파이썬 스크립트 실행
python main.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] 스크립트 실행 중 오류가 발생했습니다.
    pause
) else (
    echo [SUCCESS] 업데이트가 완료되었습니다.
)

pause
