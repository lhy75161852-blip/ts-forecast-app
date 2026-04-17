# 📈 시계열 예측 대시보드

단변량 CSV 파일을 업로드하면 자동 분석 및 ARIMA/SARIMA 기반 시계열 예측을 수행하는 Streamlit 웹앱입니다.

## 주요 기능

| 기능 | 설명 |
|------|------|
| **CSV 업로드** | 임의의 단변량 시계열 CSV 업로드 즉시 분석 |
| **자동 시계열 분해** | 추세/계절성/잔차 분리 시각화 |
| **정상성 검정** | ADF 검정, p-value, 임계값 |
| **ACF / PACF** | 자기상관 분석으로 파라미터 힌트 제공 |
| **Auto ARIMA** | AIC 기준 최적 (p,d,q)(P,D,Q,m) 자동 탐색 |
| **수동 ARIMA/SARIMA** | 직접 파라미터 설정 가능 |
| **예측 시평 조정** | Horizon 파라미터로 예측 기간 자유 설정 |
| **평가 대시보드** | MAE, RMSE, MAPE, R², AIC, BIC |
| **잔차 분석** | 잔차 시계열 / 히스토그램 / Q-Q Plot |
| **결과 다운로드** | 예측값 & 평가지표 CSV 다운로드 |

## 로컬 실행

```bash
# 1. 패키지 설치
pip install -r requirements.txt

# 2. 앱 실행
streamlit run app.py
```

## 🚀 Streamlit Community Cloud 배포 방법 (무료)

### 1단계: GitHub 리포지토리 생성
```bash
git init
git add .
git commit -m "Initial commit: 시계열 예측 대시보드"
git remote add origin https://github.com/<username>/<repo-name>.git
git push -u origin main
```

### 2단계: Streamlit Cloud 배포
1. [share.streamlit.io](https://share.streamlit.io) 접속 → GitHub 계정으로 로그인
2. **"New app"** 클릭
3. Repository, Branch(`main`), Main file(`app.py`) 선택
4. **"Deploy!"** 클릭
5. 약 1~2분 후 `https://<app-name>.streamlit.app` URL 생성 완료 ✅

> 무료 플랜으로 public 리포지토리 앱을 무제한 배포할 수 있습니다.

## CSV 형식 예시

```
date,value
2020-01-01,118.5
2020-02-01,132.1
2020-03-01,129.8
...
```

- `date` 컬럼: 날짜/시간 (다양한 포맷 자동 인식)
- `value` 컬럼: 예측할 수치 값 (컬럼명은 앱 내에서 자유롭게 선택 가능)
- `sample_data.csv` 파일로 즉시 테스트 가능

## 파일 구조

```
📁 ts_forecast_app/
├── app.py              ← 메인 앱
├── requirements.txt    ← 의존성 패키지
├── sample_data.csv     ← 테스트용 샘플 데이터
└── README.md
```
