# 26-2_computerprogramming

**야구경기 날, 홈팀이 지면 그 도시는 더 위험해지는가?**
KBO 홈경기 결과와 그날 밤 구장 주변의 119 구급출동 (CAS1100-01 Project, 2022143532 이현준)

## 환경설정

Python 3.13에서 개발했습니다.

```
pip install -r requirements.txt
```

## 데이터 준비

가공한 데이터는 `data/processed/`에 들어 있어서, 아래 두 파일 없이도 4단계부터 실행할 수 있습니다.

| 파일 | 받는 곳 | 둘 곳 |
|---|---|---|
| 구급 현황 2025 원본 CSV (1.7GB) | 소방안전 빅데이터 플랫폼 https://www.bigdata-119.kr/goods/goodsInfo?goods_mng_sn=456 | `data/` |
| 행정동 경계 `HangJeongDong_ver20250701.geojson` | https://github.com/vuski/admdongkor (ver20250701) | `data/raw/hangjeongdong_20250701.geojson` 이름으로 저장 |

원본 구급 현황 파일은 GitHub 파일 크기 제한(100MB)을 넘어 올리지 않았습니다.

## 실행 방법

프로젝트 폴더에서 순서대로 실행합니다.

```
python src/01_preprocess.py     # 구급 원본 -> 구 x 날짜 패널 (원본 CSV 필요)
python src/02_kbo_scrape.py     # KBO 경기 결과 수집 (처음 실행 시 약 35분)
python src/03_rings.py          # 구장별 인접 구 계산 (경계 파일 필요)
python src/04_merge.py          # 분석용 표 만들기
python src/05_eda.py            # 탐색 그림 (figures/fig1~3)
python src/06_models.py         # 가설 검정 (results/models.csv, figures/fig4)
python src/07_robustness.py     # 순열 검정 등 (results/robustness.csv, 수 분 소요)
python src/08_fanbase.py        # 연고지 단위 분석 (원본 CSV 필요)
python src/09_decompose.py      # 유형·시간대별 분해 (원본 CSV 필요)
```

원본 파일이 없으면 `04_merge.py`부터 `07_robustness.py`까지 실행하면 됩니다. 보고서의 가설 검정 결과와 그림 1, 2가 그대로 재현됩니다.

## 폴더 구조

```
src/              분석 스크립트 (01~09)
data/processed/   가공·생성한 데이터 (패널, KBO 경기 결과, 거리 구분, 기상 등)
figures/          그림
results/          모형 추정 결과 표
```
