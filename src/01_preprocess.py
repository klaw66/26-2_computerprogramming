"""1단계: 구급 현황 원본(1.7GB)을 나눠 읽어 분석용 패널로 줄인다.

실행: python src/01_preprocess.py   (프로젝트 폴더에서)

산출물
  data/interim/records.csv        구장이 있는 7개 도시의 건별 기록 (GitHub 제외)
  data/processed/panel.csv        시군구 x 야간 기준일 패널
  data/processed/hourly.csv       시군구 x 야간 기준일 x 시각 (17시~익일 04시)
  data/processed/center_panel.csv 119안전센터 x 야간 기준일 패널 (보조 분석용)
"""
import glob
from pathlib import Path

import pandas as pd

RAW = glob.glob("data/*2025*.csv")[0]
INTERIM = Path("data/interim")
OUT = Path("data/processed")
INTERIM.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

USECOLS = [
    "dclr_ymd", "dclr_hr", "ctpv_nm", "sgg_nm", "frstn_nm", "cntr_nm",
    "etc_ocrn_type_nm", "trfc_acdnt_se_nm", "ptn_sym_se_nm", "ptn_ocrn_type_nm",
    "trans_clsf_nm", "trmn_se_nm", "gndr_nm",
]

# 구장이 있는 7개 도시. 시도 전체를 쓰거나(None), 시군구명 앞부분으로 고른다.
CITY_RULES = {
    "서울특별시": ("서울", None),
    "인천광역시": ("인천", None),
    "대전광역시": ("대전", None),
    "대구광역시": ("대구", None),
    "광주광역시": ("광주", None),
    "부산광역시": ("부산", None),
    "경기도": ("수원", "수원시"),
    "경상남도": ("창원", "창원시"),
}
EXCLUDE = {("인천광역시", "강화군"), ("인천광역시", "옹진군"), ("대구광역시", "군위군")}

NOT_REAL = {"취소", "구급오인", "허위"}          # 실제 사고가 아닌 종결구분
TRAUMA = {"열상", "타박상", "찰과상", "골절", "비출혈"}
NIGHT_HOURS = {21, 22, 23, 0, 1, 2, 3}            # 21시 ~ 익일 04시
DAY_HOURS = set(range(9, 16))                     # 위약 검정용 낮 시간대 09~16시


def filter_chunk(ch: pd.DataFrame) -> pd.DataFrame:
    """7개 도시의 행만 남기고 도시 이름(city)을 붙인다."""
    keep = pd.Series(False, index=ch.index)
    city = pd.Series(pd.NA, index=ch.index, dtype="object")
    for ctpv, (name, prefix) in CITY_RULES.items():
        m = ch["ctpv_nm"].eq(ctpv)
        if prefix:
            m &= ch["sgg_nm"].fillna("").str.startswith(prefix)
        keep |= m
        city[m] = name
    ch = ch[keep].copy()
    ch["city"] = city[keep]
    drop = pd.Series(list(zip(ch["ctpv_nm"], ch["sgg_nm"])), index=ch.index).isin(EXCLUDE)
    return ch[~drop & ch["sgg_nm"].notna()]


def main() -> None:
    parts, n_raw = [], 0
    for ch in pd.read_csv(RAW, usecols=USECOLS, dtype=str, encoding="utf-8-sig", chunksize=500_000):
        n_raw += len(ch)
        parts.append(filter_chunk(ch))
    df = pd.concat(parts, ignore_index=True)
    print(f"원본 {n_raw:,}행 -> 7개 도시 {len(df):,}행")

    # 날짜, 시각, 야간 기준일
    df["date"] = pd.to_datetime(df["dclr_ymd"], format="%Y%m%d", errors="coerce")
    df["hour"] = pd.to_numeric(df["dclr_hr"], errors="coerce")
    df = df.dropna(subset=["date", "hour"])
    df["hour"] = df["hour"].astype(int)
    # 00~04시 신고는 전날 밤의 연장이므로 전날 날짜로 귀속한다.
    df["night_date"] = df["date"].where(df["hour"] >= 5, df["date"] - pd.Timedelta(days=1))

    # 사고 분류 (표기 오류 '철과상'은 '찰과상'으로 합친다)
    df["ptn_sym_se_nm"] = df["ptn_sym_se_nm"].replace({"철과상": "찰과상"})
    df["real"] = ~df["trmn_se_nm"].isin(NOT_REAL)
    df["traffic"] = df["trfc_acdnt_se_nm"].notna()
    df["alcohol"] = df["etc_ocrn_type_nm"].eq("단순주취")
    df["trauma"] = df["ptn_sym_se_nm"].isin(TRAUMA) & ~df["traffic"]
    df["alc_trauma"] = df["alcohol"] | df["trauma"]
    df["disease"] = df["ptn_ocrn_type_nm"].eq("질병")
    df["sgg"] = df["city"] + " " + df["sgg_nm"].str.replace(r"^(수원시|창원시)\s*", "", regex=True)

    df.to_csv(INTERIM / "records.csv", index=False, encoding="utf-8-sig")

    cats = ["alc_trauma", "alcohol", "trauma", "traffic", "disease"]
    real = df[df["real"]]
    night = real[real["hour"].isin(NIGHT_HOURS)]
    day = real[real["hour"].isin(DAY_HOURS)]

    # 시군구 x 날짜 패널. 출동이 0건인 날도 행이 있어야 하므로 전체 조합을 먼저 만든다.
    units = df[["city", "sgg"]].drop_duplicates()
    dates = pd.date_range("2025-01-01", "2025-12-30")   # 12/31 밤은 익일 자료가 없어 제외
    panel = units.merge(pd.DataFrame({"night_date": dates}), how="cross")

    def count(frame: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
        g = frame.groupby(["sgg", key])
        out = g[cats].sum().astype(int).add_prefix(prefix)
        out[prefix + "total"] = g.size()
        return out.reset_index().rename(columns={key: "night_date"})

    panel = panel.merge(count(night, "night_date", "n_"), on=["sgg", "night_date"], how="left")
    panel = panel.merge(count(day, "date", "d_"), on=["sgg", "night_date"], how="left")
    # 취소·오인 포함 건수(강건성 점검용)
    allnight = df[df["hour"].isin(NIGHT_HOURS)].groupby(["sgg", "night_date"])["alc_trauma"].sum()
    panel = panel.merge(allnight.rename("n_alc_trauma_all").reset_index(), on=["sgg", "night_date"], how="left")
    num = panel.columns.difference(["city", "sgg", "night_date"])
    panel[num] = panel[num].fillna(0).astype(int)
    panel.to_csv(OUT / "panel.csv", index=False, encoding="utf-8-sig")
    print(f"panel.csv: {len(panel):,}행, 시군구 {panel['sgg'].nunique()}개")

    # 시간대 곡선용: 17시 ~ 익일 04시
    ev = real[real["hour"].isin({17, 18, 19, 20} | NIGHT_HOURS | {4})]
    hourly = ev.groupby(["sgg", "night_date", "hour"])[["alc_trauma", "alcohol", "trauma"]].sum().astype(int)
    hourly["total"] = ev.groupby(["sgg", "night_date", "hour"]).size()
    hourly.reset_index().to_csv(OUT / "hourly.csv", index=False, encoding="utf-8-sig")

    # 안전센터 단위 야간 패널 (0건인 날은 병합 단계에서 채운다)
    cg = night.groupby(["city", "sgg", "frstn_nm", "cntr_nm", "night_date"])
    center = cg[["alc_trauma", "alcohol", "trauma"]].sum().astype(int)
    center["total"] = cg.size()
    center.reset_index().to_csv(OUT / "center_panel.csv", index=False, encoding="utf-8-sig")

    print(panel.groupby("city")[["n_total", "n_alc_trauma", "n_alcohol", "n_trauma"]].mean().round(2))


if __name__ == "__main__":
    main()
