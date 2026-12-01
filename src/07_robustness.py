"""7단계: 결과가 모형 선택이나 표준오차 계산 방식에 좌우되지 않는지 확인한다.

실행: python src/07_robustness.py

1) 구장이 있는 9개 구만 쓰는 모형
   다른 구와 비교하지 않고, 같은 구의 홈경기 날을 그 구의 다른 날과 비교한다.
2) 순열 검정
   구장이 9곳뿐이라 군집 표준오차가 지나치게 낙관적일 수 있다. 그래서
   - 경기 효과: 각 구장의 일정을 몇 주씩 밀어 만든 '가짜 일정' 1,000개,
   - 패배 효과: 각 구장 안에서 승패를 무작위로 섞은 '가짜 결과' 1,000개
   에서 얻은 계수 분포와 실제 계수를 비교한다.
3) 119안전센터 단위
   구 전체가 아니라 이름으로 보아 구장 바로 옆에 있는 안전센터의 출동만 센다.

산출물: results/robustness.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

P = Path("data/processed")
RES = Path("results")
RES.mkdir(exist_ok=True)
N_PERM = 1000
FE = "sgg_dow + sgg_month + date"
rng = np.random.default_rng(2025)
rows = []

# 구장 바로 옆 안전센터. 센터 이름(동 이름)으로 고른 것이며 좌표로 검증한 것은 아니다.
# 이름만으로 판단하기 어려운 수원·창원은 넣지 않았다.
NEAR_CENTERS = {
    "잠실": ["종합운동장119안전센터", "잠실119안전센터"], "고척": ["고척119안전센터"],
    "문학": ["관교119안전센터"], "대전": ["부사119안전센터"], "대구": ["고산119안전센터"],
    "광주": ["임동119안전센터"], "사직": ["사직119안전센터"],
}
CITY = {"잠실": "서울", "고척": "서울", "문학": "인천", "대전": "대전", "대구": "대구", "광주": "광주", "사직": "부산"}


def coef(formula: str, data: pd.DataFrame, term: str) -> tuple[float, float, float]:
    m = pf.fepois(formula, data=data, vcov={"CRV1": "sgg"})
    t = m.tidy()
    return t.loc[term, "Estimate"], t.loc[term, "Std. Error"], t.loc[term, "Pr(>|t|)"]


def record(group: str, label: str, term: str, b: float, se: float, p: float, perm_p=None) -> None:
    rows.append({"group": group, "model": label, "term": term, "pct": (np.exp(b) - 1) * 100,
                 "pct_lo": (np.exp(b - 1.96 * se) - 1) * 100, "pct_hi": (np.exp(b + 1.96 * se) - 1) * 100,
                 "p_cluster": p, "p_permutation": perm_p})


def add_keys(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["sgg_dow"] = d["sgg"] + "_" + d["dow"].astype(str)
    d["sgg_month"] = d["sgg"] + "_" + d["month"].astype(str)
    d["date"] = d["night_date"].dt.strftime("%m%d")
    return d


def shifted_schedule(s: pd.DataFrame) -> pd.Series:
    """구장마다 일정을 무작위로 몇 주 밀어(순환) 가짜 홈경기 표시를 만든다. 요일 구조는 유지된다."""
    out = pd.Series(0, index=s.index)
    for _, g in s.groupby("sgg"):
        g = g.sort_values("night_date")
        weeks = len(g) // 7
        k = 7 * rng.integers(1, weeks)
        out.loc[g.index] = np.roll(g["own_home"].to_numpy(), k)
    return out


def shuffled_loss(s: pd.DataFrame) -> pd.Series:
    """구장 안에서 홈경기 날끼리 승패를 섞는다."""
    out = pd.Series(0, index=s.index)
    for _, g in s[s["own_home"] == 1].groupby("sgg"):
        out.loc[g.index] = rng.permutation(g["own_loss"].to_numpy())
    return out


def main() -> None:
    df = add_keys(pd.read_csv(P / "analysis.csv", parse_dates=["night_date"]))
    df["own_draw"] = df["own_home"] * df["draw"]
    s = df[df["is_stadium_sgg"] == 1].copy()

    # 1) 구장이 있는 구만
    for y, name in [("n_alc_trauma", "야간 주취·외상"), ("n_alcohol", "야간 주취"), ("n_trauma", "야간 외상"),
                    ("d_alc_trauma", "낮 주취·외상 (위약)"), ("n_disease", "야간 질병 (위약)")]:
        f = f"{y} ~ own_home + own_loss + own_draw | {FE}"
        for term in ["own_home", "own_loss"]:
            record("0겹 구만", name, term, *coef(f, s, term))

    # 2) 순열 검정 (주 결과: 야간 주취·외상)
    y = "n_alc_trauma"
    b_home, se_h, p_h = coef(f"{y} ~ own_home | {FE}", s, "own_home")
    b_loss, se_l, p_l = coef(f"{y} ~ own_home + own_loss + own_draw | {FE}", s, "own_loss")
    fake_home, fake_loss = [], []
    for _ in range(N_PERM):
        t = s.copy()
        t["own_home"] = shifted_schedule(s)
        fake_home.append(coef(f"{y} ~ own_home | {FE}", t, "own_home")[0])
        t = s.copy()
        t["own_loss"] = shuffled_loss(s)
        fake_loss.append(coef(f"{y} ~ own_home + own_loss + own_draw | {FE}", t, "own_loss")[0])
    perm_home = float(np.mean(np.abs(fake_home) >= abs(b_home)))
    perm_loss = float(np.mean(np.abs(fake_loss) >= abs(b_loss)))
    record("순열 검정", "경기 효과 (일정을 주 단위로 민 가짜 일정)", "own_home", b_home, se_h, p_h, perm_home)
    record("순열 검정", "패배 효과 (승패를 섞은 가짜 결과)", "own_loss", b_loss, se_l, p_l, perm_loss)

    # 3) 구장 옆 안전센터 단위
    c = pd.read_csv(P / "center_panel.csv", parse_dates=["night_date"])
    sched = s[["stadium", "night_date", "own_home", "own_loss", "own_draw", "dow", "month"]]
    parts = []
    for stadium, names in NEAR_CENTERS.items():
        g = c[(c["city"] == CITY[stadium]) & c["cntr_nm"].isin(names)]
        g = g.groupby("night_date")[["alc_trauma", "total"]].sum()
        d = sched[sched["stadium"] == stadium].merge(g, on="night_date", how="left").fillna({"alc_trauma": 0, "total": 0})
        d["sgg"] = stadium
        parts.append(d)
    cp = add_keys(pd.concat(parts, ignore_index=True))
    print("안전센터 단위 하룻밤 평균:", cp.groupby("sgg")[["total", "alc_trauma"]].mean().round(2).to_dict("index"))
    for y, name in [("alc_trauma", "구장 옆 안전센터: 야간 주취·외상"), ("total", "구장 옆 안전센터: 야간 전체 출동")]:
        f = f"{y} ~ own_home + own_loss + own_draw | {FE}"
        for term in ["own_home", "own_loss"]:
            record("안전센터", name, term, *coef(f, cp, term))

    out = pd.DataFrame(rows)
    out.to_csv(RES / "robustness.csv", index=False, encoding="utf-8-sig")
    show = out.copy()
    show["효과(%)"] = show.apply(lambda r: f"{r['pct']:+.1f} [{r['pct_lo']:+.1f}, {r['pct_hi']:+.1f}]", axis=1)
    pd.set_option("display.width", 200)
    print(show[["group", "model", "term", "효과(%)", "p_cluster", "p_permutation"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
