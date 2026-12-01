"""6단계: 가설 검정. 고정효과 포아송 회귀로 경기 효과, 패배 효과, 관중 효과를 추정한다.

실행: python src/06_models.py

읽는 법
  계수 b는 로그 척도다. exp(b) - 1 이 '출동 건수가 몇 % 달라지는가'이다.
  예: b = 0.10 이면 약 10.5% 증가.
  표준오차는 시군구 단위로 군집해 계산한다.

산출물: results/models.csv (모든 모형의 계수), figures/fig4_coefficients.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf

P = Path("data/processed")
RES = Path("results")
RES.mkdir(exist_ok=True)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

Y = "n_alc_trauma"                       # 주 결과: 야간 주취+외상 출동
FE_MAIN = "sgg + city_date"              # 시군구 고정효과 + (도시 x 날짜) 고정효과
VCOV = {"CRV1": "sgg"}
rows = []


def fit(label: str, group: str, formula: str, data: pd.DataFrame, keep: list[str]) -> None:
    """모형을 추정하고 관심 계수만 rows 에 모은다."""
    m = pf.fepois(formula, data=data, vcov=VCOV)
    t = m.tidy()
    for term in keep:
        if term not in t.index:
            continue
        b, se = t.loc[term, "Estimate"], t.loc[term, "Std. Error"]
        rows.append({
            "group": group, "model": label, "term": term, "coef": b, "se": se,
            "p": t.loc[term, "Pr(>|t|)"], "pct": (np.exp(b) - 1) * 100,
            "pct_lo": (np.exp(b - 1.96 * se) - 1) * 100, "pct_hi": (np.exp(b + 1.96 * se) - 1) * 100,
            "n_obs": m._N,
        })


def main() -> None:
    df = pd.read_csv(P / "analysis.csv", parse_dates=["night_date"])
    df["sgg_dow"] = df["sgg"] + "_" + df["dow"].astype(str)
    df["log_crowd"] = np.where(df["own_home"] == 1, np.log(df["crowd"].clip(lower=1)), 0.0)
    home = df.loc[df["own_home"] == 1, "log_crowd"]
    df["log_crowd_c"] = np.where(df["own_home"] == 1, df["log_crowd"] - home.mean(), 0.0)
    df["own_draw"] = df["own_home"] * df["draw"]
    df["own_day_game"] = ((df["own_home"] == 1) & (df["start_hour"] < 17)).astype(int)
    # 거리 구간(보조): 그날 경기가 열린 구장에서 구 경계까지의 거리
    d = df["game_edge_km"]
    df["near_0_3"] = ((df["own_home"] == 0) & (d > 0) & (d <= 3)).astype(int)
    df["near_3_7"] = ((df["own_home"] == 0) & (d > 3) & (d <= 7)).astype(int)

    # ---------- 가설 1: 경기 효과와 거리 감쇠 ----------
    h1 = ["own_home", "adj_home"]
    fit("기본형 (요일·월·공휴일·기상 통제)", "H1",
        f"{Y} ~ own_home + adj_home + holiday + pre_holiday + temp + rain | sgg + dow + month", df, h1)
    fit("강화형 (도시x날짜 고정효과) [주 결과]", "H1", f"{Y} ~ own_home + adj_home | {FE_MAIN}", df, h1)
    fit("강화형 + 구별 요일 효과", "H1", f"{Y} ~ own_home + adj_home | sgg_dow + city_date", df, h1)
    fit("거리 구간 (0km / 3km 이내 / 3~7km)", "H1-거리",
        f"{Y} ~ own_home + near_0_3 + near_3_7 | {FE_MAIN}", df, ["own_home", "near_0_3", "near_3_7"])

    # ---------- 가설 2: 패배 효과 (own_loss 는 '이긴 날 대비 진 날의 추가 효과') ----------
    fit("패배 [주 결과]", "H2", f"{Y} ~ own_home + own_loss + own_draw + adj_home | {FE_MAIN}", df,
        ["own_home", "own_loss"])
    for var, name in [("one_run_loss", "1점 차 패배"), ("blown_lead_loss", "역전패"), ("big_loss", "5점 차 이상 패배")]:
        fit(name, "H2-세부", f"{Y} ~ own_home + own_loss + {var} + own_draw + adj_home | {FE_MAIN}", df,
            ["own_loss", var])
    fit("관중 수 (로그, 평균 중심화)", "H2-세부", f"{Y} ~ own_home + log_crowd_c + adj_home | {FE_MAIN}", df,
        ["own_home", "log_crowd_c"])
    fit("낮 경기 여부", "H2-세부", f"{Y} ~ own_home + own_day_game + adj_home | {FE_MAIN}", df,
        ["own_home", "own_day_game"])
    fit("인접 구의 패배 효과", "H2-세부", f"{Y} ~ own_home + own_loss + adj_home + adj_loss | {FE_MAIN}", df,
        ["adj_home", "adj_loss"])

    # ---------- 가설 3: 원정경기 날 (구장에 군중이 없는 날) ----------
    fit("원정경기와 원정 패배", "H3",
        f"{Y} ~ own_home + own_loss + adj_home + away_game + away_loss | {FE_MAIN}", df,
        ["own_home", "own_loss", "away_game", "away_loss"])

    # ---------- 검증: 효과가 없어야 하는 곳에서 정말 없는가 ----------
    fit("낮 시간대(09~16시) 주취·외상", "위약", f"d_alc_trauma ~ own_home + adj_home | {FE_MAIN}", df, h1)
    fit("야간 질병 출동", "위약", f"n_disease ~ own_home + adj_home | {FE_MAIN}", df, h1)
    fit("취소된 경기 날", "위약", f"{Y} ~ own_home + own_cancelled + adj_home | {FE_MAIN}", df, ["own_cancelled"])

    # ---------- 다른 결과 변수 ----------
    for y, name in [("n_alcohol", "주취만"), ("n_trauma", "외상만"), ("n_traffic", "교통사고"),
                    ("n_total", "전체 야간 출동"), ("n_alc_trauma_all", "주취·외상 (취소·오인 포함)")]:
        fit(name, "결과변수", f"{y} ~ own_home + own_loss + own_draw + adj_home | {FE_MAIN}", df,
            ["own_home", "own_loss", "adj_home"])

    # ---------- 구장을 하나씩 빼고 다시 추정 ----------
    for stadium in sorted(df["stadium"].dropna().unique()):
        sgg = df.loc[df["stadium"] == stadium, "sgg"].iloc[0]
        fit(f"{stadium} 제외", "구장 제외", f"{Y} ~ own_home + own_loss + own_draw + adj_home | {FE_MAIN}",
            df[df["sgg"] != sgg], ["own_home", "own_loss"])
    fit("서울·부산만 (2겹 대조군이 충분한 도시)", "구장 제외",
        f"{Y} ~ own_home + own_loss + own_draw + adj_home | {FE_MAIN}",
        df[df["city"].isin(["서울", "부산"])], ["own_home", "own_loss", "adj_home"])

    out = pd.DataFrame(rows)
    out.to_csv(RES / "models.csv", index=False, encoding="utf-8-sig")
    show = out.copy()
    show["효과(%)"] = show.apply(lambda r: f"{r['pct']:+.1f} [{r['pct_lo']:+.1f}, {r['pct_hi']:+.1f}]", axis=1)
    show["p"] = show["p"].map(lambda v: f"{v:.3f}")
    pd.set_option("display.width", 200)
    print(show[["group", "model", "term", "효과(%)", "p", "n_obs"]].to_string(index=False))
    coef_figure(out)


def coef_figure(out: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#c2c2c2", "xtick.color": "#666666", "ytick.color": "#191919",
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "figure.dpi": 150, "savefig.bbox": "tight",
    })
    pick = [
        ("강화형 (도시x날짜 고정효과) [주 결과]", "own_home", "홈경기: 구장이 있는 구"),
        ("강화형 (도시x날짜 고정효과) [주 결과]", "adj_home", "홈경기: 맞닿은 구"),
        ("패배 [주 결과]", "own_loss", "패배 (승리한 날 대비 추가)"),
        ("1점 차 패배", "one_run_loss", "1점 차 패배 (다른 패배 대비 추가)"),
        ("역전패", "blown_lead_loss", "역전패 (다른 패배 대비 추가)"),
        ("원정경기와 원정 패배", "away_game", "원정경기 날"),
        ("원정경기와 원정 패배", "away_loss", "원정 패배 (원정 승리 대비 추가)"),
        ("낮 시간대(09~16시) 주취·외상", "own_home", "위약: 같은 날 낮 시간대"),
        ("야간 질병 출동", "own_home", "위약: 야간 질병 출동"),
    ]
    t = pd.DataFrame([{**out[(out["model"] == m) & (out["term"] == term)].iloc[0], "label": label}
                      for m, term, label in pick])
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    y = range(len(t))[::-1]
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.hlines(y, t["pct_lo"], t["pct_hi"], color="#257de0", linewidth=2)
    ax.plot(t["pct"], y, "o", color="#257de0", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    for yi, r in zip(y, t.itertuples()):
        ax.text(r.pct_hi + 0.8, yi, f"{r.pct:+.1f}%", va="center", color="#191919", fontsize=10)
    ax.set_yticks(list(y), t["label"])
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("야간 출동 건수 변화율 (%), 점 = 추정값, 선 = 95% 신뢰구간", color="#666666")
    ax.set_title("경기와 경기 결과가 그날 밤 주취·외상 출동에 주는 효과\n고정효과 포아송 회귀, 2025 정규시즌")
    fig.savefig(FIG / "fig4_coefficients.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
