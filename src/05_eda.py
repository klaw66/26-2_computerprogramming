"""5단계: 탐색 그림. 회귀모형을 돌리기 전에 자료가 어떤 모양인지 눈으로 확인한다.

실행: python src/05_eda.py

비교 방식(관측/기대 비율)
  경기 날의 실제 출동 건수를, '같은 구·같은 요일의 경기 없는 날 평균'으로 예상한
  건수로 나눈다. 1.0이면 평소와 같고 1.2면 평소보다 20% 많다는 뜻이다.
  요일별로 따로 비교하므로 '경기는 주로 주말에 열린다'는 문제를 피한다.

산출물: figures/fig1_distance_decay.png, fig2_hourly.png, fig3_result.png 와 같은 이름의 CSV
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

P = Path("data/processed")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 150, "savefig.bbox": "tight",
})
Y = "n_alc_trauma"


def obs_exp(d: pd.DataFrame, treated: pd.Series, control: pd.Series, y: str = Y) -> dict:
    """관측/기대 비율. 기대값은 같은 구·같은 요일의 대조일 평균으로 만든다."""
    base = d[control].groupby(["sgg", "dow"])[y].mean().rename("base")
    t = d[treated].join(base, on=["sgg", "dow"]).dropna(subset=["base"])
    exp = t["base"].sum()
    return {"n_days": len(t), "observed": int(t[y].sum()), "expected": round(exp, 1),
            "ratio": t[y].sum() / exp if exp > 0 else float("nan")}


def style(ax, ylabel: str) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)


def fig_distance_decay(df, rings, sd, away) -> None:
    rows = []
    for stadium, r in rings.groupby("stadium"):
        d = df.merge(r[["sgg", "ring"]], on="sgg")
        d = d.merge(sd.loc[sd["stadium"] == stadium, ["night_date", "game"]], on="night_date", how="left")
        d = d.merge(away.loc[away["stadium"] == stadium, ["night_date", "away_game"]].rename(
            columns={"away_game": "team_away"}), on="night_date", how="left")
        d[["game", "team_away"]] = d[["game", "team_away"]].fillna(0)
        d["stadium_key"] = stadium
        rows.append(d)
    long = pd.concat(rows, ignore_index=True)
    long["sgg"] = long["stadium_key"] + "|" + long["sgg"]     # 구장별로 따로 기준선을 만든다
    quiet = (long["game"] == 0) & (long["team_away"] == 0)
    out = []
    for ring, label in [(0, "구장이 있는 구\n(0겹)"), (1, "맞닿은 구\n(1겹)"), (2, "같은 도시의\n나머지 구 (2겹)")]:
        m = long["ring"] == ring
        out.append({"ring": label, "day": "홈경기 날", **obs_exp(long[m], long[m]["game"] == 1, (long[m]["game"] == 0))})
        out.append({"ring": label, "day": "원정경기 날", **obs_exp(
            long[m], (long[m]["team_away"] == 1) & (long[m]["game"] == 0), quiet[m])})
    t = pd.DataFrame(out)
    t.to_csv(FIG / "fig1_distance_decay.csv", index=False, encoding="utf-8-sig")
    print(t.assign(ring=t["ring"].str.replace("\n", " ")).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    labels = t["ring"].unique()
    for i, (day, color) in enumerate([("홈경기 날", BLUE), ("원정경기 날", ORANGE)]):
        s = t[t["day"] == day].set_index("ring").loc[labels]
        x = [k + (i - 0.5) * 0.36 for k in range(len(labels))]
        ax.bar(x, s["ratio"] - 1, bottom=1, width=0.32, color=color, label=day)
        for xi, v in zip(x, s["ratio"]):
            ax.text(xi, v + (0.006 if v >= 1 else -0.006), f"{v:.2f}", ha="center",
                    va="bottom" if v >= 1 else "top", color=INK, fontsize=10)
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_ylim(0.90, 1.12)
    ax.set_xticks(range(len(labels)), labels)
    style(ax, "관측 건수 / 기대 건수 (1.0 = 평소와 같음)")
    ax.set_title("구장에서 멀어질수록 경기 날 효과가 줄어드는가\n야간(21~04시) 주취·외상 출동, 2025 정규시즌")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(FIG / "fig1_distance_decay.png")
    plt.close(fig)


def fig_hourly(df) -> None:
    h = pd.read_csv(P / "hourly.csv", parse_dates=["night_date"])
    s = df[(df["is_stadium_sgg"] == 1) & (df["dow"] != 0)][["sgg", "night_date", "own_home"]]
    order = [17, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4]
    h = s.merge(h, on=["sgg", "night_date"], how="left")
    # 구마다 평소 출동량이 다르고 홈경기 수도 다르므로(잠실은 두 팀), 구별로 먼저
    # 시간당 평균을 낸 뒤 9개 구를 같은 비중으로 평균한다.
    nights = s.groupby(["sgg", "own_home"]).size()
    per = h.groupby(["sgg", "own_home", "hour"])["alc_trauma"].sum().unstack("hour").reindex(columns=order).fillna(0)
    per = per.div(nights, axis=0)
    t = per.groupby("own_home").mean().T
    t.columns = ["경기 없는 날", "홈경기 날"]
    t.to_csv(FIG / "fig2_hourly.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = range(len(order))
    ax.plot(x, t["경기 없는 날"], color=GRAY, linewidth=2, label="경기 없는 날")
    ax.plot(x, t["홈경기 날"], color=BLUE, linewidth=2, label="홈경기 날")
    ax.set_xticks(x, [f"{k}시" for k in order])
    ax.set_ylim(0, None)
    style(ax, "구 하나당 시간당 평균 출동 건수")
    ax.set_title("구장이 있는 구의 시간대별 주취·외상 출동\n화~일요일, 9개 구 평균, 2025 정규시즌")
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(FIG / "fig2_hourly.png")
    plt.close(fig)


def fig_result(df) -> None:
    s = df[df["is_stadium_sgg"] == 1]
    control = s["own_home"] == 0
    groups = [("승리", s["own_win"] == 1), ("패배", s["own_loss"] == 1),
              ("1점 차\n패배", s["one_run_loss"] == 1), ("역전패", s["blown_lead_loss"] == 1),
              ("5점 차 이상\n패배", s["big_loss"] == 1)]
    t = pd.DataFrame([{"result": name, **obs_exp(s, m & (s["own_home"] == 1), control)} for name, m in groups])
    t.to_csv(FIG / "fig3_result.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.bar(t["result"], t["ratio"] - 1, bottom=1, width=0.5, color=BLUE)
    for i, r in t.iterrows():
        ax.text(i, r["ratio"] + (0.006 if r["ratio"] >= 1 else -0.006), f"{r['ratio']:.2f}\n({r['n_days']}일)",
                ha="center", va="bottom" if r["ratio"] >= 1 else "top", color=INK, fontsize=10)
    ax.axhline(1, color=AXIS, linewidth=1)
    ax.set_ylim(0.88, 1.08)
    style(ax, "관측 건수 / 기대 건수 (1.0 = 경기 없는 날과 같음)")
    ax.set_title("홈경기 결과별 그날 밤 주취·외상 출동\n구장이 있는 구, 2025 정규시즌")
    fig.savefig(FIG / "fig3_result.png")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(P / "analysis.csv", parse_dates=["night_date"])
    rings = pd.read_csv(P / "stadium_rings.csv")
    sd = pd.read_csv(P / "stadium_days.csv", parse_dates=["night_date"])
    away = df[df["is_stadium_sgg"] == 1][["stadium", "night_date", "away_game"]]
    base = df[["city", "sgg", "night_date", "dow", Y]]
    fig_distance_decay(base, rings, sd, away)
    fig_hourly(df)
    fig_result(df)


if __name__ == "__main__":
    main()
