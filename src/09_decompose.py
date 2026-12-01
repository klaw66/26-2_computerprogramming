"""9단계: '연고팀이 진 날 전체 야간 출동 +1.7%'가 어디서 나오는지 쪼개 본다.

실행: python src/09_decompose.py   (08_fanbase.py 를 먼저 실행해야 한다)

쪼개는 기준
  유형     전체 출동을 겹치지 않는 6개로 나눈다 (교통사고 > 주취 > 질병 > 외상 > 그 외 사고 > 미분류 순으로 배정)
  시간대   18시부터 다음 날 03시까지 1시간 단위, 그리고 경기 전(12~17시)과 다음 날 아침(05~08시)
  성별, 이송 여부, 지역(하나씩 빼고 다시 추정)

효과가 진짜라면 (1) 경기가 끝나는 21~22시 이후에만 나타나고, (2) 경기 전 시간대에는
없어야 하며, (3) 한 지역이나 한 유형에만 의존하지 않아야 한다.

산출물: data/processed/region_detail.csv, results/decompose.csv, figures/fig6_decompose.png
"""
import glob
import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
fb = importlib.import_module("08_fanbase")

P = Path("data/processed")
RES = Path("results")
FIG = Path("figures")
N_PERM = 400
rng = np.random.default_rng(7)
NIGHT = [21, 22, 23, 0, 1, 2, 3]
TYPES = ["질병", "교통사고", "주취", "외상", "그 외 사고", "미분류"]


def build_detail() -> pd.DataFrame:
    """기본 단위 x 야간 기준일 x 시각 x 유형 x 성별 x 이송 여부별 건수."""
    path = P / "region_detail.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["night_date"])
    cols = ["dclr_ymd", "dclr_hr", "ctpv_nm", "sgg_nm", "etc_ocrn_type_nm", "trfc_acdnt_se_nm",
            "ptn_sym_se_nm", "ptn_ocrn_type_nm", "trmn_se_nm", "gndr_nm", "trans_clsf_nm"]
    parts = []
    for ch in pd.read_csv(glob.glob("data/*2025*.csv")[0], usecols=cols, dtype=str, encoding="utf-8-sig",
                          chunksize=500_000):
        ch = ch[~ch["trmn_se_nm"].isin(fb.NOT_REAL)]
        sgg = ch["sgg_nm"].fillna("")
        base = ch["ctpv_nm"].map(fb.SIDO_SHORT)
        base = base.mask(ch["ctpv_nm"].eq("경기도"), np.where(sgg.str.startswith("수원시"), "수원", "경기(수원 외)"))
        base = base.mask(ch["ctpv_nm"].eq("경상남도"), np.where(sgg.str.startswith("창원시"), "창원", "경남(창원 외)"))
        date = pd.to_datetime(ch["dclr_ymd"], format="%Y%m%d", errors="coerce")
        hour = pd.to_numeric(ch["dclr_hr"], errors="coerce")
        traffic = ch["trfc_acdnt_se_nm"].notna()
        kind = np.select(
            [traffic, ch["etc_ocrn_type_nm"].eq("단순주취"), ch["ptn_ocrn_type_nm"].eq("질병"),
             ch["ptn_sym_se_nm"].isin(fb.TRAUMA), ch["ptn_ocrn_type_nm"].eq("질병외")],
            ["교통사고", "주취", "질병", "외상", "그 외 사고"], default="미분류")
        f = pd.DataFrame({
            "base": base, "date": date, "hour": hour, "kind": kind,
            "sex": ch["gndr_nm"].fillna("미상"),
            "moved": np.where(ch["trans_clsf_nm"].isin(["이송", "연계이송"]), "이송", "미이송·기타"),
        }).dropna(subset=["base", "date", "hour"])
        f["hour"] = f["hour"].astype(int)
        f["night_date"] = f["date"].where(f["hour"] >= 5, f["date"] - pd.Timedelta(days=1))
        parts.append(f.groupby(["base", "night_date", "hour", "kind", "sex", "moved"]).size().rename("n"))
    d = pd.concat(parts).groupby(level=list(range(6))).sum().reset_index()
    d.to_csv(path, index=False, encoding="utf-8-sig")
    return d


def main() -> None:
    detail = build_detail()
    detail = detail[detail["base"].isin(fb.NARROW_UNITS)].rename(columns={"base": "region"})
    td = pd.read_csv(P / "team_days.csv", parse_dates=["night_date"])
    start, end = td["night_date"].min(), td["night_date"].max()
    grid = pd.MultiIndex.from_product([fb.NARROW_UNITS, pd.date_range(start, end)], names=["region", "night_date"])
    panel = pd.DataFrame(index=grid).reset_index()

    def outcome(name: str, mask: pd.Series, shift_days: int = 0) -> str:
        s = detail[mask].copy()
        s["night_date"] = s["night_date"] - pd.Timedelta(days=shift_days)
        c = s.groupby(["region", "night_date"])["n"].sum().rename(name)
        panel[name] = panel.join(c, on=["region", "night_date"])[name].fillna(0).to_numpy()
        return name

    night = detail["hour"].isin(NIGHT)
    spec = [("전체", "전체 야간 출동", outcome("y_total", night))]
    # 수식에 쓸 수 있도록 열 이름은 번호로 붙인다.
    for i, k in enumerate(TYPES):
        spec.append(("유형", k, outcome(f"y_kind{i}", night & detail["kind"].eq(k))))
    for i, s in enumerate(["남", "여", "미상"]):
        spec.append(("성별", s, outcome(f"y_sex{i}", night & detail["sex"].eq(s))))
    for i, m in enumerate(["이송", "미이송·기타"]):
        spec.append(("이송", m, outcome(f"y_mv{i}", night & detail["moved"].eq(m))))
    hour_spec = [("시간대", "경기 전 12~17시", outcome("y_pre", detail["hour"].between(12, 17)))]
    for h in [18, 19, 20, 21, 22, 23, 0, 1, 2, 3]:
        hour_spec.append(("시간대", f"{h}시", outcome(f"y_h{h}", detail["hour"].eq(h))))
    # 다음 날 05~08시 신고는 달력상 다음 날이므로 하루 당겨서 그날 밤에 붙인다.
    hour_spec.append(("시간대", "다음 날 05~08시", outcome("y_next", detail["hour"].between(5, 8), shift_days=1)))

    d = fb.attach(panel, td, fb.TEAM_CITY)
    evening = d[(d["game"] == 0) | (d["night_game_n"] == d["game"])]   # 저녁 경기만 (시간대 분석용)
    rows = []

    def add(group, label, y, data, rhs="game + loss + draw", term="loss"):
        b, se, p = fb.est(y, rhs, data, term)
        rows.append({"group": group, "label": label, "y": y, "term": term, "coef": b,
                     "pct": (np.exp(b) - 1) * 100, "pct_lo": (np.exp(b - 1.96 * se) - 1) * 100,
                     "pct_hi": (np.exp(b + 1.96 * se) - 1) * 100, "p_cluster": p,
                     "mean": data.loc[data["game"] > 0, y].mean()})

    for group, label, y in spec:
        add(group, label, y, d)
    for group, label, y in hour_spec:
        add(group, label, y, evening)
    for r in [x for x in fb.NARROW_UNITS if x not in ("강원", "제주")]:
        add("지역 제외", f"{r} 제외", "y_total", d[d["region"] != r])
    add("홈·원정", "원정 패배", "y_total", d, "game + loss + draw + home_game + home_loss", "loss")
    add("홈·원정", "홈 패배의 추가 효과", "y_total", d, "game + loss + draw + home_game + home_loss", "home_loss")
    add("패배 종류", "1점 차 패배 (추가)", "y_total", d, "game + loss + draw + one_run_loss", "one_run_loss")
    add("패배 종류", "5점 차 이상 패배 (추가)", "y_total", d, "game + loss + draw + big_loss", "big_loss")

    # 순열 검정: 같은 가짜 승패를 유형과 시간대 결과에 한꺼번에 적용한다.
    tested = [(y, d) for g, _, y in spec if g in ("전체", "유형")] + [(y, evening) for _, _, y in hour_spec]
    real = {r["y"]: r["coef"] for r in rows if r["group"] in ("전체", "유형", "시간대")}
    hits = dict.fromkeys(real, 0)
    for _ in range(N_PERM):
        s = td.copy()
        s["margin"] = s.groupby("team")["margin"].transform(lambda v: rng.permutation(v.to_numpy()))
        s["loss"] = (s["margin"] < 0).astype(int)
        s["draw"] = (s["margin"] == 0).astype(int)
        dp = fb.attach(panel, s, fb.TEAM_CITY)
        ev = dp[(dp["game"] == 0) | (dp["night_game_n"] == dp["game"])]
        for y, src in tested:
            b = fb.est(y, "game + loss + draw", ev if src is evening else dp, "loss")[0]
            hits[y] += abs(b) >= abs(real[y])
    out = pd.DataFrame(rows)
    out["p_permutation"] = [hits[r.y] / N_PERM if r.y in hits and r.group in ("전체", "유형", "시간대") else np.nan
                            for r in out.itertuples()]
    # 전체 증가분 중 각 유형이 차지하는 건수 (평균 건수 x 변화율)
    out["extra_per_night"] = out["mean"] * out["pct"] / 100
    out.to_csv(RES / "decompose.csv", index=False, encoding="utf-8-sig")
    show = out.copy()
    show["효과(%)"] = show.apply(lambda r: f"{r['pct']:+.1f} [{r['pct_lo']:+.1f}, {r['pct_hi']:+.1f}]", axis=1)
    pd.set_option("display.width", 220)
    print(show[["group", "label", "효과(%)", "p_cluster", "p_permutation", "mean", "extra_per_night"]]
          .round(3).to_string(index=False))
    figure(out)


def figure(out: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
        "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666",
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "figure.dpi": 150, "savefig.bbox": "tight",
    })
    blue = "#257de0"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})

    t = out[out["group"].isin(["전체", "유형"])].reset_index(drop=True)
    y = np.arange(len(t))[::-1]
    a.axvline(0, color="#c2c2c2", linewidth=1)
    a.hlines(y, t["pct_lo"], t["pct_hi"], color=blue, linewidth=2)
    a.plot(t["pct"], y, "o", color=blue, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    a.set_yticks(y, [f"{l}\n(하룻밤 {m:.0f}건)" for l, m in zip(t["label"], t["mean"])], color="#191919")
    a.tick_params(length=0)
    a.spines["left"].set_visible(False)
    a.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    a.set_axisbelow(True)
    a.set_xlabel("진 날의 변화율 (%), 선 = 95% 신뢰구간")
    a.set_title("유형별: 어떤 출동이 늘어나는가")

    h = out[out["group"] == "시간대"].reset_index(drop=True)
    x = np.arange(len(h))
    b.axhline(0, color="#c2c2c2", linewidth=1)
    b.vlines(x, h["pct_lo"], h["pct_hi"], color=blue, linewidth=2)
    b.plot(x, h["pct"], "o", color=blue, markersize=7, markeredgecolor="white", markeredgewidth=1.5)
    b.set_xticks(x, [l.replace(" ", "\n") for l in h["label"]], fontsize=9)
    b.tick_params(length=0)
    b.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    b.set_axisbelow(True)
    b.set_ylabel("진 날의 변화율 (%)")
    b.set_title("시간대별: 언제 늘어나는가 (저녁 경기만, 전체 출동)")
    fig.suptitle("연고팀이 진 날의 출동 증가는 어디서 나오는가  |  연고 도시 단위, 2025 정규시즌",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color="#191919")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_decompose.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
