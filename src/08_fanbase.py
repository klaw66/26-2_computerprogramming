"""8단계: 연고지(응원 지역) 단위 분석.

실행: python src/08_fanbase.py

구장 주변이 아니라 '그 팀을 응원하는 지역 전체'를 분석 단위로 삼는다.
팀이 홈에서 뛰든 원정에서 뛰든, 그 팀이 진 날 밤과 이긴 날 밤에 연고 지역의
주취·외상 출동이 다른지를 본다.

  좁은 연고지: 연고 도시 (서울, 인천, 수원, 대전, 대구, 광주, 부산, 창원)
  넓은 연고지: 연고 권역 (한화 = 대전·세종·충남·충북, 삼성 = 대구·경북,
               KIA = 광주·전남·전북, 롯데 = 부산·울산, NC = 경남 전체)

모형 (고정효과 포아송)
  건수 ~ 경기수 + 패배수 + 무승부수 | 지역x요일 + 지역x월 + 날짜
  - '패배수' 계수 = 이긴 날에 비해 진 날 출동이 몇 % 다른가 (가설 2)
  - 서울은 세 팀이 있으므로 그날 경기한 팀 수와 진 팀 수를 센다.
  - 날짜 고정효과는 연고팀이 없는 강원·제주까지 넣어 전국 공통 요인을 걸러낸다.
승패를 팀 안에서 무작위로 섞는 순열 검정으로 p값을 다시 확인한다.

산출물: data/processed/region_panel.csv, team_days.csv,
        results/fanbase.csv, figures/fig5_fanbase.png
"""
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf

P = Path("data/processed")
RES = Path("results")
FIG = Path("figures")
N_PERM = 1000
rng = np.random.default_rng(2025)

NOT_REAL = {"취소", "구급오인", "허위"}
TRAUMA = {"열상", "타박상", "찰과상", "철과상", "골절", "비출혈"}
NIGHT_HOURS = {21, 22, 23, 0, 1, 2, 3}
DAY_HOURS = set(range(9, 16))
CATS = ["alc_trauma", "alcohol", "trauma", "traffic", "disease", "total"]

TEAM_CITY = {"LG": "서울", "두산": "서울", "키움": "서울", "SSG": "인천", "KT": "수원",
             "한화": "대전", "삼성": "대구", "KIA": "광주", "롯데": "부산", "NC": "창원"}
MAIN_STADIUM = {"LG": "잠실", "두산": "잠실", "키움": "고척", "SSG": "문학", "KT": "수원",
                "한화": "대전", "삼성": "대구", "KIA": "광주", "롯데": "사직", "NC": "창원"}
# 넓은 연고지: 기본 단위(base) -> 권역 이름
BROAD = {"서울": "서울", "인천": "인천", "수원": "수원",
         "대전": "한화권(충청)", "세종": "한화권(충청)", "충남": "한화권(충청)", "충북": "한화권(충청)",
         "대구": "삼성권(대구·경북)", "경북": "삼성권(대구·경북)",
         "광주": "KIA권(호남)", "전남": "KIA권(호남)", "전북": "KIA권(호남)",
         "부산": "롯데권(부산·울산)", "울산": "롯데권(부산·울산)",
         "창원": "NC권(경남)", "경남(창원 외)": "NC권(경남)",
         "강원": "강원", "제주": "제주"}
BROAD_TEAM = {"LG": "서울", "두산": "서울", "키움": "서울", "SSG": "인천", "KT": "수원",
              "한화": "한화권(충청)", "삼성": "삼성권(대구·경북)", "KIA": "KIA권(호남)",
              "롯데": "롯데권(부산·울산)", "NC": "NC권(경남)"}
NARROW_UNITS = ["서울", "인천", "수원", "대전", "대구", "광주", "부산", "창원", "강원", "제주"]
SIDO_SHORT = {"서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천",
              "광주광역시": "광주", "대전광역시": "대전", "울산광역시": "울산", "세종특별자치시": "세종",
              "강원특별자치도": "강원", "충청북도": "충북", "충청남도": "충남", "전북특별자치도": "전북",
              "전라남도": "전남", "경상북도": "경북", "제주특별자치도": "제주"}


def build_region_panel() -> pd.DataFrame:
    """원본을 다시 읽어 전국을 기본 단위(시도, 수원시, 창원시) x 날짜로 집계한다."""
    path = P / "region_panel.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["night_date"])
    cols = ["dclr_ymd", "dclr_hr", "ctpv_nm", "sgg_nm", "etc_ocrn_type_nm", "trfc_acdnt_se_nm",
            "ptn_sym_se_nm", "ptn_ocrn_type_nm", "trmn_se_nm"]
    night_parts, day_parts = [], []
    for ch in pd.read_csv(glob.glob("data/*2025*.csv")[0], usecols=cols, dtype=str, encoding="utf-8-sig",
                          chunksize=500_000):
        ch = ch[~ch["trmn_se_nm"].isin(NOT_REAL)]
        sgg = ch["sgg_nm"].fillna("")
        base = ch["ctpv_nm"].map(SIDO_SHORT)
        base = base.mask(ch["ctpv_nm"].eq("경기도"), np.where(sgg.str.startswith("수원시"), "수원", "경기(수원 외)"))
        base = base.mask(ch["ctpv_nm"].eq("경상남도"), np.where(sgg.str.startswith("창원시"), "창원", "경남(창원 외)"))
        ch = ch.assign(base=base).dropna(subset=["base"])
        date = pd.to_datetime(ch["dclr_ymd"], format="%Y%m%d", errors="coerce")
        hour = pd.to_numeric(ch["dclr_hr"], errors="coerce")
        traffic = ch["trfc_acdnt_se_nm"].notna()
        alcohol = ch["etc_ocrn_type_nm"].eq("단순주취")
        trauma = ch["ptn_sym_se_nm"].isin(TRAUMA) & ~traffic
        f = pd.DataFrame({"base": ch["base"], "date": date, "hour": hour, "alc_trauma": alcohol | trauma,
                          "alcohol": alcohol, "trauma": trauma, "traffic": traffic,
                          "disease": ch["ptn_ocrn_type_nm"].eq("질병"), "total": True}).dropna(subset=["date", "hour"])
        f["night_date"] = f["date"].where(f["hour"] >= 5, f["date"] - pd.Timedelta(days=1))
        night_parts.append(f[f["hour"].isin(NIGHT_HOURS)].groupby(["base", "night_date"])[CATS].sum())
        day_parts.append(f[f["hour"].isin(DAY_HOURS)].groupby(["base", "date"])[["alc_trauma"]].sum())
    night = pd.concat(night_parts).groupby(level=[0, 1]).sum().add_prefix("n_")
    day = pd.concat(day_parts).groupby(level=[0, 1]).sum().add_prefix("d_").rename_axis(["base", "night_date"])
    panel = night.join(day, how="left").fillna(0).astype(int).reset_index()
    panel = panel[(panel["night_date"] >= "2025-01-01") & (panel["night_date"] <= "2025-12-30")]
    panel.to_csv(path, index=False, encoding="utf-8-sig")
    return panel


def team_days(kbo: pd.DataFrame) -> pd.DataFrame:
    """팀 x 날짜: 경기 여부, 홈 여부, 그 팀 기준 결과. 더블헤더는 마지막 경기 결과를 쓴다."""
    p = kbo[kbo["played"]].sort_values(["date", "start_time"])
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        sign = 1 if side == "home" else -1
        led = p["home_led"] if side == "home" else p["away_led"]
        rows.append(pd.DataFrame({
            "team": p[side], "night_date": p["date"], "margin": sign * p["margin"],
            "at_home": (p["stadium"] == p[side].map(MAIN_STADIUM)).astype(int),
            "led": led.astype(bool).astype(int), "night_game": (p["start_time"].str[:2].astype(int) >= 17).astype(int),
        }))
    t = pd.concat(rows).groupby(["team", "night_date"], as_index=False).last()
    t["game"] = 1
    t["loss"] = (t["margin"] < 0).astype(int)
    t["draw"] = (t["margin"] == 0).astype(int)
    t["one_run_loss"] = (t["margin"] == -1).astype(int)
    t["blown_loss"] = t["loss"] * t["led"]
    t["big_loss"] = (t["margin"] <= -5).astype(int)
    t["home_game"] = t["at_home"]
    t["home_loss"] = t["at_home"] * t["loss"]
    t["night_game_n"] = t["night_game"]
    return t


TREAT = ["game", "loss", "draw", "one_run_loss", "blown_loss", "big_loss", "home_game", "home_loss", "night_game_n"]


def attach(panel: pd.DataFrame, td: pd.DataFrame, team_region: dict) -> pd.DataFrame:
    """지역 x 날짜 패널에 그 지역 연고팀들의 경기 수, 패배 수 등을 붙인다."""
    t = td.assign(region=td["team"].map(team_region)).groupby(["region", "night_date"], as_index=False)[TREAT].sum()
    d = panel.merge(t, on=["region", "night_date"], how="left")
    d[TREAT] = d[TREAT].fillna(0).astype(int)
    d["dow"] = d["night_date"].dt.dayofweek
    d["region_dow"] = d["region"] + "_" + d["dow"].astype(str)
    d["region_month"] = d["region"] + "_" + d["night_date"].dt.month.astype(str)
    d["date"] = d["night_date"].dt.strftime("%m%d")
    return d


FE = "region_dow + region_month + date"


def est(y: str, rhs: str, d: pd.DataFrame, term: str) -> tuple[float, float, float]:
    t = pf.fepois(f"{y} ~ {rhs} | {FE}", data=d, vcov={"CRV1": "region"}).tidy()
    return t.loc[term, "Estimate"], t.loc[term, "Std. Error"], t.loc[term, "Pr(>|t|)"]


def permutation_p(y: str, panel: pd.DataFrame, td: pd.DataFrame, team_region: dict, b_real: float) -> float:
    """팀 안에서 경기 결과(점수 차)를 날짜끼리 섞어 가짜 패배 효과 분포를 만든다."""
    fake = []
    for _ in range(N_PERM):
        s = td.copy()
        s["margin"] = s.groupby("team")["margin"].transform(lambda v: rng.permutation(v.to_numpy()))
        s["loss"] = (s["margin"] < 0).astype(int)
        s["draw"] = (s["margin"] == 0).astype(int)
        fake.append(est(y, "game + loss + draw", attach(panel, s, team_region), "loss")[0])
    return float(np.mean(np.abs(fake) >= abs(b_real)))


def main() -> None:
    base = build_region_panel()
    kbo = pd.read_csv(P / "kbo_2025.csv", parse_dates=["date"])
    td = team_days(kbo)
    td.to_csv(P / "team_days.csv", index=False, encoding="utf-8-sig")
    start, end = td["night_date"].min(), td["night_date"].max()
    base = base[(base["night_date"] >= start) & (base["night_date"] <= end)]
    ycols = [c for c in base.columns if c[:2] in ("n_", "d_")]

    narrow = base[base["base"].isin(NARROW_UNITS)].rename(columns={"base": "region"})
    broad = base.assign(region=base["base"].map(BROAD)).dropna(subset=["region"])
    broad = broad.groupby(["region", "night_date"], as_index=False)[ycols].sum()
    designs = {"좁은 연고지 (도시)": (narrow, TEAM_CITY), "넓은 연고지 (권역)": (broad, BROAD_TEAM)}

    print(td.groupby("team").agg(경기=("game", "sum"), 패=("loss", "sum"), 무=("draw", "sum"),
                                 홈=("home_game", "sum"), 한점차패=("one_run_loss", "sum")).T.to_string())
    rows = []

    def add(design, label, y, rhs, d, term, perm=None):
        b, se, p = est(y, rhs, d, term)
        rows.append({"design": design, "model": label, "term": term, "pct": (np.exp(b) - 1) * 100,
                     "pct_lo": (np.exp(b - 1.96 * se) - 1) * 100, "pct_hi": (np.exp(b + 1.96 * se) - 1) * 100,
                     "p_cluster": p, "p_permutation": perm, "mean_per_night": d.loc[d["game"] > 0, y].mean()})
        return b

    for name, (panel, mapping) in designs.items():
        d = attach(panel, td, mapping)
        print(f"\n[{name}] 지역 {d['region'].nunique()}개 x {d['night_date'].nunique()}일, "
              f"연고지 하룻밤 평균 주취·외상 {d.loc[d['game'] > 0, 'n_alc_trauma'].mean():.1f}건")
        # 주 결과와 순열 검정
        b = est("n_alc_trauma", "game + loss + draw", d, "loss")[0]
        perm = permutation_p("n_alc_trauma", panel, td, mapping, b)
        add(name, "패배 효과 [주 결과]", "n_alc_trauma", "game + loss + draw", d, "loss", perm)
        add(name, "경기 있는 날 (승리 기준)", "n_alc_trauma", "game + loss + draw", d, "game")
        # 결과 변수별
        for y, lab in [("n_alcohol", "주취만"), ("n_trauma", "외상만"), ("n_traffic", "교통사고"),
                       ("n_total", "전체 야간 출동"), ("n_disease", "위약: 야간 질병")]:
            add(name, f"패배 효과 - {lab}", y, "game + loss + draw", d, "loss")
        # 낮 시간대 위약: 저녁 경기만 (낮에는 아직 결과를 모른다)
        dn = d[(d["game"] == 0) | (d["night_game_n"] == d["game"])]
        add(name, "위약: 저녁 경기 날의 낮 시간대", "d_alc_trauma", "game + loss + draw", dn, "loss")
        # 패배의 종류
        for var, lab in [("one_run_loss", "1점 차 패배 (다른 패배 대비 추가)"), ("blown_loss", "역전패 (다른 패배 대비 추가)"),
                         ("big_loss", "5점 차 이상 패배 (다른 패배 대비 추가)")]:
            add(name, lab, "n_alc_trauma", f"game + loss + draw + {var}", d, var)
        # 홈 패배와 원정 패배
        rhs = "game + loss + draw + home_game + home_loss"
        add(name, "원정 패배 효과", "n_alc_trauma", rhs, d, "loss")
        add(name, "홈 패배의 추가 효과 (원정 패배 대비)", "n_alc_trauma", rhs, d, "home_loss")
        add(name, "홈경기 날의 추가 효과 (원정 대비)", "n_alc_trauma", rhs, d, "home_game")
        # 서울 제외 (팀이 하나뿐인 지역만)
        add(name, "패배 효과 - 서울 제외", "n_alc_trauma", "game + loss + draw", d[d["region"] != "서울"], "loss")

    out = pd.DataFrame(rows)
    RES.mkdir(exist_ok=True)
    out.to_csv(RES / "fanbase.csv", index=False, encoding="utf-8-sig")
    show = out.copy()
    show["효과(%)"] = show.apply(lambda r: f"{r['pct']:+.1f} [{r['pct_lo']:+.1f}, {r['pct_hi']:+.1f}]", axis=1)
    pd.set_option("display.width", 220)
    print(show[["design", "model", "term", "효과(%)", "p_cluster", "p_permutation"]].round(3).to_string(index=False))
    figure(out)


def figure(out: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#c2c2c2", "xtick.color": "#666666", "ytick.color": "#191919",
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "figure.dpi": 150, "savefig.bbox": "tight",
    })
    pick = ["패배 효과 [주 결과]", "패배 효과 - 주취만", "패배 효과 - 외상만", "패배 효과 - 교통사고",
            "패배 효과 - 전체 야간 출동", "패배 효과 - 위약: 야간 질병", "위약: 저녁 경기 날의 낮 시간대"]
    labels = ["주취·외상 [주 결과]", "주취만", "외상만", "교통사고", "전체 야간 출동",
              "위약: 야간 질병", "위약: 같은 날 낮 시간대"]
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    for k, (design, color) in enumerate([("좁은 연고지 (도시)", "#257de0"), ("넓은 연고지 (권역)", "#f47230")]):
        t = out[out["design"] == design].set_index("model").loc[pick]
        y = np.arange(len(pick))[::-1] + (0.16 if k == 0 else -0.16)
        ax.hlines(y, t["pct_lo"], t["pct_hi"], color=color, linewidth=2)
        ax.plot(t["pct"], y, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=design)
    ax.set_yticks(np.arange(len(pick))[::-1], labels)
    ax.tick_params(length=0)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("이긴 날 대비 진 날의 야간 출동 건수 변화율 (%), 선 = 95% 신뢰구간", color="#666666")
    ax.set_title("연고팀이 진 날 밤, 연고 지역의 구급출동은 달라지는가\n홈·원정 전 경기, 고정효과 포아송 회귀, 2025 정규시즌")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(FIG / "fig5_fanbase.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
