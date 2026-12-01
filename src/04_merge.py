"""4단계: 구급 패널에 경기 결과, 겹(거리) 정보, 기상, 공휴일을 붙여 분석용 표를 만든다.

실행: python src/04_merge.py

산출물
  data/processed/weather.csv       도시별 일 기온·강수 (Open-Meteo 재분석 자료)
  data/processed/stadium_days.csv  구장 x 날짜: 경기 여부와 연고팀 기준 결과
  data/processed/analysis.csv      시군구 x 야간 기준일 분석용 표 (정규시즌 기간)
"""
from pathlib import Path

import holidays
import pandas as pd
import requests

P = Path("data/processed")

# 구장별 연고팀과 좌표(기상 조회용). 잠실은 두 팀이 함께 쓴다.
RESIDENTS = {
    "잠실": ["LG", "두산"], "고척": ["키움"], "문학": ["SSG"], "수원": ["KT"], "대전": ["한화"],
    "대구": ["삼성"], "광주": ["KIA"], "사직": ["롯데"], "창원": ["NC"],
}
CITY_POINT = {  # 도시: (위도, 경도) = 구장 위치
    "서울": (37.5122, 127.0719), "인천": (37.4370, 126.6932), "수원": (37.2997, 127.0097),
    "대전": (36.3163, 127.4312), "대구": (35.8411, 128.6817), "광주": (35.1682, 126.8889),
    "부산": (35.1940, 129.0616), "창원": (35.2225, 128.5823),
}


def get_weather() -> pd.DataFrame:
    """기상청 ASOS는 로그인이 필요해, 키 없이 받을 수 있는 Open-Meteo 과거 자료를 쓴다."""
    path = P / "weather.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["night_date"])
    frames = []
    for city, (lat, lon) in CITY_POINT.items():
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params={
            "latitude": lat, "longitude": lon, "start_date": "2025-01-01", "end_date": "2025-12-31",
            "daily": "temperature_2m_mean,precipitation_sum", "timezone": "Asia/Seoul",
        })
        r.raise_for_status()
        d = r.json()["daily"]
        frames.append(pd.DataFrame({
            "city": city, "night_date": pd.to_datetime(d["time"]),
            "temp": d["temperature_2m_mean"], "rain_mm": d["precipitation_sum"],
        }))
    w = pd.concat(frames, ignore_index=True)
    w.to_csv(path, index=False, encoding="utf-8-sig")
    return w


def stadium_days(kbo: pd.DataFrame) -> pd.DataFrame:
    """구장 x 날짜 단위로 줄인다. 결과는 그 구장 연고팀의 승패로 본다."""
    rows = []
    for (stadium, date), g in kbo[kbo["stadium"].isin(RESIDENTS)].groupby(["stadium", "date"]):
        played = g[g["played"]].sort_values("start_time")
        row = {"stadium": stadium, "night_date": date, "game": int(len(played) > 0),
               "cancelled_only": int(len(played) == 0), "n_games": len(played)}
        if len(played):
            last = played.iloc[-1]                      # 더블헤더는 마지막 경기 결과를 쓴다
            res = RESIDENTS[stadium]
            if last["home"] in res:
                margin, led, trailed = last["margin"], last["home_led"], last["away_led"]
            elif last["away"] in res:                   # 연고팀이 원정팀으로 표기된 경기
                margin, led, trailed = -last["margin"], last["away_led"], last["home_led"]
            else:
                margin, led, trailed = None, None, None
            row.update({
                "local_team": last["home"] if last["home"] in res else last["away"],
                "margin": margin,
                "loss": int(margin is not None and margin < 0),
                "win": int(margin is not None and margin > 0),
                "draw": int(margin is not None and margin == 0),
                "one_run_loss": int(margin == -1),
                "blown_lead_loss": int(margin is not None and margin < 0 and bool(led)),
                "big_loss": int(margin is not None and margin <= -5),
                "walkoff_win": int(bool(last["walkoff"]) and last["home"] in res),
                "crowd": played["crowd"].sum(),
                "start_hour": int(str(last["start_time"])[:2]),
                "end_time": last["end_time"],
                "losing_streak": last["home_losing_streak"] if last["home"] in res else None,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def away_days(kbo: pd.DataFrame) -> pd.DataFrame:
    """구장 x 날짜: 연고팀이 자기 구장이 아닌 곳에서 경기한 날과 그 결과."""
    rows = []
    p = kbo[kbo["played"]]
    for stadium, teams in RESIDENTS.items():
        for team in teams:
            g = p[((p["home"] == team) | (p["away"] == team)) & (p["stadium"] != stadium)]
            for _, r in g.iterrows():
                m = r["margin"] if r["home"] == team else -r["margin"]
                rows.append({"stadium": stadium, "night_date": r["date"],
                             "away_game": 1, "away_loss": int(m < 0), "away_win": int(m > 0)})
    a = pd.DataFrame(rows)
    return a.groupby(["stadium", "night_date"], as_index=False).max()


def main() -> None:
    panel = pd.read_csv(P / "panel.csv", parse_dates=["night_date"])
    rings = pd.read_csv(P / "stadium_rings.csv")
    kbo = pd.read_csv(P / "kbo_2025.csv", parse_dates=["date"])

    sd = stadium_days(kbo)
    sd.to_csv(P / "stadium_days.csv", index=False, encoding="utf-8-sig")
    ad = away_days(kbo)

    start, end = kbo.loc[kbo["played"], "date"].min(), kbo.loc[kbo["played"], "date"].max()
    df = panel[(panel["night_date"] >= start) & (panel["night_date"] <= end)].copy()

    # 0겹: 자기 구 구장의 경기 정보를 그대로 붙인다.
    own = rings[rings["ring"] == 0][["stadium", "sgg"]].merge(sd, on="stadium")
    own = own.rename(columns={"game": "own_home", "cancelled_only": "own_cancelled"})
    own_cols = ["own_home", "own_cancelled", "loss", "win", "draw", "one_run_loss", "blown_lead_loss",
                "big_loss", "walkoff_win", "crowd", "start_hour", "margin", "losing_streak"]
    df = df.merge(own[["sgg", "night_date", "stadium", "local_team", "end_time"] + own_cols],
                  on=["sgg", "night_date"], how="left")
    home_sgg = rings[rings["ring"] == 0].set_index("sgg")["stadium"]
    df["is_stadium_sgg"] = df["sgg"].isin(home_sgg.index).astype(int)
    df["stadium"] = df["sgg"].map(home_sgg)

    # 1겹: 인접한 구의 구장에서 경기가 열렸는지와 그 결과
    adj = rings[rings["ring"] == 1][["stadium", "sgg"]].merge(sd[sd["game"] == 1], on="stadium")
    adj = adj.groupby(["sgg", "night_date"], as_index=False).agg(
        adj_home=("game", "max"), adj_loss=("loss", "max"), adj_win=("win", "max"), adj_crowd=("crowd", "sum"))
    df = df.merge(adj, on=["sgg", "night_date"], how="left")

    # 거리 구간(보조 분석): 그날 경기가 열린 같은 도시 구장까지의 최단 거리
    near = rings.merge(sd[sd["game"] == 1][["stadium", "night_date", "loss"]], on="stadium")
    near = near.groupby(["sgg", "night_date"], as_index=False).agg(game_edge_km=("stadium_edge_km", "min"))
    df = df.merge(near, on=["sgg", "night_date"], how="left")

    # 원정경기 날 (0겹 구에만 의미가 있다)
    df = df.merge(ad, on=["stadium", "night_date"], how="left")

    fill = own_cols[:9] + ["adj_home", "adj_loss", "adj_win", "adj_crowd", "away_game", "away_loss", "away_win"]
    df[fill] = df[fill].fillna(0).astype(int)
    df["own_loss"] = df["own_home"] * df["loss"]
    df["own_win"] = df["own_home"] * df["win"]

    # 달력 변수와 기상
    kr = holidays.KR(years=2025)
    df["dow"] = df["night_date"].dt.dayofweek          # 0=월
    df["month"] = df["night_date"].dt.month
    df["holiday"] = df["night_date"].dt.date.map(lambda d: int(d in kr))
    df["pre_holiday"] = (df["night_date"] + pd.Timedelta(days=1)).dt.date.map(lambda d: int(d in kr))
    df = df.merge(get_weather(), on=["city", "night_date"], how="left")
    df["rain"] = (df["rain_mm"] >= 1).astype(int)
    df["city_date"] = df["city"] + "_" + df["night_date"].dt.strftime("%m%d")

    df.to_csv(P / "analysis.csv", index=False, encoding="utf-8-sig")
    print(f"분석 기간 {start.date()} ~ {end.date()}, {len(df):,}행, 시군구 {df['sgg'].nunique()}개")
    s = df[df["is_stadium_sgg"] == 1]
    print(s.groupby("stadium").agg(홈경기=("own_home", "sum"), 패=("own_loss", "sum"), 승=("own_win", "sum"),
                                   한점차패=("one_run_loss", "sum"), 역전패=("blown_lead_loss", "sum"),
                                   취소=("own_cancelled", "sum"), 원정=("away_game", "sum")))
    print("구·날 수:", {"own_home": int(df["own_home"].sum()), "adj_home": int(df["adj_home"].sum()),
                      "대조": int(((df["own_home"] == 0) & (df["adj_home"] == 0)).sum())})


if __name__ == "__main__":
    main()
