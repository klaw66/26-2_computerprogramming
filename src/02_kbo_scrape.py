"""2단계: KBO 공식 홈페이지에서 2025 정규시즌 일정과 경기 결과를 수집한다.

실행: python src/02_kbo_scrape.py

산출물
  data/processed/kbo_2025.csv   경기당 1행 (취소 경기 포함)

서버에 부담을 주지 않도록 요청 사이에 간격을 두고, 받은 응답은
data/interim/kbo_raw/ 에 저장해 다시 실행할 때는 재요청하지 않는다.
"""
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://www.koreabaseball.com/ws/Schedule.asmx/"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://www.koreabaseball.com/Schedule/Schedule.aspx",
    "X-Requested-With": "XMLHttpRequest",
}
CACHE = Path("data/interim/kbo_raw")
CACHE.mkdir(parents=True, exist_ok=True)
OUT = Path("data/processed/kbo_2025.csv")
SEASON = 2025
DELAY = 0.4  # 초


def fetch(name: str, endpoint: str, data: dict) -> dict:
    """응답을 캐시 파일에서 읽거나, 없으면 요청해서 저장한다."""
    path = CACHE / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    r = requests.post(BASE + endpoint, data=data, headers=HEADERS, timeout=30)
    r.raise_for_status()
    path.write_text(r.text, encoding="utf-8")
    time.sleep(DELAY)
    return r.json()


def text(html: str) -> str:
    return BeautifulSoup(html or "", "lxml").get_text(" ", strip=True)


def parse_schedule(month: int) -> list[dict]:
    j = fetch(f"schedule_{month:02d}", "GetScheduleList", {
        "leId": "1", "srIdList": "0,9,6", "seasonId": str(SEASON),
        "gameMonth": f"{month:02d}", "teamId": "",
    })
    games, day = [], None
    for r in j.get("rows", []):
        cells = r["row"]
        by_class = {c["Class"]: c["Text"] for c in cells if c["Class"]}
        if "day" in by_class:
            day = re.match(r"(\d\d)\.(\d\d)", by_class["day"])
        if "play" not in by_class or day is None:
            continue
        spans = BeautifulSoup(by_class["play"], "lxml").find_all("span", recursive=True)
        names = [s.get_text(strip=True) for s in spans if not s.find_parent("em")]
        if len(names) != 2:
            continue
        m = re.search(r"gameId=(\w+)", " ".join(c["Text"] or "" for c in cells))
        games.append({
            "date": f"{SEASON}-{day.group(1)}-{day.group(2)}",
            "start_time": text(by_class.get("time", "")),
            "away": names[0],
            "home": names[1],
            "game_id": m.group(1) if m else None,
            "stadium": text(cells[-2]["Text"]),
            "note": text(cells[-1]["Text"]).replace("-", "").strip(),
        })
    return games


def parse_scoreboard(game_id: str) -> dict:
    j = fetch(f"score_{game_id}", "GetScoreBoardScroll", {
        "leId": "1", "srId": "0", "seasonId": str(SEASON), "gameId": game_id,
    })
    innings = json.loads(j["table2"])["rows"]

    def runs(row):
        out = []
        for c in row["row"]:
            t = text(c["Text"])
            if t.isdigit():
                out.append(int(t))
        return out

    return {
        "stadium_box": j.get("S_NM"),
        "home_box": j.get("HOME_NM"),
        "away_score": j.get("T_SCORE_CN"),
        "home_score": j.get("B_SCORE_CN"),
        "crowd": int(str(j.get("CROWD_CN") or "0").replace(",", "") or 0),
        "end_time": j.get("END_TM"),
        "away_innings": " ".join(map(str, runs(innings[0]))),
        "home_innings": " ".join(map(str, runs(innings[1]))),
    }


def game_flow(away_inn: str, home_inn: str) -> dict:
    """이닝별 득점에서 '홈팀이 앞선 적이 있는가', '끝내기인가'를 계산한다."""
    a = [int(x) for x in away_inn.split()] if isinstance(away_inn, str) and away_inn else []
    h = [int(x) for x in home_inn.split()] if isinstance(home_inn, str) and home_inn else []
    ac = hc = 0
    home_led = away_led = False
    home_before_last = 0
    for i in range(max(len(a), len(h))):
        if i < len(a):
            ac += a[i]
            away_led |= ac > hc
        if i < len(h):
            home_before_last = hc
            hc += h[i]
            home_led |= hc > ac
    n = len(h)
    # 끝내기: 9회 이후 마지막 말 공격 전에는 앞서지 못했는데 그 공격에서 이긴 경기
    walkoff = n >= 9 and len(a) == n and hc > ac and home_before_last <= ac
    return {"home_led": home_led, "away_led": away_led, "walkoff": bool(walkoff), "innings": max(len(a), n)}


def main() -> None:
    games = []
    for month in range(3, 11):
        games += parse_schedule(month)
    df = pd.DataFrame(games)
    print(f"일정 {len(df)}행 (취소 포함), 박스스코어 수집 대상 {df['game_id'].notna().sum()}경기")

    box = []
    for gid in df["game_id"].dropna():
        try:
            box.append({"game_id": gid, **parse_scoreboard(gid)})
        except Exception as e:  # 한 경기 실패가 전체를 멈추지 않게 한다
            print("실패:", gid, type(e).__name__, e)
    df = df.merge(pd.DataFrame(box), on="game_id", how="left")

    df["played"] = df["home_score"].notna() & df["game_id"].notna()
    df["cancelled"] = ~df["played"]
    flow = df.apply(lambda r: game_flow(r["away_innings"], r["home_innings"]) if r["played"] else {}, axis=1)
    df = pd.concat([df, pd.DataFrame(list(flow), index=df.index)], axis=1)

    d = df["home_score"] - df["away_score"]
    df["margin"] = d                                    # 홈팀 기준 점수 차
    df["result"] = d.apply(lambda x: None if pd.isna(x) else ("승" if x > 0 else "패" if x < 0 else "무"))
    df["home_loss"] = df["result"].eq("패")
    df["home_win"] = df["result"].eq("승")
    df["one_run_loss"] = d.eq(-1)
    df["blown_lead_loss"] = df["home_loss"] & df["home_led"].eq(True)     # 앞서다가 진 경기
    df["comeback_win"] = df["home_win"] & df["away_led"].eq(True)         # 뒤지다가 이긴 경기

    # 경기 전 홈팀의 연패 길이 (홈·원정 구분 없이 그 팀의 직전 경기들 기준)
    df = df.sort_values(["date", "start_time", "game_id"]).reset_index(drop=True)
    streak, losing = {}, []
    for _, r in df.iterrows():
        losing.append(streak.get(r["home"], 0) if r["played"] else None)
        if r["played"]:
            for team, lost, drew in ((r["home"], r["margin"] < 0, r["margin"] == 0),
                                     (r["away"], r["margin"] > 0, r["margin"] == 0)):
                streak[team] = streak.get(team, 0) + 1 if lost else (streak.get(team, 0) if drew else 0)
    df["home_losing_streak"] = losing

    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    p = df[df["played"]]
    print(f"진행 {len(p)}경기, 취소 {int(df['cancelled'].sum())}건")
    print(p["result"].value_counts().to_dict())
    print(p.groupby("stadium").agg(경기=("game_id", "size"), 평균관중=("crowd", "mean")).round(0))


if __name__ == "__main__":
    main()
