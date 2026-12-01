"""3단계: 구장별로 각 구가 0겹(구장 소재), 1겹(인접), 2겹(같은 도시의 나머지)인지 정한다.

실행: python src/03_rings.py

인접 여부는 기억이 아니라 행정동 경계 파일에서 계산한다.
  경계 자료: vuski/admdongkor ver20250701 (data/raw/ 에 내려받아 둔다)

산출물
  data/processed/stadium_rings.csv   구장 x 구: 겹, 맞닿은 경계 길이, 구장까지 거리
"""
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

GEO = "data/raw/hangjeongdong_20250701.geojson"
OUT = Path("data/processed/stadium_rings.csv")

# 구장 이름은 KBO 일정표 표기를 따른다. 좌표는 (경도, 위도) 근사값이며,
# 아래에서 기대한 구 안에 들어가는지 검증한다.
STADIUMS = {
    "잠실": ("서울", "송파구", 127.0719, 37.5122),
    "고척": ("서울", "구로구", 126.8671, 37.4982),
    "문학": ("인천", "미추홀구", 126.6932, 37.4370),
    "수원": ("수원", "장안구", 127.0097, 37.2997),
    "대전": ("대전", "중구", 127.4312, 36.3163),
    "대구": ("대구", "수성구", 128.6817, 35.8411),
    "광주": ("광주", "북구", 126.8889, 35.1682),
    "사직": ("부산", "동래구", 129.0616, 35.1940),
    "창원": ("창원", "마산회원구", 128.5823, 35.2225),
}
SIDO = {"서울특별시": "서울", "인천광역시": "인천", "대전광역시": "대전",
        "대구광역시": "대구", "광주광역시": "광주", "부산광역시": "부산"}
EXCLUDE = {"인천 강화군", "인천 옹진군", "대구 군위군"}
MIN_BORDER_KM = 0.2   # 꼭짓점만 닿는 경우를 인접으로 보지 않기 위한 최소 경계 길이
BUF = 30              # 행정동 경계 사이의 미세한 틈을 메우는 완충 거리(m)


def load_districts() -> gpd.GeoDataFrame:
    g = gpd.read_file(GEO)
    city, name = [], []
    for sido, sgg in zip(g["sidonm"], g["sggnm"]):
        if sido in SIDO:
            city.append(SIDO[sido]); name.append(sgg)
        elif sgg.startswith("수원시"):
            city.append("수원"); name.append(sgg.replace("수원시", ""))
        elif sgg.startswith("창원시"):
            city.append("창원"); name.append(sgg.replace("창원시", ""))
        else:
            city.append(None); name.append(None)
    g["city"], g["name"] = city, name
    g = g.dropna(subset=["city"])
    g["sgg"] = g["city"] + " " + g["name"]
    g = g[~g["sgg"].isin(EXCLUDE)]
    g = g.to_crs(5179)                       # 미터 단위 좌표계
    g["geometry"] = g.buffer(0)
    return g.dissolve(by="sgg", as_index=False)[["sgg", "city", "geometry"]]


def main() -> None:
    d = load_districts()
    rows = []
    for stadium, (city, home_name, lon, lat) in STADIUMS.items():
        pt = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(5179).iloc[0]
        inside = d[d.contains(pt)]["sgg"].tolist()
        home = f"{city} {home_name}"
        if inside != [home]:
            print(f"[확인 필요] {stadium}: 좌표가 {inside} 안에 있음 (기대: {home})")
        home_geom = d.loc[d["sgg"] == home, "geometry"].iloc[0].buffer(BUF)
        for _, r in d[d["city"] == city].iterrows():
            if r["sgg"] == home:
                ring, border = 0, None
            else:
                # 두 구를 조금씩 넓혀 겹친 띠의 넓이를 폭으로 나누면 맞닿은 경계 길이가 된다.
                border = home_geom.intersection(r["geometry"].buffer(BUF)).area / (2 * BUF) / 1000
                ring = 1 if border >= MIN_BORDER_KM else 2
            rows.append({
                "stadium": stadium, "city": city, "sgg": r["sgg"], "ring": ring,
                "border_km": None if border is None else round(border, 2),
                "dist_km": round(r["geometry"].centroid.distance(pt) / 1000, 2),
                "stadium_edge_km": round(r["geometry"].distance(pt) / 1000, 2),
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    for stadium, g in out.groupby("stadium", sort=False):
        adj = g[g["ring"] == 1].sort_values("border_km", ascending=False)
        print(f"{stadium} | 0겹 {g[g['ring'] == 0]['sgg'].iloc[0]} | 1겹 "
              + ", ".join(f"{s.split()[1]}({b}km)" for s, b in zip(adj["sgg"], adj["border_km"]))
              + f" | 2겹 {int((g['ring'] == 2).sum())}개")


if __name__ == "__main__":
    main()
