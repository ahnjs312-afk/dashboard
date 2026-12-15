"""공용: 데이터 불러오기·계산·디자인(wf 테마)."""
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "online_gaming_behavior_dataset.csv"

NUM = ["Age", "PlayTimeHours", "InGamePurchases", "SessionsPerWeek",
       "AvgSessionDurationMinutes", "PlayerLevel", "AchievementsUnlocked"]
LABEL = {
    "Age": "나이", "PlayTimeHours": "플레이 시간", "InGamePurchases": "인게임 구매",
    "SessionsPerWeek": "주간 세션 수", "AvgSessionDurationMinutes": "평균 세션 길이",
    "PlayerLevel": "플레이어 레벨", "AchievementsUnlocked": "업적 수",
    "Difficulty": "난이도", "WeeklyMinutes": "주간 플레이 시간", "Engagement": "참여도",
}
ENG = {"Low": 0, "Medium": 1, "High": 2}
DIFF = {"Easy": 0, "Medium": 1, "Hard": 2}
LEVEL_KO = {"High": "높음", "Medium": "보통", "Low": "낮음"}
# wf.css 색: 잉크 · 본문 · 헤어라인 · 카테고리 강조
INK, BODY, BODY_MID, HAIR, GRID = "#080808", "#363636", "#5a5a5a", "#d8d8d8", "#ececec"
PURPLE, BLUE, GREY, ORANGE, GREEN = "#7a3dff", "#3b89ff", "#898989", "#ff6b00", "#00d722"
FONT = "Paperlogy, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif"

# ---------- 데이터 ----------
@st.cache_data
def load(source) -> pd.DataFrame:
    return pd.read_csv(source)


@st.cache_data
def numeric_frame(df: pd.DataFrame) -> pd.DataFrame:
    c = df[NUM].astype(float).copy()
    c["Difficulty"] = df["GameDifficulty"].map(DIFF)
    c["WeeklyMinutes"] = df["SessionsPerWeek"] * df["AvgSessionDurationMinutes"]
    c["Engagement"] = df["EngagementLevel"].map(ENG)
    return c


@st.cache_data
def corr_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """모든 변수 쌍의 스피어만 ρ (동점은 평균 순위)."""
    return numeric_frame(df).corr(method="spearman").round(2)


@st.cache_data
def threshold_fit(df: pd.DataFrame) -> dict:
    """주간 플레이 시간만으로 참여도를 나누는 두 기준값(10분 간격)을 전수 탐색.

    원본 threshold_fit.py와 같은 탐색 범위(a: 50~1490, b: a+10~2990)를
    누적 합으로 한 번에 계산한다.
    """
    wk = (df["SessionsPerWeek"] * df["AvgSessionDurationMinutes"]).to_numpy()
    eng = df["EngagementLevel"].map(ENG).to_numpy()
    cuts = np.arange(0, 3001, 10)
    # below[k][i] = cuts[i] 미만이면서 등급 k인 인원
    below = np.stack([np.searchsorted(np.sort(wk[eng == k]), cuts, side="left") for k in range(3)])
    tot_high = (eng == 2).sum()
    a_idx = np.arange(np.searchsorted(cuts, 50), np.searchsorted(cuts, 1500))
    best = (-1.0, 0, 0)
    for i in a_idx:
        j = np.arange(i + 1, len(cuts) - 1)  # b < 3000
        correct = below[0][i] + (below[1][j] - below[1][i]) + (tot_high - below[2][j])
        k = int(np.argmax(correct))
        if correct[k] > best[0]:
            best = (float(correct[k]), int(cuts[i]), int(cuts[j[k]]))
    n = len(df)
    lo, hi = best[1], best[2]
    pred = np.where(wk < lo, 0, np.where(wk < hi, 1, 2))
    return {
        "low_cut_min": lo, "high_cut_min": hi, "accuracy": best[0] / n,
        "baseline_accuracy": float((eng == 1).mean()),
        **{f"recall_{name}": float((pred[eng == i] == i).mean()) for name, i in ENG.items()},
    }


def by_sessions(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(df["SessionsPerWeek"], df["EngagementLevel"], normalize="index") * 100
    t = t.reset_index().melt(id_vars="SessionsPerWeek", var_name="level", value_name="pct")
    t["n"] = t["SessionsPerWeek"].map(df["SessionsPerWeek"].value_counts())
    t["참여도"] = t["level"].map(LEVEL_KO)
    t["order"] = t["level"].map({"High": 0, "Medium": 1, "Low": 2})
    return t


def heat(df: pd.DataFrame) -> pd.DataFrame:
    sb = [(0, 3), (4, 7), (8, 11), (12, 15), (16, 19)]
    db = [(10, 39), (40, 69), (70, 99), (100, 129), (130, 179)]
    s, d, high = df["SessionsPerWeek"], df["AvgSessionDurationMinutes"], df["EngagementLevel"] == "High"
    out = []
    for s0, s1 in sb:
        for d0, d1 in db:
            m = s.between(s0, s1) & d.between(d0, d1)
            n = int(m.sum())
            out.append({"세션/주": f"{s0}–{s1}", "평균 세션 길이(분)": f"{d0}–{d1}", "n": n,
                        "high_pct": round(high[m].mean() * 100, 1) if n else None})
    return pd.DataFrame(out)


def means_by_eng(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lv in ["High", "Medium", "Low"]:
        g = df[df["EngagementLevel"] == lv]
        rows.append({
            "참여도": LEVEL_KO[lv], "플레이어": len(g),
            "주간 세션 수": g["SessionsPerWeek"].mean(),
            "평균 세션 길이(분)": g["AvgSessionDurationMinutes"].mean(),
            "주간 플레이(분)": round((g["SessionsPerWeek"] * g["AvgSessionDurationMinutes"]).mean()),
            "플레이 시간(시간)": g["PlayTimeHours"].mean(),
            "레벨": g["PlayerLevel"].mean(), "업적": g["AchievementsUnlocked"].mean(),
            "나이": g["Age"].mean(), "구매율(%)": g["InGamePurchases"].mean() * 100,
        })
    return pd.DataFrame(rows)


def cat_spread(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, ko in [("GameGenre", "장르"), ("Location", "지역"), ("GameDifficulty", "난이도"), ("Gender", "성별")]:
        pct = df.groupby(col)["EngagementLevel"].apply(lambda s: (s == "High").mean() * 100)
        rows.append({"변수": ko, "범주": pct.size, "'높음' 최저(%)": pct.min(),
                     "'높음' 최고(%)": pct.max(), "차이(%p)": pct.max() - pct.min()})
    return pd.DataFrame(rows)


# ---------- 디자인 ----------
CSS = """
<style>
.block-container{max-width:1240px;padding-top:2.5rem;padding-bottom:4rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"]{gap:48px}
[class*="st-key-sec-"],[class*="st-key-card-"]{gap:0 !important}
[class*="st-key-sec-"] > div,[class*="st-key-card-"] > div{margin:0}
.wf{font-family:Paperlogy,sans-serif;color:#080808}
.wf .eyebrow{display:block;font-size:15px;font-weight:500;line-height:19.5px;letter-spacing:1.5px;text-transform:uppercase;color:#5a5a5a;margin:0 0 12px}
.wf h1{font-family:inherit;font-weight:600;font-size:clamp(34px,6vw,56px);line-height:1.04;letter-spacing:-.8px;color:#080808;margin:0;padding:0}
.wf h2{font-family:inherit;font-size:clamp(22px,3vw,32px);font-weight:500;line-height:1.3;letter-spacing:-.32px;color:#080808;margin:0 0 8px;padding:0}
.wf .lead{font-size:clamp(17px,2.2vw,22px);line-height:1.6;letter-spacing:-.2px;color:#363636;margin:24px 0 0;max-width:44em}
.wf .lead b{color:#080808;font-weight:600}
.wf .sub{font-size:16px;line-height:25.6px;letter-spacing:-.16px;color:#5a5a5a;margin:0 0 24px}
.wf .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
.wf .card{border-radius:8px;padding:32px 24px;color:#fff}
.wf .card .k{opacity:.9;font-size:12px;font-weight:500;line-height:16px;letter-spacing:.6px;text-transform:uppercase}
.wf .card .v{font-weight:600;font-size:clamp(36px,4vw,48px);line-height:1.05;letter-spacing:-.8px;margin:16px 0 12px;font-variant-numeric:tabular-nums}
.wf .card .n{opacity:.9;font-size:14px;line-height:22.4px}
.wf .legend{display:flex;gap:20px;flex-wrap:wrap;font-size:14px;color:#5a5a5a;margin:0 0 8px}
.wf .legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.wf .tw{overflow-x:auto}
.wf table{border-collapse:collapse;width:100%;font-size:14px;color:#363636;font-variant-numeric:tabular-nums;border:0}
.wf th,.wf td{padding:12px 16px;border:0;border-bottom:1px solid #d8d8d8;text-align:right;white-space:nowrap}
.wf th{font-size:12.8px;font-weight:550;letter-spacing:.4px;text-transform:uppercase;color:#5a5a5a;border-bottom-color:#080808;background:none}
.wf th:first-child,.wf td:first-child{text-align:left}
.wf td:first-child{color:#080808;font-weight:500}
.wf details{background:#080808;color:#d8d8d8;border-radius:8px;padding:32px;font-size:16px;line-height:25.6px}
.wf details summary{color:#fff;font-size:20px;font-weight:500;line-height:28px;cursor:pointer}
.wf details b{color:#fff;font-weight:500}
.wf details ul{margin:16px 0 0;padding-left:1.2em}
.wf details li{margin:6px 0}
/* 차트 섹션: 헤어라인 카드 */
[class*="st-key-card-"]{border:1px solid #d8d8d8 !important;border-radius:8px !important;padding:32px !important;background:#fff}
.st-key-card-sessions{box-shadow:0 54px 22px rgba(0,0,0,.01),0 30px 18px rgba(0,0,0,.04),0 13px 13px rgba(0,0,0,.08),0 3px 7px rgba(0,0,0,.09)}
@media (max-width:600px){[class*="st-key-card-"]{padding:20px 16px !important}}
/* 툴팁 */
#vg-tooltip-element{font-family:Paperlogy,sans-serif !important;background:#fff !important;border:1px solid #d8d8d8 !important;border-radius:4px !important;
  box-shadow:0 13px 13px rgba(0,0,0,.08),0 3px 7px rgba(0,0,0,.09) !important;font-size:14px !important;padding:8px 12px !important;color:#080808 !important}
#vg-tooltip-element td.key{color:#898989 !important}
/* TargetCursor (static/effects.js) */
.target-cursor{position:fixed;inset:0;z-index:999990;pointer-events:none;overflow:visible}
.target-cursor__corner{position:absolute;top:0;left:0;box-sizing:border-box;border-style:solid;border-color:#fff;transform-origin:0 0;will-change:transform}
.target-cursor__dot{position:absolute;top:0;left:0;border-radius:50%;background:#fff;will-change:transform}
.target-cursor__label{position:absolute;top:0;left:0;color:#fff;font-family:Paperlogy,sans-serif;font-size:12px;font-weight:500;line-height:1;white-space:nowrap;opacity:0;will-change:transform,opacity}
html.tc-on [data-testid="stMain"], html.tc-on [data-testid="stMain"] *{cursor:none !important}
@media (hover:none),(pointer:coarse){.target-cursor{display:none}}
</style>
"""


def countup(value: float, decimals: int = 0, prefix: str = "", suffix: str = "", key: str = "", group: bool = True) -> str:
    """React Bits CountUp: 숫자가 이전 값(처음엔 0)에서 value까지 올라간다. JS가 없으면 최종 값이 그대로 보인다.

    앞뒤 글자는 span 밖에 두고 숫자만 움직인다(HTML 정리 과정에서 속성 값의 앞뒤 공백이 잘리므로).
    """
    number = f"{value:,.{decimals}f}" if group else f"{value:.{decimals}f}"
    return (f'{escape(prefix)}<span data-countup="{value}" data-decimals="{decimals}" '
            f'data-countup-key="{escape(key)}" data-group="{int(group)}">{number}</span>{escape(suffix)}')


def wf(html: str) -> None:
    st.html(f'<div class="wf">{html}</div>')


def section_head(eyebrow: str, title: str, sub: str) -> None:
    wf(f'<span class="eyebrow">{eyebrow}</span><h2>{title}</h2><p class="sub">{sub}</p>')


def html_table(df: pd.DataFrame, fmt: dict) -> str:
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(fmt.get(c, str)(v))}</td>" for c, v in row.items()) + "</tr>"
        for _, row in df.iterrows()
    )
    return f'<div class="tw"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


@alt.theme.register("wf", enable=True)
def wf_theme():
    axis = {"labelColor": BODY_MID, "labelFont": FONT, "labelFontSize": 12.8, "titleColor": BODY_MID,
            "titleFont": FONT, "titleFontSize": 12.8, "titleFontWeight": 400, "domain": False, "ticks": False,
            "gridColor": GRID, "labelPadding": 8}
    return alt.theme.ThemeConfig({"config": {"font": FONT, "view": {"stroke": None}, "axis": axis,
                       "text": {"font": FONT, "fontSize": 12.8, "color": INK, "fontWeight": 550},
                       "legend": {"labelFont": FONT, "titleFont": FONT}, "background": "transparent"}})



def get_data() -> pd.DataFrame:
    """data/ 의 CSV를 읽고, 없으면 올리게 한다."""
    if DATA_PATH.exists():
        return load(DATA_PATH)
    up = st.file_uploader("online_gaming_behavior_dataset.csv 를 올려 줘", type="csv")
    if up is None:
        st.info(f"`{DATA_PATH.relative_to(ROOT)}` 에 CSV를 두거나 위에서 올리면 대시보드가 그려진다.")
        st.stop()
    return load(up)
