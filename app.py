"""무엇이 플레이어 참여도를 가르나 — 게임 행동 데이터 상관관계 대시보드 (Streamlit)."""
from html import escape
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_PATH = Path(__file__).parent / "data" / "online_gaming_behavior_dataset.csv"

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

st.set_page_config(page_title="게임 행동 데이터 상관관계 대시보드", layout="wide")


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
</style>
"""
st.html(CSS)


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

# ---------- 데이터 불러오기 ----------
if DATA_PATH.exists():
    df = load(DATA_PATH)
else:
    up = st.file_uploader("online_gaming_behavior_dataset.csv 를 올려 줘", type="csv")
    if up is None:
        st.info(f"`{DATA_PATH.relative_to(Path(__file__).parent)}` 에 CSV를 두거나 위에서 올리면 대시보드가 그려진다.")
        st.stop()
    df = load(up)

mat = corr_matrix(df)
fit = threshold_fit(df)
eng_corr = (mat["Engagement"].drop("Engagement").rename("rho").reset_index()
            .rename(columns={"index": "variable"}))
eng_corr = eng_corr.reindex(eng_corr["rho"].abs().sort_values(ascending=False).index)
eng_corr["변수"] = eng_corr["variable"].map(LABEL)
top = eng_corr.iloc[0]
share = df["EngagementLevel"].value_counts(normalize=True) * 100
n_players = len(df)

# ---------- 머리말 · KPI ----------
wf(
    '<span class="eyebrow">Player engagement report</span>'
    "<h1>무엇이 플레이어 참여도를 가르나</h1>"
    f'<p class="lead">참여도(낮음·보통·높음)와 가장 강하게 연결된 변수는 <b>{LABEL[top["variable"]]}</b>이다'
    f'(ρ <b>{top["rho"]:.2f}</b>). 주간 세션 수와 평균 세션 길이를 곱한 <b>주간 플레이 시간</b> 하나만으로 '
    f'플레이어의 <b>{fit["accuracy"] * 100:.1f}</b>%를 맞게 분류할 수 있다. '
    "나이, 성별, 지역, 장르, 난이도, 구매 여부는 참여도와 거의 관계가 없다.</p>"
)


def card(bg: str, k: str, v: str, n: str, fg: str = "#fff") -> str:
    return f'<div class="card" style="background:{bg};color:{fg}"><div class="k">{k}</div><div class="v">{v}</div><div class="n">{n}</div></div>'


wf('<div class="cards">'
   + card(PURPLE, "플레이어", f"{n_players:,}", "한 줄 = 한 플레이어")
   + card(BLUE, "높은 참여 비율", f"{share.get('High', 0):.1f}%",
          f"낮음 {share.get('Low', 0):.1f}% · 보통 {share.get('Medium', 0):.1f}%")
   + card(ORANGE, "주간 플레이 시간 ↔ 참여도", f"ρ {mat.loc['WeeklyMinutes', 'Engagement']:.2f}", "세션 수 × 평균 세션 길이(분)")
   + card(GREEN, "주간 플레이 시간만으로 분류 정확도", f"{fit['accuracy'] * 100:.1f}%",
          f"{fit['low_cut_min']:,}분 미만 낮음, {fit['high_cut_min']:,}분 이상 높음 · "
          f"전부 '보통'으로 찍으면 {fit['baseline_accuracy'] * 100:.1f}%", fg=INK)
   + "</div>")

# ---------- 참여도와의 상관 ----------
with st.container(key="card-eng"):
    section_head("Correlation", "참여도와의 상관",
                 "스피어만 순위 상관 ρ. 1에 가까울수록 같이 오르고, 0이면 관계가 없다. 참여도는 낮음 0 · 보통 1 · 높음 2로 놓았다.")
    order = eng_corr["변수"].tolist()
    eng_corr["판단"] = np.where(eng_corr["rho"].abs() >= 0.3, "뚜렷한 관계", "거의 무관")
    y = alt.Y("변수:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False, labelColor=BODY_MID, labelPadding=10))
    x = alt.X("rho:Q", title=None, scale=alt.Scale(domain=[-0.1, 1]),
              axis=alt.Axis(tickCount=5, format=".1f", grid=False))
    tip = [alt.Tooltip("변수:N"), alt.Tooltip("rho:Q", title="ρ", format=".2f"), alt.Tooltip("판단:N", title=" ")]
    bars = alt.Chart(eng_corr).mark_bar(cornerRadius=2, height={"band": 0.64}).encode(
        x=x, y=y, tooltip=tip,
        color=alt.condition(abs(alt.datum.rho) >= 0.3, alt.value(PURPLE), alt.value(HAIR)),
    )
    vals = alt.Chart(eng_corr).mark_text(align="left", dx=6).encode(x=x, y=y, text=alt.Text("rho:Q", format=".2f"))
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color=INK).encode(x="z:Q")
    st.altair_chart((zero + bars + vals).properties(height=alt.Step(28)), width="stretch")

# ---------- 세션 수별 구성 ----------
with st.container(key="card-sessions"):
    section_head("Sessions", "주간 세션 수가 늘수록 참여도가 올라간다",
                 "주간 세션 수별 참여도 구성. 7회까지는 '높음'이 거의 없고, 8회부터 빠르게 늘어난다.")
    wf(f'<div class="legend"><span><i style="background:{PURPLE}"></i>높음</span>'
       f'<span><i style="background:{BLUE};opacity:.75"></i>보통</span>'
       f'<span><i style="background:{GREY};opacity:.45"></i>낮음</span></div>')
    sess = by_sessions(df)
    sess["op"] = sess["level"].map({"High": 1, "Medium": 0.75, "Low": 0.45})
    st.altair_chart(
        alt.Chart(sess).mark_bar().encode(
            x=alt.X("SessionsPerWeek:O", title="주간 세션 수", axis=alt.Axis(labelAngle=0, titleAnchor="end")),
            y=alt.Y("pct:Q", title=None, stack="zero", scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(tickCount=4, labelExpr="datum.value + '%'")),
            color=alt.Color("참여도:N", scale=alt.Scale(domain=["높음", "보통", "낮음"], range=[PURPLE, BLUE, GREY]), legend=None),
            opacity=alt.Opacity("op:Q", scale=None),
            order=alt.Order("order:Q"),
            tooltip=[alt.Tooltip("SessionsPerWeek:O", title="주간 세션 수"), alt.Tooltip("n:Q", title="플레이어", format=","),
                     "참여도:N", alt.Tooltip("pct:Q", title="비율(%)", format=".1f")],
        ).properties(height=300),
        width="stretch",
    )

# ---------- 히트맵 · 상관 행렬 ----------
left, right = st.columns(2, gap="small")
with left, st.container(key="card-heat"):
    section_head("Heatmap", "세션 수 × 세션 길이 → 높은 참여 비율",
                 "둘 다 길어야 '높음'이 된다. 세션이 많아도 짧으면, 길어도 드물면 '높음'은 드물다.")
    h = heat(df)
    h["op"] = 0.08 + 0.92 * h["high_pct"].fillna(0) / 100
    h["label"] = h["high_pct"].round().astype("Int64").astype(str) + "%"
    base = alt.Chart(h).encode(
        x=alt.X("평균 세션 길이(분):N", sort=None, axis=alt.Axis(labelAngle=0, titleAnchor="end")),
        y=alt.Y("세션/주:N", sort=["16–19", "12–15", "8–11", "4–7", "0–3"], axis=alt.Axis(titleAngle=0, titleAnchor="end", titleY=-8, titleX=-8)),
    )
    st.altair_chart(
        (base.mark_rect(cornerRadius=3, color=PURPLE, width={"band": 0.94}, height={"band": 0.94}).encode(
            opacity=alt.Opacity("op:Q", scale=None),
            tooltip=[alt.Tooltip("세션/주:N", title="세션(회)"), alt.Tooltip("평균 세션 길이(분):N", title="길이(분)"),
                     alt.Tooltip("high_pct:Q", title="높음(%)", format=".1f"), alt.Tooltip("n:Q", title="플레이어", format=",")],
        ) + base.mark_text().encode(
            text="label:N",
            color=alt.condition(alt.datum.high_pct > 55, alt.value("#ffffff"), alt.value(INK)),
        )).properties(height=alt.Step(60)),
        width="stretch",
    )
with right, st.container(key="card-matrix"):
    section_head("Matrix", "전체 상관 행렬", "참여도 줄을 빼면 거의 모든 칸이 0 근처다. 변수끼리 서로 독립적이다.")
    keys = list(mat.columns)
    ko = [LABEL[k] for k in keys]
    m = mat.rename(index=LABEL, columns=LABEL).reset_index(names="a").melt(id_vars="a", var_name="b", value_name="rho")
    m["i"], m["j"] = m["a"].map(ko.index), m["b"].map(ko.index)
    m = m[m["j"] <= m["i"]].copy()  # 아래 삼각형 + 대각선
    m["diag"] = m["i"] == m["j"]
    m["op"] = np.where(m["diag"], 0.5, 0.06 + 0.94 * m["rho"].abs().clip(upper=1))
    m["fill"] = np.where(m["diag"], GRID, np.where(m["rho"] >= 0, PURPLE, BLUE))
    m["label"] = np.where(~m["diag"] & (m["rho"].abs() >= 0.05),
                          m["rho"].map(lambda v: f"{v:.2f}".replace("0.", ".")), "")
    base = alt.Chart(m).encode(
        x=alt.X("b:N", sort=ko, title=None, axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
        y=alt.Y("a:N", sort=ko, title=None, axis=alt.Axis(
            labelOverlap=False, labelColor={"condition": {"test": "datum.value === '참여도'", "value": INK}, "value": BODY_MID})),
    )
    st.altair_chart(
        (base.mark_rect(cornerRadius=2, width={"band": 0.94}, height={"band": 0.94}).encode(
            color=alt.Color("fill:N", scale=None),
            opacity=alt.Opacity("op:Q", scale=None),
            tooltip=[alt.Tooltip("a:N", title="변수 1"), alt.Tooltip("b:N", title="변수 2"), alt.Tooltip("rho:Q", title="ρ", format=".2f")],
        ) + base.mark_text(fontSize=10).encode(
            text="label:N",
            color=alt.condition(abs(alt.datum.rho) > 0.55, alt.value("#ffffff"), alt.value(INK)),
        )).properties(height=alt.Step(30)),
        width="stretch",
    )

# ---------- 표 ----------
f1 = lambda v: f"{v:.1f}"
fint = lambda v: f"{int(v):,}"
with st.container(key="sec-means"):
    section_head("Averages", "참여도 단계별 평균",
                 "세션 수와 세션 길이만 단계마다 크게 다르고, 플레이 시간·나이·구매율은 세 단계가 거의 같다.")
    me = means_by_eng(df)
    wf(html_table(me, {c: f1 for c in me.columns[2:]} | {"플레이어": fint, "주간 플레이(분)": fint}))

with st.container(key="sec-cats"):
    section_head("Categories", "범주형 변수는 참여도와 거의 무관하다",
                 "각 범주 안에서 '높음' 비율이 가장 낮은 값과 가장 높은 값. 차이가 1~2%p 안팎이면 사실상 차이가 없다는 뜻이다.")
    cs = cat_spread(df)
    wf(html_table(cs, {c: f1 for c in cs.columns[2:]} | {"범주": fint}))

wf(f"""<details><summary>읽을 때 주의할 점</summary><ul>
<li><b>상관은 원인이 아니다.</b> 세션을 많이 하는 사람이 참여도가 높게 분류된 것일 뿐, 세션을 늘리게 하면 참여도가 오른다는 뜻은 아니다.</li>
<li><b>참여도 등급이 사실상 주간 플레이 시간으로 정해진 것처럼 보인다.</b> 두 기준값만으로 대부분이 맞는다는 건, 이 등급이 행동을 요약한 라벨에 가깝다는 신호다. 예측 모델의 목표값으로 쓰기 전에 등급을 어떻게 매겼는지 확인하는 게 좋다.</li>
<li><b>'플레이 시간(시간)' 열이 다른 행동과 따로 논다.</b> 주간 플레이 시간과의 상관이 ρ <b>{mat.loc['PlayTimeHours', 'WeeklyMinutes']:.2f}</b>로 0에 가깝다. 실제 로그라면 같이 움직여야 할 값이라, 이 열의 정의(하루 평균인지, 누적인지)를 먼저 확인해야 한다.</li>
<li><b>변수 대부분이 서로 거의 완전히 독립적이다.</b> 나이, 레벨, 업적, 구매 같은 실제 게임 지표끼리도 상관이 0에 가까운 건 드물다. 공개 데이터셋 중 합성(가상) 데이터일 가능성이 높으니, 결론을 실제 게임에 바로 옮기진 말자.</li>
<li>분류 기준값은 10분 간격의 모든 쌍을 시험해서 정확도가 가장 높은 쌍을 골랐다(앱이 실행될 때 직접 계산).</li>
</ul></details>""")
