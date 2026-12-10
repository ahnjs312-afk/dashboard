"""무엇이 플레이어 참여도를 가르나 — 게임 행동 데이터 상관관계 대시보드 (Streamlit)."""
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
PURPLE, BLUE, GREY = "#7a3dff", "#3b89ff", "#898989"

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

# ---------- 머리말 ----------
st.title("무엇이 플레이어 참여도를 가르나")
st.markdown(
    f"참여도(낮음·보통·높음)와 가장 강하게 연결된 변수는 <b>{LABEL[top['variable']]}</b>이다"
    f"(ρ <b>{top['rho']:.2f}</b>). 주간 세션 수와 평균 세션 길이를 곱한 <b>주간 플레이 시간</b> "
    f"하나만으로 플레이어의 <b>{fit['accuracy'] * 100:.1f}%</b>를 맞게 분류할 수 있다. "
    "나이, 성별, 지역, 장르, 난이도, 구매 여부는 참여도와 거의 관계가 없다.",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("플레이어", f"{n_players:,}")
k1.caption("한 줄 = 한 플레이어")
k2.metric("높은 참여 비율", f"{share.get('High', 0):.1f}%")
k2.caption(f"낮음 {share.get('Low', 0):.1f}% · 보통 {share.get('Medium', 0):.1f}%")
k3.metric("주간 플레이 시간 ↔ 참여도", f"ρ {mat.loc['WeeklyMinutes', 'Engagement']:.2f}")
k3.caption("세션 수 × 평균 세션 길이(분)")
k4.metric("주간 플레이 시간만으로 분류 정확도", f"{fit['accuracy'] * 100:.1f}%")
k4.caption(f"{fit['low_cut_min']:,}분 미만 낮음, {fit['high_cut_min']:,}분 이상 높음 · "
           f"전부 '보통'으로 찍으면 {fit['baseline_accuracy'] * 100:.1f}%")

# ---------- 참여도와의 상관 ----------
st.subheader("참여도와의 상관")
st.caption("스피어만 순위 상관 ρ. 1에 가까울수록 같이 오르고, 0이면 관계가 없다. "
           "참여도는 낮음 0 · 보통 1 · 높음 2로 놓았다.")
order = eng_corr["변수"].tolist()
bars = alt.Chart(eng_corr).mark_bar(cornerRadius=2).encode(
    x=alt.X("rho:Q", title="ρ", scale=alt.Scale(domain=[-0.1, 1]), axis=alt.Axis(tickCount=6)),
    y=alt.Y("변수:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False)),
    color=alt.condition(abs(alt.datum.rho) >= 0.3, alt.value(PURPLE), alt.value("#d0d0d0")),
    tooltip=[alt.Tooltip("변수:N"), alt.Tooltip("rho:Q", title="ρ", format=".2f")],
)
labels = bars.mark_text(align="left", dx=4).encode(text=alt.Text("rho:Q", format=".2f"), color=alt.value("#444"))
st.altair_chart((bars + labels).properties(height=32 * len(eng_corr)), width="stretch")

# ---------- 세션 수별 구성 ----------
st.subheader("주간 세션 수가 늘수록 참여도가 올라간다")
st.caption("주간 세션 수별 참여도 구성. 7회까지는 '높음'이 거의 없고, 8회부터 빠르게 늘어난다.")
sess = by_sessions(df)
st.altair_chart(
    alt.Chart(sess).mark_bar().encode(
        x=alt.X("SessionsPerWeek:O", title="주간 세션 수", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("pct:Q", title=None, stack="normalize", axis=alt.Axis(format="%")),
        color=alt.Color("참여도:N", sort=["높음", "보통", "낮음"],
                        scale=alt.Scale(domain=["높음", "보통", "낮음"], range=[PURPLE, BLUE, GREY]),
                        legend=alt.Legend(orient="top", title=None)),
        order=alt.Order("order:Q"),
        tooltip=[alt.Tooltip("SessionsPerWeek:O", title="주간 세션 수"), alt.Tooltip("n:Q", title="플레이어", format=","),
                 "참여도:N", alt.Tooltip("pct:Q", title="비율(%)", format=".1f")],
    ).properties(height=300),
    width="stretch",
)

# ---------- 히트맵 · 상관 행렬 ----------
left, right = st.columns(2)
with left:
    st.subheader("세션 수 × 세션 길이 → 높은 참여 비율")
    st.caption("둘 다 길어야 '높음'이 된다. 세션이 많아도 짧으면, 길어도 드물면 '높음'은 드물다.")
    h = heat(df)
    base = alt.Chart(h).encode(
        x=alt.X("평균 세션 길이(분):N", sort=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("세션/주:N", sort=["16–19", "12–15", "8–11", "4–7", "0–3"]),
    )
    st.altair_chart(
        (base.mark_rect(cornerRadius=3).encode(
            color=alt.Color("high_pct:Q", title="높음(%)", scale=alt.Scale(domain=[0, 100], range=["#f1ebff", PURPLE])),
            tooltip=["세션/주:N", "평균 세션 길이(분):N", alt.Tooltip("high_pct:Q", title="높음(%)", format=".1f"),
                     alt.Tooltip("n:Q", title="플레이어", format=",")],
        ) + base.mark_text().encode(
            text=alt.Text("high_pct:Q", format=".0f"),
            color=alt.condition(alt.datum.high_pct > 55, alt.value("white"), alt.value("#222")),
        )).properties(height=340),
        width="stretch",
    )
with right:
    st.subheader("전체 상관 행렬")
    st.caption("참여도 줄을 빼면 거의 모든 칸이 0 근처다. 변수끼리 서로 독립적이다.")
    keys = list(mat.columns)
    m = mat.rename(index=LABEL, columns=LABEL).reset_index(names="a").melt(id_vars="a", var_name="b", value_name="rho")
    ko = [LABEL[k] for k in keys]
    m = m[m.apply(lambda r: ko.index(r["b"]) < ko.index(r["a"]), axis=1)]  # 아래 삼각형만
    base = alt.Chart(m).encode(
        x=alt.X("b:N", sort=ko, title=None, axis=alt.Axis(labelAngle=-45, labelOverlap=False)),
        y=alt.Y("a:N", sort=ko, title=None, axis=alt.Axis(labelOverlap=False)),
    )
    st.altair_chart(
        (base.mark_rect(cornerRadius=2).encode(
            color=alt.Color("rho:Q", title="ρ", scale=alt.Scale(domain=[-1, 0, 1], range=[BLUE, "#f7f7f7", PURPLE], interpolate="rgb")),
            tooltip=[alt.Tooltip("a:N", title="변수 1"), alt.Tooltip("b:N", title="변수 2"), alt.Tooltip("rho:Q", title="ρ", format=".2f")],
        ) + base.mark_text(fontSize=10).encode(
            text=alt.condition(abs(alt.datum.rho) >= 0.05, alt.Text("rho:Q", format=".2f"), alt.value("")),
            color=alt.condition(abs(alt.datum.rho) > 0.55, alt.value("white"), alt.value("#222")),
        )).properties(height=380),
        width="stretch",
    )

# ---------- 표 ----------
st.subheader("참여도 단계별 평균")
st.caption("세션 수와 세션 길이만 단계마다 크게 다르고, 플레이 시간·나이·구매율은 세 단계가 거의 같다.")
st.dataframe(
    means_by_eng(df).style.format({c: "{:.1f}" for c in ["주간 세션 수", "평균 세션 길이(분)", "플레이 시간(시간)",
                                                         "레벨", "업적", "나이", "구매율(%)"]} | {"플레이어": "{:,}", "주간 플레이(분)": "{:,}"}),
    hide_index=True, width="stretch",
)

st.subheader("범주형 변수는 참여도와 거의 무관하다")
st.caption("각 범주 안에서 '높음' 비율이 가장 낮은 값과 가장 높은 값. 차이가 1~2%p 안팎이면 사실상 차이가 없다는 뜻이다.")
st.dataframe(
    cat_spread(df).style.format({"'높음' 최저(%)": "{:.1f}", "'높음' 최고(%)": "{:.1f}", "차이(%p)": "{:.1f}"}),
    hide_index=True, width="stretch",
)

with st.expander("읽을 때 주의할 점"):
    st.markdown(f"""
- **상관은 원인이 아니다.** 세션을 많이 하는 사람이 참여도가 높게 분류된 것일 뿐, 세션을 늘리게 하면 참여도가 오른다는 뜻은 아니다.
- **참여도 등급이 사실상 주간 플레이 시간으로 정해진 것처럼 보인다.** 두 기준값만으로 대부분이 맞는다는 건, 이 등급이 행동을 요약한 라벨에 가깝다는 신호다. 예측 모델의 목표값으로 쓰기 전에 등급을 어떻게 매겼는지 확인하는 게 좋다.
- **'플레이 시간(시간)' 열이 다른 행동과 따로 논다.** 주간 플레이 시간과의 상관이 ρ {mat.loc['PlayTimeHours', 'WeeklyMinutes']:.2f}로 0에 가깝다. 실제 로그라면 같이 움직여야 할 값이라, 이 열의 정의(하루 평균인지, 누적인지)를 먼저 확인해야 한다.
- **변수 대부분이 서로 거의 완전히 독립적이다.** 나이, 레벨, 업적, 구매 같은 실제 게임 지표끼리도 상관이 0에 가까운 건 드물다. 공개 데이터셋 중 합성(가상) 데이터일 가능성이 높으니, 결론을 실제 게임에 바로 옮기진 말자.
- 분류 기준값은 10분 간격의 모든 쌍을 시험해서 정확도가 가장 높은 쌍을 골랐다(앱이 실행될 때 직접 계산).
""")
