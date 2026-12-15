"""상관관계 대시보드: 무엇이 플레이어 참여도를 가르나."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import *  # noqa: F401,F403

df = get_data()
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
   + card(PURPLE, "플레이어", countup(n_players, key="ov-players"), "한 줄 = 한 플레이어")
   + card(BLUE, "높은 참여 비율", countup(share.get('High', 0), 1, suffix="%", key="ov-high"),
          f"낮음 {share.get('Low', 0):.1f}% · 보통 {share.get('Medium', 0):.1f}%")
   + card(ORANGE, "주간 플레이 시간 ↔ 참여도", countup(mat.loc['WeeklyMinutes', 'Engagement'], 2, prefix="ρ ", key="ov-rho"), "세션 수 × 평균 세션 길이(분)")
   + card(GREEN, "주간 플레이 시간만으로 분류 정확도", countup(fit['accuracy'] * 100, 1, suffix="%", key="ov-acc"),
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
