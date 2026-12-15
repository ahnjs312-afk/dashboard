"""회귀·군집 분석: 어떤 플레이 습관이 참여도와 관련이 있을까?"""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import *  # noqa: F401,F403

RED = "#ee1d36"
CLUSTER_COLORS = [PURPLE, BLUE, ORANGE, GREEN, "#ed52cb", RED, "#222222", GREY]
FEATURES = ["SessionsPerWeek", "AvgSessionDurationMinutes", "WeeklyMinutes", "PlayTimeHours", "PlayerLevel",
            "AchievementsUnlocked", "Age", "InGamePurchases", "Difficulty", "Engagement"]
TARGETS = ["Engagement", "PlayerLevel", "AchievementsUnlocked", "PlayTimeHours", "AvgSessionDurationMinutes",
           "SessionsPerWeek", "Age"]
TARGET_NOTE = {"Engagement": "참여도 점수 (낮음 0 · 보통 1 · 높음 2)"}
UNIT = {"SessionsPerWeek": "회", "AvgSessionDurationMinutes": "분", "WeeklyMinutes": "분", "PlayTimeHours": "시간",
        "Age": "세", "Engagement": "점"}
SEED = 42
SAMPLE = 2000  # 산점도에 찍는 점 수

st.html("""<style>
.wf .mcards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}
.wf .mcard{border:1px solid #d8d8d8;border-radius:8px;padding:24px}
.wf .mcard .k{font-size:12px;font-weight:500;letter-spacing:.3px;color:#5a5a5a}
.wf .mcard .v{font-weight:600;font-size:clamp(30px,3.4vw,40px);line-height:1.1;letter-spacing:-.6px;margin-top:12px;font-variant-numeric:tabular-nums}
.wf .eq{background:#f6f6f6;border-radius:8px;padding:16px 20px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:15px;line-height:1.7;color:#080808}
.wf .eq .pos{color:#7a3dff}.wf .eq .neg{color:#ee1d36}
.wf .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;vertical-align:0}
.wf .prof th{white-space:normal;padding:10px 8px;vertical-align:bottom}.wf .prof td{padding:10px 8px}
.wf .prof th.used{color:#7a3dff}
.wf .foot{font-size:14px;color:#5a5a5a;line-height:1.6}
</style>""")

df = get_data()
num = numeric_frame(df)


# ---------- 계산 ----------
@st.cache_data
def fit_regression(num: pd.DataFrame, target: str, feats: tuple, standardize: bool) -> dict:
    X, y = num[list(feats)].to_numpy(float), num[target].to_numpy(float)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    model = LinearRegression().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    coef = model.coef_.copy()
    if standardize:  # 특성 1 표준편차가 늘 때 목표값 변화
        coef = coef * X_tr.std(axis=0)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_te), size=min(SAMPLE, len(y_te)), replace=False)
    return {"r2": r2_score(y_te, pred), "rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
            "intercept": float(model.intercept_), "raw_coef": model.coef_.tolist(), "coef": coef.tolist(),
            "actual": y_te[idx], "pred": pred[idx], "n_train": len(y_tr), "n_test": len(y_te)}


@st.cache_data
def scaled(num: pd.DataFrame, feats: tuple, normalize: bool) -> np.ndarray:
    X = num[list(feats)].to_numpy(float)
    return StandardScaler().fit_transform(X) if normalize else X


@st.cache_data
def silhouettes(num: pd.DataFrame, feats: tuple, normalize: bool) -> pd.DataFrame:
    X = scaled(num, feats, normalize)
    rows = []
    for k in range(2, 9):
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
        rows.append({"k": k, "silhouette": silhouette_score(X, labels, sample_size=4000, random_state=SEED)})
    return pd.DataFrame(rows)


@st.cache_data
def cluster(num: pd.DataFrame, feats: tuple, normalize: bool, k: int) -> np.ndarray:
    labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(scaled(num, feats, normalize))
    # 군집 번호를 크기 순서로 다시 매긴다 (가장 큰 군집이 1)
    order = pd.Series(labels).value_counts().index.tolist()
    return np.array([order.index(v) + 1 for v in labels])


def name(col: str) -> str:
    return LABEL[col]


def num_fmt(v: float) -> str:
    """지수 표기 없이: 큰 값은 소수 셋째, 아주 작은 값은 유효숫자 둘."""
    a = abs(v)
    if a == 0 or a >= 0.01:
        return f"{a:.3f}"
    digits = 1 - int(np.floor(np.log10(a)))
    return f"{a:.{digits}f}"


def mcard(k: str, v: str) -> str:
    return f'<div class="mcard"><div class="k">{k}</div><div class="v">{v}</div></div>'


# ---------- 사이드바 ----------
with st.sidebar:
    mode = st.segmented_control("분석 종류", ["회귀", "군집"], default="회귀", key="mode") or "회귀"
    if mode == "회귀":
        target = st.selectbox("🎯 목표 변수", TARGETS, format_func=lambda c: TARGET_NOTE.get(c, name(c)))
        options = [c for c in FEATURES if c != target]
        default = [c for c in options if c not in ("WeeklyMinutes", "Engagement")]
        feats = st.pills("예측에 쓸 값 (특성)", options, selection_mode="multi", default=default,
                         format_func=name, key=f"feats-{target}")
        standardize = st.toggle("계수를 표준화해서 보기", value=False,
                                help="단위가 다른 변수끼리 비교할 때 켠다. 특성이 1 표준편차 늘 때 목표값이 얼마나 바뀌는지 보여 준다.")
        st.caption("'주간 플레이 시간'(세션 수 × 세션 길이)만 넣어도 R²가 0.59쯤 나오는데, 다 넣어도 0.6 근처에서 멈춘다. "
                   "참여도가 주간 플레이 시간에 직선이 아니라 계단처럼 달라지기 때문이다. "
                   "상관관계 대시보드에서는 기준값 두 개만으로 88.5%를 맞혔다.")
    else:
        default = ["SessionsPerWeek", "AvgSessionDurationMinutes", "PlayerLevel", "AchievementsUnlocked"]
        feats = st.pills("군집에 쓸 값", FEATURES, selection_mode="multi", default=default, format_func=name, key="cfeats")
        k = st.slider("군집 수 k", 2, 8, 3)
        normalize = st.toggle("정규화", value=True, help="변수마다 평균 0, 표준편차 1로 맞춘다. 단위가 큰 변수가 군집을 좌우하지 않게 한다.")

# ---------- 머리말 ----------
wf('<span class="eyebrow">Analysis</span><h1>회귀·군집 분석</h1>'
   f'<p class="sub" style="margin-top:16px">플레이어 {len(df):,}명 · 탐구 질문: 어떤 플레이 습관이 참여도와 관련이 있을까?</p>')

if not feats or (mode == "군집" and len(feats) < 2):
    st.info("왼쪽에서 값을 " + ("하나 이상" if mode == "회귀" else "두 개 이상") + " 골라 줘.")
    st.stop()
feats = tuple(feats)

# ---------- 회귀 ----------
if mode == "회귀":
    r = fit_regression(num, target, feats, standardize)
    unit = UNIT.get(target, "")
    wf('<div class="mcards">' + mcard("R² (설명력)", countup(r["r2"], 3, key="reg-r2"))
       + mcard("RMSE (평균 오차)", countup(r["rmse"], 2, suffix=unit, key="reg-rmse"))
       + mcard("사용한 특성", countup(len(feats), suffix="개", key="reg-n")) + "</div>")

    terms = "".join(
        f' <span class="{"pos" if c >= 0 else "neg"}">{"+" if c >= 0 else "−"} {num_fmt(c)}</span>×{name(f)}'
        for f, c in zip(feats, r["raw_coef"]))
    wf(f'<div class="eq">{name(target)} = {"−" if r["intercept"] < 0 else ""}{num_fmt(r["intercept"])}{terms}</div>')

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        wf(f'<h2 style="font-size:20px">변수별 영향 ({"표준화 " if standardize else ""}회귀 계수)</h2>')
        co = pd.DataFrame({"변수": [name(f) for f in feats], "coef": r["coef"]})
        co = co.reindex(co["coef"].abs().sort_values(ascending=False).index)
        co["sign"] = np.where(co["coef"] >= 0, "+", "−")
        lim = max(co["coef"].abs().max(), 1e-9) * 1.05
        co["lo"], co["hi"], co["z"], co["tx"] = -lim, lim, 0.0, lim * 1.45
        xs = alt.Scale(domain=[-lim, lim * 1.45])
        base = alt.Chart(co).encode(y=alt.Y("변수:N", sort=co["변수"].tolist(), title=None,
                                             axis=alt.Axis(labelOverlap=False, labelPadding=10)))
        track = base.mark_bar(color="#f1f1f1", cornerRadius=4, height={"band": 0.6}).encode(
            x=alt.X("lo:Q", scale=xs, axis=None), x2="hi:Q")
        bars = base.mark_bar(cornerRadius=4, height={"band": 0.6}).encode(
            x=alt.X("z:Q", scale=xs), x2="coef:Q",
            color=alt.Color("sign:N", scale=alt.Scale(domain=["+", "−"], range=[PURPLE, RED]), legend=None),
            tooltip=["변수:N", alt.Tooltip("coef:Q", title="계수", format="+.3f")])
        zero = base.mark_tick(color=BODY_MID, thickness=1, size=34).encode(x=alt.X("z:Q", scale=xs))
        vals = base.mark_text(align="right").encode(x=alt.X("tx:Q", scale=xs), text=alt.Text("coef:Q", format="+.3f"))
        st.altair_chart(alt.layer(track, bars, zero, vals).properties(height=alt.Step(34)), width="stretch")
        st.caption("보라 = 늘면 목표값이 오름, 빨강 = 늘면 내림. "
                   + ("계수는 특성 1 표준편차당 변화다." if standardize else "계수는 특성 1단위당 변화라, 단위가 다른 변수끼리는 크기를 바로 비교하기 어렵다."))
    with right:
        wf('<h2 style="font-size:20px">실제값 vs 예측값</h2>')
        sc = pd.DataFrame({"실제값": r["actual"], "예측값": r["pred"]})
        discrete = num[target].nunique() <= 5
        if discrete:  # 0·1·2처럼 몇 값만 있으면 점이 겹치니 옆으로 살짝 흩뿌린다
            sc["x"] = sc["실제값"] + np.random.default_rng(SEED).uniform(-0.18, 0.18, len(sc))
        else:
            sc["x"] = sc["실제값"]
        lo, hi = float(min(sc["x"].min(), sc["예측값"].min())), float(max(sc["x"].max(), sc["예측값"].max()))
        dom = alt.Scale(domain=[lo, hi], nice=True, zero=False)
        pts = alt.Chart(sc).mark_circle(size=22, opacity=0.45, color=BLUE).encode(
            x=alt.X("x:Q", title="실제값", scale=dom), y=alt.Y("예측값:Q", scale=dom),
            tooltip=[alt.Tooltip("실제값:Q", format=".2f"), alt.Tooltip("예측값:Q", format=".2f")])
        diag = alt.Chart(pd.DataFrame({"a": [lo, hi]})).mark_line(strokeDash=[5, 4], color=GREY).encode(x=alt.X("a:Q", title="실제값"), y=alt.Y("a:Q", title="예측값"))
        st.altair_chart((diag + pts).properties(height=340), width="stretch")
        st.caption(f"시험용 {r['n_test']:,}명 중 {len(sc):,}명을 찍었다. 점선에 가까울수록 잘 맞춘 것이다.")

# ---------- 군집 ----------
else:
    sil = silhouettes(num, feats, normalize)
    labels = cluster(num, feats, normalize, k)
    cur = float(sil.loc[sil["k"] == k, "silhouette"].iloc[0])
    best = int(sil.loc[sil["silhouette"].idxmax(), "k"])
    wf('<div class="mcards">' + mcard("군집 수 k", countup(k, key="clu-k")) + mcard("실루엣 점수", countup(cur, 3, key="clu-sil"))
       + mcard("실루엣 최고 k", countup(best, key="clu-best")) + "</div>")

    left, right = st.columns(2, gap="large")
    with left:
        wf('<h2 style="font-size:20px">k에 따른 실루엣 점수</h2>')
        sil["chosen"] = sil["k"] == k
        base = alt.Chart(sil).encode(x=alt.X("k:O", title="k", axis=alt.Axis(labelAngle=0)),
                                     y=alt.Y("silhouette:Q", title="실루엣", scale=alt.Scale(zero=True)))
        st.altair_chart(
            (base.mark_line(color=BLUE, strokeWidth=2.5)
             + base.mark_circle(size=70, opacity=1).encode(
                 color=alt.condition(alt.datum.chosen, alt.value(RED), alt.value(BLUE)),
                 size=alt.condition(alt.datum.chosen, alt.value(200), alt.value(70)),
                 tooltip=["k:O", alt.Tooltip("silhouette:Q", title="실루엣", format=".3f")])).properties(height=320),
            width="stretch")
        st.caption("1에 가까울수록 군집이 또렷이 나뉜다. 0 근처면 경계가 흐릿하다.")
    with right:
        wf('<h2 style="font-size:20px">군집 산점도</h2>')
        a, b = st.columns(2)
        xcol = a.selectbox("가로축", feats, index=0, format_func=name, label_visibility="collapsed")
        ycol = b.selectbox("세로축", feats, index=1, format_func=name, label_visibility="collapsed")
        pts = num.loc[:, list(dict.fromkeys([xcol, ycol]))].copy()
        pts["군집"] = [f"군집 {v}" for v in labels]
        pts = pts.sample(min(SAMPLE, len(pts)), random_state=SEED)
        order = [f"군집 {i}" for i in range(1, k + 1)]
        st.altair_chart(
            alt.Chart(pts).mark_circle(size=26, opacity=0.7).encode(
                x=alt.X(f"{xcol}:Q", title=name(xcol), scale=alt.Scale(zero=False)),
                y=alt.Y(f"{ycol}:Q", title=name(ycol), scale=alt.Scale(zero=False)),
                color=alt.Color("군집:N", sort=order, scale=alt.Scale(domain=order, range=CLUSTER_COLORS[:k]),
                                legend=alt.Legend(orient="top", title=None)),
                tooltip=["군집:N", alt.Tooltip(f"{xcol}:Q", title=name(xcol)), alt.Tooltip(f"{ycol}:Q", title=name(ycol))],
            ).properties(height=300),
            width="stretch")
        st.caption(f"{len(pts):,}명을 골라 찍었다.")

    with st.container(key="sec-profile"):
        wf('<h2 style="font-size:20px;margin-top:8px">군집 프로필 — 군집마다 평균은?</h2>'
           '<p class="sub">보라색 열이 군집에 쓴 값이다. 참여도 높음 비율로 군집이 어떤 플레이어인지 읽어 보자.</p>')
        prof = num.assign(c=labels, high=(df["EngagementLevel"] == "High").to_numpy()).groupby("c")
        cols = [c for c in FEATURES if c != "Engagement"]
        rows = []
        for c, g in prof:
            rows.append(f'<tr><td><span class="dot" style="background:{CLUSTER_COLORS[c - 1]}"></span>군집 {c}</td>'
                        f'<td>{len(g):,}</td>' + "".join(f"<td>{g[f].mean():.2f}</td>" for f in cols)
                        + f'<td>{g["high"].mean() * 100:.1f}</td></tr>')
        head = "".join(f'<th class="{"used" if f in feats else ""}">{name(f)}</th>' for f in cols)
        wf(f'<div class="tw prof"><table><thead><tr><th>군집</th><th>플레이어 수</th>{head}<th>참여도 높음(%)</th></tr></thead>'
           f'<tbody>{"".join(rows)}</tbody></table></div>')

wf('<p class="foot">* 회귀는 학습용 80%로 모델을 만들고 시험용 20%로 평가했다. '
   '군집은 k-평균(k-means)이고, 실루엣 점수는 4,000명을 뽑아 계산했다. '
   '이 데이터는 변수끼리 거의 독립적인 합성 데이터일 가능성이 높아서, 군집 경계가 또렷하지 않을 수 있다.</p>')
