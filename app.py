"""게임 행동 데이터 대시보드 (Streamlit) — 진입점."""
import streamlit as st

from common import CSS, ROOT

st.set_page_config(page_title="게임 행동 데이터 대시보드", layout="wide")
st.html(CSS)
# React Bits 효과(TargetCursor, CountUp)를 순수 JS로 옮긴 것. 한 번만 설치된다.
st.html(f"<script>{(ROOT / 'static' / 'effects.js').read_text(encoding='utf-8')}</script>", unsafe_allow_javascript=True)

st.navigation([
    st.Page("views/overview.py", title="상관관계 대시보드", default=True),
    st.Page("views/analysis.py", title="회귀·군집 분석"),
]).run()
