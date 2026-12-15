"""게임 행동 데이터 대시보드 (Streamlit) — 진입점."""
import streamlit as st

from common import CSS

st.set_page_config(page_title="게임 행동 데이터 대시보드", layout="wide")
st.html(CSS)

st.navigation([
    st.Page("views/overview.py", title="상관관계 대시보드", default=True),
    st.Page("views/analysis.py", title="회귀·군집 분석"),
]).run()
