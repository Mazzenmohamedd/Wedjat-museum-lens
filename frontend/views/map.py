import pandas as pd
import plotly.express as px
import streamlit as st

import api
from ui import banner, L

banner(2, '𓇼', 'Map of Treasures', 'خريطة الكنوز', 'Similar pieces shine close together.', 'القطع المتشابهة تتجاور.')
try:
    points = pd.DataFrame(api.get("/map"))
    color = st.segmented_control(L("Color by", "لوّن حسب"), ["period", "material", "type"], default="period") or "period"
    figure = px.scatter(points, x="x", y="y", color=color, hover_name="title", hover_data=["object_id"],
                        render_mode="webgl", height=650)
    scan = st.session_state.get("scan")
    if scan:
        here = scan["result"]["map_point"]
        figure.add_scattergl(x=[here["x"]], y=[here["y"]], mode="markers", name=L("Your photo", "صورتك"),
                             marker={"size": 24, "symbol": "star", "color": "#FFFFFF", "line": {"width": 2, "color": "#000000"}})
    figure.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F5E6C8")
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    st.plotly_chart(figure, theme=None)
    st.caption(L("Near means similar. The axes have no meaning.", "القرب يعني التشابه، والمحاور بلا معنى."))
except api.ApiError as error:
    st.error(str(error))
