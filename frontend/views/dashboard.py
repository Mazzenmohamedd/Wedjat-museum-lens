from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ui import banner, L

INDEX = Path(__file__).resolve().parents[2] / "index"
banner(5, '𓆣', 'How Well It Sees', 'دقة العين', 'Measured results of the models.', 'نتائج قياس الموديلات.')
for name, title, x, y in (
        ("comparison.csv", "Encoders (validation)", "encoder", ["recall@1 visitor", "auroc clean"]),
        ("threshold_val.csv", "Margin threshold", "photos", ["sure", "right when sure", "not in catalog, sure"])):
    if (INDEX / name).is_file():
        st.subheader(title)
        figure = px.bar(pd.read_csv(INDEX / name), x=x, y=y, barmode="group")
        figure.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F5E6C8")
        st.plotly_chart(figure, theme=None)
