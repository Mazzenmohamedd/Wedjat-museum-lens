from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ui import banner, L, card

INDEX = Path(__file__).resolve().parents[2] / "index"
banner(5, '𓆣', 'How Well It Sees', 'دقة العين', 'Measured results of the models.', 'نتائج قياس الموديلات.')
ENCODERS = {"clip": "CLIP", "siglip2": "SigLIP 2", "siglip": "SigLIP", "dinov2-base": "DINOv2",
            "siglip+dinov2-base": "SigLIP +<br>DINOv2", "dinov3-base": "DINOv3",
            "siglip+dinov3-base": "<b>SigLIP +<br>DINOv3 (ours)</b>"}
WAYS = {"no crop": L("Full photo", "الصورة كاملة"), "full + crop": L("Full photo + crop", "الصورة كاملة + القص")}


def show(figure):
    figure.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#F5E6C8")
    st.plotly_chart(figure, theme=None)


final = pd.read_csv(INDEX / "final_test.csv", index_col="photos").loc["visitor"]
st.subheader(L("Final test", "الاختبار النهائي"))
st.caption(L("The first answer on visitor-like photos of objects in the catalog. These are two separate questions.",
             "أول إجابة على صور تشبه صور الزوار لقطع موجودة في الكتالوج. هذان سؤالان منفصلان."))
exact, kind = st.columns(2)
with exact:
    card("𓂀", L("Exact object", "القطعة نفسها"), f'{final["same object@1"]:.1%}',
         L("It is this very object", "هي القطعة ذاتها بالضبط"))
with kind:
    card("𓆣", L("Type of object", "نوع القطعة"), f'{final["type@1"]:.1%}',
         L("It is the right type, such as a statue or a vessel", "النوع صحيح، مثل تمثال أو إناء"))

scores = pd.read_csv(INDEX / "cropper_val.csv").query("photos == 'visitor'")
scores = scores[scores.encoder.isin(ENCODERS) & scores.cropper.isin(WAYS)]
scores = scores.assign(encoder=scores.encoder.map(ENCODERS), cropper=scores.cropper.map(WAYS))
st.subheader(L("Encoders", "مقارنة الموديلات"))
st.caption(L("How often the exact object comes first. Visitor-like photos of the validation set.",
             "كم مرة تظهر القطعة نفسها أولًا، على صور تشبه صور الزوار من مجموعة التحقق."))
figure = px.bar(scores, x="recall@1", y="encoder", color="cropper", barmode="group", orientation="h", text_auto=".1%",
                category_orders={"encoder": list(ENCODERS.values())[::-1], "cropper": list(WAYS.values())},
                color_discrete_sequence=["#7D7463", "#D4AF37"], labels={"recall@1": "", "encoder": "", "cropper": ""})
figure.update_traces(textfont_color="#0F0D0A", textangle=0)
figure.update_layout(height=500, margin={"l": 115, "r": 10}, legend={"orientation": "h", "y": 1.1}, xaxis_visible=False)
show(figure)

st.subheader("Margin threshold")
show(px.bar(pd.read_csv(INDEX / "threshold_val.csv"), x="photos",
            y=["sure", "right when sure", "not in catalog, sure"], barmode="group"))
