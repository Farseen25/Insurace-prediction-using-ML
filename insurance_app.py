import time

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Insurance Cost Predictor", page_icon="🛡️", layout="wide")

model = joblib.load("insurance_model.pkl")
scaler = joblib.load("insurance_scaler.pkl")
columns = joblib.load("insurance_columns.pkl")

st.markdown("""
<style>
.stApp {background: linear-gradient(160deg, #0b1426 60%, #0d2b33);}
[data-testid="stHeader"] {background: transparent;}
.stApp h1, .stApp h3, .stApp label, .stApp label p {color: #ffffff;}
[class*="st-key-panel"] {background: #16223b; border: 1px solid #2b3b60; border-radius: 16px;}
.stButton button {width: 100%; background: #2ee59d; border: 0; border-radius: 10px; padding: .7rem;}
.stApp .stButton button p {color: #0b1426; font-weight: 700;}
.card {text-align: center; color: #ffffff; padding: 1rem;}
.big {font-size: 3.4rem; font-weight: 700; color: #2ee59d;}
.row {display: flex; justify-content: space-between; padding: .7rem 0; border-top: 1px solid #2b3b60;}
.loader {position: fixed; inset: 0; z-index: 999999; background: rgba(11,20,38,.96);
    display: flex; flex-direction: column; align-items: center; justify-content: center; color: #ffffff;}
.loader svg {width: 140px;}
.fill {animation: fill 2s ease-in-out forwards;}
@keyframes fill {from {transform: translateY(100%);} to {transform: translateY(0);}}
</style>
""", unsafe_allow_html=True)

SHIELD = "M50 4 L92 20 V52 C92 82 72 100 50 112 C28 100 8 82 8 52 V20 Z"
LOADER = (f'<div class="loader"><svg viewBox="0 0 100 116"><clipPath id="s"><path d="{SHIELD}"/></clipPath>'
          '<g clip-path="url(#s)"><rect class="fill" width="100" height="116" fill="#2ee59d"/></g>'
          f'<path d="{SHIELD}" fill="none" stroke="#2ee59d" stroke-width="4"/></svg>'
          '<p>Calculating your estimate…</p></div>')


def predict(age, sex, bmi, children, smoker, region):
    bmi = int(bmi)  # the notebook converts BMI to a whole number
    row = pd.DataFrame([{"age": age, "bmi": bmi, "children": children}])
    row[["age", "bmi", "children"]] = scaler.transform(row[["age", "bmi", "children"]])
    row["is_female"] = int(sex == "Female")
    row["is_smoker"] = int(smoker == "Yes")
    row["region_southeast"] = int(region == "southeast")
    row["bmi_category_obese"] = int(bmi > 29.9)
    return max(float(model.predict(row[columns])[0]), 0)  # a cost cannot be negative


st.title("🛡️ Insurance Cost Predictor")
left, right = st.columns([3, 2], gap="large")

with left, st.container(border=True, key="panel_inputs"):
    st.subheader("Your details")
    a, b = st.columns(2)
    age = a.slider("Age", 18, 64, 35)
    bmi = b.slider("BMI", 15.0, 54.0, 28.0, 0.1)
    children = a.slider("Children", 0, 5, 1)
    sex = b.radio("Sex", ["Male", "Female"], horizontal=True)
    smoker = a.radio("Smoker", ["No", "Yes"], horizontal=True)
    region = b.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"],
                         format_func=str.title)
    clicked = st.button("Calculate estimate")

with right, st.container(border=True, key="panel_result"):
    if clicked:
        loader = st.empty()
        loader.markdown(LOADER, unsafe_allow_html=True)
        time.sleep(2.2)
        loader.empty()
        cost = predict(age, sex, bmi, children, smoker, region)
        no = predict(age, sex, bmi, children, "No", region)
        yes = predict(age, sex, bmi, children, "Yes", region)
        st.markdown(f'<div class="card">Estimated charges<div class="big">${cost:,.0f}</div>'
                    f'<div class="row"><span>As a non-smoker</span><b>${no:,.0f}</b></div>'
                    f'<div class="row"><span>As a smoker</span><b>${yes:,.0f}</b></div></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="card">Estimated charges<div class="big">$ —</div>'
                    'Enter your details and press Calculate.</div>', unsafe_allow_html=True)