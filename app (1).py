"""
app.py
------
Streamlit web app for the Laptop Price Predictor.

Run:
    streamlit run app.py
"""

import streamlit as st
import pickle
import numpy as np

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Laptop Price Predictor",
    page_icon="💻",
    layout="wide",
)

# ─────────────────────────────────────────────
# Load artefacts (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open('pipe.pkl', 'rb') as f:
        pipe = pickle.load(f)
    with open('df.pkl', 'rb') as f:
        df = pickle.load(f)
    return pipe, df

pipe, df = load_artifacts()

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.title("💻 Laptop Price Predictor")
st.markdown(
    "Fill in the laptop specifications below and click **Predict Price** "
    "to get an estimated market price (in ₹)."
)
st.divider()

# ─────────────────────────────────────────────
# Input form — 3 columns layout
# ─────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🖥️ Basic Info")
    company = st.selectbox("Brand", sorted(df['Company'].unique()))
    laptop_type = st.selectbox("Type", sorted(df['TypeName'].unique()))
    ram = st.selectbox("RAM (GB)", [2, 4, 6, 8, 12, 16, 24, 32, 64])
    weight = st.number_input("Weight (kg)", min_value=0.5, max_value=5.0,
                              value=2.0, step=0.1)
    os = st.selectbox("Operating System", sorted(df['os'].unique()))

with col2:
    st.subheader("🖱️ Display")
    touchscreen = st.selectbox("Touchscreen", ["No", "Yes"])
    ips = st.selectbox("IPS Panel", ["No", "Yes"])
    screen_size = st.slider("Screen Size (inches)", 10.0, 18.0, 15.6, step=0.1)
    resolution = st.selectbox(
        "Screen Resolution",
        ['1920x1080', '1366x768', '1600x900',
         '3840x2160', '3200x1800', '2880x1800',
         '2560x1600', '2560x1440', '2304x1440']
    )

with col3:
    st.subheader("⚙️ Hardware")
    cpu = st.selectbox("CPU Brand", sorted(df['Cpu brand'].unique()))
    gpu = st.selectbox("GPU Brand", sorted(df['Gpu brand'].unique()))
    hdd = st.selectbox("HDD (GB)", [0, 128, 256, 512, 1024, 2048])
    ssd = st.selectbox("SSD (GB)", [0, 8, 128, 256, 512, 1024])

st.divider()

# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────
if st.button("🔍 Predict Price", use_container_width=True, type="primary"):

    # Encode binary features
    touch_val = 1 if touchscreen == "Yes" else 0
    ips_val   = 1 if ips == "Yes" else 0

    # Compute PPI
    x_res, y_res = map(int, resolution.split('x'))
    ppi = ((x_res ** 2 + y_res ** 2) ** 0.5) / screen_size

    # Build query dataframe (same column order as training)
    import pandas as pd
    query = pd.DataFrame([{
        'Company':    company,
        'TypeName':   laptop_type,
        'Ram':        ram,
        'Weight':     weight,
        'Touchscreen': touch_val,
        'Ips':        ips_val,
        'ppi':        round(ppi, 2),
        'Cpu brand':  cpu,
        'HDD':        hdd,
        'SSD':        ssd,
        'Gpu brand':  gpu,
        'os':         os,
    }])

    log_pred = pipe.predict(query)[0]
    price    = int(np.exp(log_pred))

    # ── Result card ──────────────────────────
    st.success("### 💰 Estimated Price")

    res_col1, res_col2, res_col3 = st.columns([1, 2, 1])
    with res_col2:
        st.metric(
            label="Predicted Market Price",
            value=f"₹ {price:,}",
            delta=None
        )
        st.caption(
            f"PPI: **{ppi:.1f}** | "
            f"Resolution: **{resolution}** | "
            f"Screen: **{screen_size}″**"
        )

    # ── Spec summary ─────────────────────────
    with st.expander("📋 Full Configuration Summary"):
        spec_df = pd.DataFrame({
            "Spec": ["Brand", "Type", "RAM", "Weight", "CPU", "GPU",
                     "HDD", "SSD", "Display", "IPS", "Touchscreen",
                     "Screen Size", "Resolution", "OS"],
            "Value": [company, laptop_type, f"{ram} GB", f"{weight} kg",
                      cpu, gpu, f"{hdd} GB", f"{ssd} GB",
                      f"{ppi:.1f} PPI", ips, touchscreen,
                      f"{screen_size}″", resolution, os]
        })
        st.table(spec_df.set_index("Spec"))

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.divider()
st.caption(
    "Model: Gradient Boosting Regressor · "
    "Data: [CampusX Laptop Dataset](https://github.com/campusx-official/laptop-price-predictor-regression-project) · "
    "Prices are indicative and in INR (₹)"
)
