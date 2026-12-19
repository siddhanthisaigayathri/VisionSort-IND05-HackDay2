import streamlit as st
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
import pandas as pd
import time

st.set_page_config(page_title="VisionSort | IND05", page_icon="🏭", layout="wide")

st.title("🏭 VisionSort — AI-Assisted Visual Defect Sorting")
st.caption("DECODEP HACKDAY 2.0 • IND05 • SOFTWARE SIMULATION — NOT FOR INDUSTRIAL SAFETY OR PRODUCTION USE")

st.info("This prototype demonstrates image-based surface inspection and conveyor sorting using synthetic/sample images. It uses transparent computer-vision anomaly features; it is a hackathon proof-of-concept, not a validated industrial inspection model.")

def pil_to_bgr(img):
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)

def inspect_image(pil_img, sensitivity=1.0):
    """Explainable baseline: compare local texture/edge activity against a clean-part reference mask."""
    bgr = pil_to_bgr(pil_img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Focus on central component; background is intentionally excluded.
    h, w = gray.shape
    roi = gray[int(h*0.18):int(h*0.84), int(w*0.18):int(w*0.82)]
    blur = cv2.GaussianBlur(roi, (5,5), 0)
    highpass = cv2.absdiff(roi, blur)
    edges = cv2.Canny(roi, 45, 120)
    texture_score = float(np.mean(highpass))
    edge_density = float(np.count_nonzero(edges) / edges.size)
    # Score normalized for this controlled synthetic demonstration.
    score = min(100.0, (texture_score * 2.2 + edge_density * 210) * sensitivity)
    threshold = 22.0
    label = "DEFECTIVE" if score >= threshold else "GOOD"
    # Highlight high-frequency regions for visual explanation.
    heat = cv2.applyColorMap(cv2.normalize(highpass, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(bgr[int(h*0.18):int(h*0.84), int(w*0.18):int(w*0.82)], 0.68, heat, 0.32, 0)
    return label, score, texture_score, edge_density, overlay

def open_sample(path):
    return Image.open(path).convert("RGB")

with st.sidebar:
    st.header("Inspection settings")
    sensitivity = st.slider("Detection sensitivity", 0.5, 2.0, 1.0, 0.1)
    st.write("Decision threshold: 22.0 (demo scale)")
    st.markdown("---")
    st.markdown("**Demo samples**")
    sample_dir = Path(__file__).parent / "samples"
    sample_names = {
        "Good component": "sample_good.png",
        "Surface scratch": "sample_scratch.png",
        "Crack-like mark": "sample_crack.png",
        "Dent-like mark": "sample_dent.png",
    }
    chosen = st.selectbox("Load a sample", list(sample_names.keys()))
    use_sample = st.button("Load selected sample", use_container_width=True)

if "current_image" not in st.session_state:
    st.session_state.current_image = open_sample(sample_dir / "sample_scratch.png")
if use_sample:
    st.session_state.current_image = open_sample(sample_dir / sample_names[chosen])

uploaded = st.file_uploader("Or upload a component image", type=["png","jpg","jpeg"])
if uploaded:
    st.session_state.current_image = Image.open(uploaded).convert("RGB")

img = st.session_state.current_image
left, right = st.columns([1,1])
with left:
    st.subheader("Incoming component")
    st.image(img, use_container_width=True)
    inspect = st.button("🔍 Inspect component", type="primary", use_container_width=True)

if inspect or "last_result" not in st.session_state:
    st.session_state.last_result = inspect_image(img, sensitivity)

label, score, texture_score, edge_density, overlay = st.session_state.last_result
with right:
    st.subheader("Inspection result")
    if label == "DEFECTIVE":
        st.error(f"⛔ {label} — route to REJECT bin")
    else:
        st.success(f"✅ {label} — route to ACCEPT bin")
    st.metric("Anomaly score", f"{score:.1f} / 100")
    st.progress(min(score/100, 1.0))
    st.write(f"Texture activity: **{texture_score:.2f}**")
    st.write(f"Edge density: **{edge_density*100:.2f}%**")
    st.caption("The highlighted region visualizes high-frequency image activity; it is an explanation aid, not a pixel-accurate defect mask.")
    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Inspection heatmap overlay", use_container_width=True)

st.markdown("---")
st.header("🚚 Conveyor sorting simulation")
st.write("Run the supplied synthetic batch to demonstrate automated accept/reject routing.")
if st.button("▶ Run 4-part batch", use_container_width=False):
    rows = []
    progress = st.progress(0)
    status = st.empty()
    for i, (part, filename) in enumerate(sample_names.items()):
        sample = open_sample(sample_dir / filename)
        pred, sc, tex, edge, _ = inspect_image(sample, sensitivity)
        status.write(f"Inspecting part {i+1}/4: {part} → {pred}")
        rows.append({"Part": part, "Predicted class": pred, "Anomaly score": round(sc,1),
                     "Conveyor action": "REJECT" if pred=="DEFECTIVE" else "ACCEPT"})
        progress.progress((i+1)/4)
        time.sleep(0.25)
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Parts inspected", len(df))
    c2.metric("Accepted", int((df["Conveyor action"]=="ACCEPT").sum()))
    c3.metric("Rejected", int((df["Conveyor action"]=="REJECT").sum()))
    st.download_button("Download batch report (CSV)", df.to_csv(index=False), "visionsort_batch_report.csv", "text/csv")

with st.expander("Technical approach, assumptions & limitations"):
    st.markdown("""
    - **Input:** one image of a component, preferably centered and captured under consistent lighting.
    - **Pre-processing:** grayscale conversion, Gaussian blur and region-of-interest cropping.
    - **Features:** local high-frequency texture activity and Canny edge density.
    - **Decision:** a configurable demo threshold maps the anomaly score to GOOD / DEFECTIVE.
    - **Sorting:** simulated routing to ACCEPT or REJECT; no physical actuator is controlled.
    - **Limitations:** the score is not a trained deep-learning classifier and is sensitive to lighting, camera angle, part type and background. A production system needs labeled data, model training, calibration, validation across defect types, and PLC/edge integration.
    """)
st.caption("Project ID: IND05 | Team details and final evaluation metrics should be updated by the participant before submission.")
