import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch
from torchvision import transforms

from src.architectures import CustomArabicCNN, get_transfer_model
from src.segmentation import segment_digits_from_image

# ========================
# 1. Page Configuration
# ========================
st.set_page_config(
    page_title="Arabic-Indic AI Number Recognition",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========================
# 2. Animated Cyberpunk / Glassmorphism CSS
# ========================
st.markdown(
    """
    <style>
    /* Animated Deep Space Gradient Background */
    @keyframes bgMove {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 18px rgba(56, 189, 248, 0.25), 0 12px 35px rgba(0, 0, 0, 0.55); }
        50% { box-shadow: 0 0 32px rgba(52, 211, 153, 0.4), 0 12px 40px rgba(0, 0, 0, 0.65); }
    }
    @keyframes floatY {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-4px); }
    }
    @keyframes shimmerText {
        0% { background-position: 0% 50%; }
        100% { background-position: 200% 50%; }
    }

    .stApp {
        background: linear-gradient(-45deg, #050814, #0b132b, #0f172a, #091e2c);
        background-size: 400% 400%;
        animation: bgMove 16s ease infinite;
        color: #f1f5f9 !important;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }

    /* Hide default Streamlit chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(5, 8, 20, 0.7);
        backdrop-filter: blur(12px);
    }

    /* Force High-Contrast Readable Labels Everywhere */
    p, span, label, div, h1, h2, h3, h4 {
        color: #f1f5f9;
    }
    [data-testid="stWidgetLabel"] p,
    .stRadio label p,
    .stSlider label p {
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1224 0%, #060a14 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.22);
    }

    /* Animated Hero Card */
    .hero-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(14, 116, 144, 0.35) 55%, rgba(16, 185, 129, 0.18) 100%);
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-radius: 20px;
        padding: 30px 36px;
        margin-bottom: 24px;
        animation: pulseGlow 5s ease-in-out infinite;
    }
    .hero-badge {
        display: inline-block;
        padding: 5px 14px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.55);
        color: #7dd3fc !important;
        font-size: 11.5px;
        font-weight: 800;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .hero-title {
        font-size: 36px;
        font-weight: 900;
        margin: 0 0 10px 0;
        background: linear-gradient(90deg, #f8fafc, #38bdf8, #34d399, #a78bfa, #f8fafc);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shimmerText 6s linear infinite;
    }
    .hero-subtitle {
        color: #cbd5e1 !important;
        font-size: 15.5px;
        margin: 0 0 18px 0;
        line-height: 1.65;
    }
    .digits-strip {
        display: inline-block;
        padding: 10px 22px;
        border-radius: 12px;
        background: rgba(6, 11, 22, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #38bdf8 !important;
        font-size: 24px;
        letter-spacing: 10px;
        font-weight: 700;
        direction: ltr;
        unicode-bidi: bidi-override;
        animation: floatY 3.5s ease-in-out infinite;
    }

    /* Interactive Hover Glass Cards */
    .glass-card {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 26px rgba(0, 0, 0, 0.35);
        transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
        margin-bottom: 16px;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        border-color: rgba(56, 189, 248, 0.65);
        box-shadow: 0 14px 32px rgba(56, 189, 248, 0.18);
    }

    /* Neon Result Banner */
    .result-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(14, 165, 233, 0.18) 100%);
        border: 1.5px solid rgba(52, 211, 153, 0.55);
        border-radius: 18px;
        padding: 24px 26px;
        text-align: center;
        margin: 14px 0 20px 0;
        transition: transform 0.25s ease;
    }
    .result-banner:hover {
        transform: scale(1.015);
    }
    .result-label {
        color: #94a3b8 !important;
        font-size: 12.5px;
        text-transform: uppercase;
        letter-spacing: 1.6px;
        font-weight: 800;
    }
    .result-arabic {
        font-size: 56px;
        font-weight: 900;
        color: #34d399 !important;
        letter-spacing: 8px;
        margin: 8px 0;
        text-shadow: 0 0 22px rgba(52, 211, 153, 0.45);
    }
    .result-western {
        font-size: 20px;
        color: #f8fafc !important;
        font-weight: 700;
        letter-spacing: 3px;
    }

    /* Stat Mini Cards */
    .stat-box {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 15px 16px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .stat-box:hover {
        transform: translateY(-3px);
        border-color: rgba(52, 211, 153, 0.6);
    }
    .stat-title {
        color: #94a3b8 !important;
        font-size: 11.5px;
        text-transform: uppercase;
        letter-spacing: 1.1px;
        font-weight: 700;
    }
    .stat-value {
        color: #38bdf8 !important;
        font-size: 24px;
        font-weight: 900;
        margin-top: 4px;
    }

    /* Fix Tabs Visibility (Active & Inactive) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(15, 23, 42, 0.85);
        padding: 8px;
        border-radius: 14px;
        border: 1px solid rgba(56, 189, 248, 0.22);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        background: rgba(30, 41, 59, 0.65);
        color: #cbd5e1 !important;
        font-weight: 700;
        padding: 10px 20px;
        transition: all 0.25s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(56, 189, 248, 0.18);
        color: #ffffff !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0284c7, #10b981) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.4);
    }

    /* Fix File Uploader White Box -> Dark Neon Dropzone */
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(15, 23, 42, 0.88) !important;
        border: 2px dashed rgba(56, 189, 248, 0.55) !important;
        border-radius: 16px !important;
        padding: 22px !important;
        transition: border-color 0.25s ease, background 0.25s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #34d399 !important;
        background: rgba(15, 23, 42, 0.98) !important;
    }
    [data-testid="stFileUploaderDropzone"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background: linear-gradient(90deg, #0284c7, #0d9488) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        padding: 6px 16px !important;
    }

    /* Confidence Bar for Segmented Digits */
    .conf-track {
        width: 100%;
        height: 7px;
        background: rgba(148, 163, 184, 0.2);
        border-radius: 999px;
        overflow: hidden;
        margin-top: 6px;
    }
    .conf-fill {
        height: 100%;
        background: linear-gradient(90deg, #38bdf8, #34d399);
        border-radius: 999px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ========================
# 3. Constants & Models
# ========================
ARABIC_DIGITS = ["٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩"]
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "report"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def load_models():
    custom_model = CustomArabicCNN(num_classes=10).to(DEVICE)
    custom_model.load_state_dict(
        torch.load(MODELS_DIR / "custom_cnn_best.pth", map_location=DEVICE, weights_only=True)
    )
    custom_model.eval()

    resnet_model = get_transfer_model(num_classes=10, pretrained=False).to(DEVICE)
    resnet_model.load_state_dict(
        torch.load(MODELS_DIR / "resnet18_best.pth", map_location=DEVICE, weights_only=True)
    )
    resnet_model.eval()
    return custom_model, resnet_model


resnet_transform = transforms.Compose([
    transforms.Resize((64, 64), antialias=True),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict_digits(crops, model, model_type: str):
    preds, confs = [], []
    start_t = time.perf_counter()
    with torch.no_grad():
        for crop in crops:
            tensor = torch.tensor(crop, dtype=torch.float32).unsqueeze(0) / 255.0
            if model_type == "ResNet18":
                inp = resnet_transform(tensor.repeat(3, 1, 1)).unsqueeze(0).to(DEVICE)
            else:
                inp = tensor.unsqueeze(0).to(DEVICE)

            logits = model(inp)
            probs = torch.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
            preds.append(int(pred.item()))
            confs.append(float(conf.item()) * 100.0)

    elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    return preds, confs, elapsed_ms


custom_model, resnet_model = load_models()

# ========================
# 4. Sidebar Controls
# ========================
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.caption("Configure inference model & OpenCV segmentation parameters.")

    inference_mode = st.radio(
        "🧠 Live Inference Mode",
        (
            "Compare Both Models (Side-by-Side)",
            "CustomArabicCNN (Scratch)",
            "ResNet18 (Transfer Learning)",
        ),
    )

    st.divider()
    st.markdown("### ✂️ OpenCV Segmentation")
    min_area = st.slider("Min Contour Area (Noise Filter)", 20, 400, 50, step=10)
    pad_ratio = st.slider("Digit Padding Ratio", 0.10, 0.60, 0.25, step=0.05)

    st.divider()
    st.markdown("### 📈 Verified Test Metrics")
    st.markdown(
        """
        <div class="stat-box" style="margin-bottom:12px;">
            <div class="stat-title">CustomArabicCNN</div>
            <div class="stat-value">99.31%</div>
            <div style="color:#94a3b8; font-size:12px;">1.69 MB • 437K Params</div>
        </div>
        <div class="stat-box">
            <div class="stat-title">ResNet18 (Transfer)</div>
            <div class="stat-value" style="color:#34d399 !important;">99.41%</div>
            <div style="color:#94a3b8; font-size:12px;">42.73 MB • 11.18M Params</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Compute Engine: `{str(DEVICE).upper()}`")

# ========================
# 5. Animated Hero Banner
# ========================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">⚡ Computer Vision • Dual Deep Learning Pipeline</div>
        <div class="hero-title">Arabic-Indic Handwritten Number Recognition</div>
        <p class="hero-subtitle">
            Real-time multi-digit recognition powered by <b>OpenCV Contour Segmentation</b>
            and two PyTorch models: lightweight <b>CustomArabicCNN</b> vs. fine-tuned <b>ResNet18</b>.
        </p>
        <div class="digits-strip">٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ========================
# 6. Main Tabs
# ========================
tab_live, tab_bench, tab_arch = st.tabs(
    ["🔍 Live Recognition", "📊 Model Benchmarks & Report", "🧬 Pipeline & Architecture"]
)

# ---------- TAB 1: LIVE RECOGNITION ----------
with tab_live:
    input_source = st.radio(
        "Choose Input Source:",
        ("📁 Upload Handwritten Image", "✏️ Draw on Canvas", "📷 Live Camera Capture"),
        horizontal=True,
    )

    image_bgr = None
    if input_source == "📁 Upload Handwritten Image":
        uploaded_file = st.file_uploader(
            "Upload a handwritten multi-digit number image (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    elif input_source == "✏️ Draw on Canvas":
        st.caption("✍️ Draw one or multiple Arabic-Indic digits (٠–٩) from left to right on the board below:")
        stroke_width = st.slider("Pen Thickness", 6, 24, 12, step=2)

        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=stroke_width,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=240,
            width=760,
            drawing_mode="freedraw",
            return_image_data=True,
            key="arabic_digit_canvas",
        )

        if canvas_result.image_data is not None:
            canvas_bgr = cv2.cvtColor(
                canvas_result.image_data.astype(np.uint8), cv2.COLOR_RGBA2BGR
            )
            if np.min(canvas_bgr) < 245:
                image_bgr = canvas_bgr

    else:
        cam_file = st.camera_input("Capture a clear photo of handwritten Arabic-Indic digits")
        if cam_file is not None:
            file_bytes = np.asarray(bytearray(cam_file.read()), dtype=np.uint8)
            image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        st.markdown(
            """
            <div class="glass-card" style="text-align:center; border-color: rgba(56, 189, 248, 0.35);">
                <h4 style="margin:0 0 6px 0; color:#38bdf8 !important;">🚀 Ready for Real-Time Inference</h4>
                <p style="margin:0; color:#cbd5e1 !important;">
                    Upload a handwritten number photo, draw digits on the canvas, or switch to Camera to run live predictions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        annotated_bgr, digit_crops, boxes = segment_digits_from_image(
            image_bgr, min_area=min_area, pad_ratio=pad_ratio
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 🖼️ Original Input")
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        with c2:
            st.markdown(f"#### 🎯 OpenCV Detection ({len(digit_crops)} Digits Found)")
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

        if len(digit_crops) == 0:
            st.warning("⚠️ No digits detected. Try lowering **Min Contour Area** in the sidebar or drawing/uploading clearer digits.")
        else:
            st.divider()

            def render_model_result(title_label, model_obj, m_key):
                preds, confs, elapsed_ms = predict_digits(digit_crops, model_obj, m_key)
                western_num = "".join(str(d) for d in preds)
                arabic_num = "".join(ARABIC_DIGITS[d] for d in preds)
                avg_conf = float(np.mean(confs))

                st.markdown(
                    f"""
                    <div class="result-banner">
                        <div class="result-label">{title_label}</div>
                        <div class="result-arabic">{arabic_num}</div>
                        <div class="result-western">Western Digits: {western_num}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                m1.markdown(
                    f'<div class="stat-box"><div class="stat-title">Digits</div><div class="stat-value">{len(preds)}</div></div>',
                    unsafe_allow_html=True,
                )
                m2.markdown(
                    f'<div class="stat-box"><div class="stat-title">Avg Confidence</div><div class="stat-value" style="color:#34d399 !important;">{avg_conf:.2f}%</div></div>',
                    unsafe_allow_html=True,
                )
                m3.markdown(
                    f'<div class="stat-box"><div class="stat-title">Latency</div><div class="stat-value" style="color:#fbbf24 !important;">{elapsed_ms:.1f} ms</div></div>',
                    unsafe_allow_html=True,
                )
                return preds, confs

            if inference_mode == "Compare Both Models (Side-by-Side)":
                col_a, col_b = st.columns(2)
                with col_a:
                    preds_c, confs_c = render_model_result("CustomArabicCNN (Scratch)", custom_model, "CustomCNN")
                with col_b:
                    preds_r, confs_r = render_model_result("ResNet18 (Transfer Learning)", resnet_model, "ResNet18")
                active_preds, active_confs = preds_r, confs_r
            elif inference_mode == "CustomArabicCNN (Scratch)":
                active_preds, active_confs = render_model_result("CustomArabicCNN (Scratch)", custom_model, "CustomCNN")
            else:
                active_preds, active_confs = render_model_result("ResNet18 (Transfer Learning)", resnet_model, "ResNet18")

            st.markdown("#### ✂️ Segmented 28×28 Digit Crops & Confidence")
            crop_cols = st.columns(min(len(digit_crops), 8))
            for idx, (crop, d, c) in enumerate(zip(digit_crops, active_preds, active_confs)):
                with crop_cols[idx % len(crop_cols)]:
                    st.image(crop, use_container_width=True)
                    st.markdown(
                        f"""
                        <div class="glass-card" style="padding:10px; text-align:center;">
                            <div style="font-size:15px; font-weight:800;">#{idx+1}: {ARABIC_DIGITS[d]} ({d})</div>
                            <div style="color:#34d399 !important; font-size:13px; font-weight:700;">{c:.1f}%</div>
                            <div class="conf-track"><div class="conf-fill" style="width:{c:.1f}%;"></div></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

# ---------- TAB 2: BENCHMARKS & REPORT (INTERACTIVE MODEL SELECTOR) ----------
with tab_bench:
    st.markdown("### 🏆 Interactive Model Benchmarks & Evaluation Report")

    bench_view = st.radio(
        "Select Model to Inspect:",
        (
            "⚖️ Compare Both Models",
            "🔵 CustomArabicCNN (Scratch)",
            "🟢 ResNet18 (Transfer Learning)",
        ),
        horizontal=True,
    )

    csv_path = REPORT_DIR / "model_comparison_metrics.csv"
    df_metrics = pd.read_csv(csv_path) if csv_path.exists() else None

    if bench_view == "⚖️ Compare Both Models":
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown('<div class="stat-box"><div class="stat-title">Best Test Accuracy</div><div class="stat-value" style="color:#34d399 !important;">99.41%</div><div style="color:#94a3b8;font-size:12px;">ResNet18 (+0.10%)</div></div>', unsafe_allow_html=True)
        k2.markdown('<div class="stat-box"><div class="stat-title">Lightest Model</div><div class="stat-value">1.69 MB</div><div style="color:#94a3b8;font-size:12px;">CustomCNN (25× smaller)</div></div>', unsafe_allow_html=True)
        k3.markdown('<div class="stat-box"><div class="stat-title">Fastest Inference</div><div class="stat-value" style="color:#fbbf24 !important;">1.74 ms</div><div style="color:#94a3b8;font-size:12px;">CustomCNN (~8× faster)</div></div>', unsafe_allow_html=True)
        k4.markdown('<div class="stat-box"><div class="stat-title">Unseen Test Set</div><div class="stat-value" style="color:#a78bfa !important;">10,095</div><div style="color:#94a3b8;font-size:12px;">MADBase + Custom</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if df_metrics is not None:
            st.dataframe(df_metrics, use_container_width=True, hide_index=True)

        for title, fname in [
            ("Confusion Matrices Comparison (Counts & Normalized %)", "confusion_matrices_comparison.png"),
            ("Efficiency Trade-off & Error Analysis", "error_analysis_and_tradeoff.png"),
        ]:
            p = REPORT_DIR / fname
            if p.exists():
                with st.expander(f"🖼️ {title}", expanded=True):
                    st.image(str(p), use_container_width=True)

    elif bench_view == "🔵 CustomArabicCNN (Scratch)":
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown('<div class="stat-box"><div class="stat-title">Test Accuracy</div><div class="stat-value">99.31%</div></div>', unsafe_allow_html=True)
        c2.markdown('<div class="stat-box"><div class="stat-title">Macro F1-Score</div><div class="stat-value">99.31%</div></div>', unsafe_allow_html=True)
        c3.markdown('<div class="stat-box"><div class="stat-title">Parameters</div><div class="stat-value" style="color:#a78bfa !important;">437,738</div></div>', unsafe_allow_html=True)
        c4.markdown('<div class="stat-box"><div class="stat-title">Size / Speed</div><div class="stat-value" style="color:#fbbf24 !important;">1.69 MB</div></div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="glass-card" style="margin-top:16px;">
                <h4 style="color:#38bdf8 !important; margin-top:0;">🔵 CustomArabicCNN Highlights</h4>
                <p style="margin:0; color:#cbd5e1 !important;">
                    Trained from scratch on 28×28 grayscale digits. Achieves <b>99.31%</b> unseen test accuracy while being
                    <b>25× lighter</b> and <b>~8× faster</b> than ResNet18 — making it the best choice for mobile & edge devices.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p = REPORT_DIR / "custom_cnn_training_curves.png"
        if p.exists():
            st.image(str(p), caption="CustomArabicCNN — Training & Validation Loss / Accuracy Curves", use_container_width=True)

    else:
        r1, r2, r3, r4 = st.columns(4)
        r1.markdown('<div class="stat-box"><div class="stat-title">Test Accuracy</div><div class="stat-value" style="color:#34d399 !important;">99.41%</div></div>', unsafe_allow_html=True)
        r2.markdown('<div class="stat-box"><div class="stat-title">Macro F1-Score</div><div class="stat-value" style="color:#34d399 !important;">99.41%</div></div>', unsafe_allow_html=True)
        r3.markdown('<div class="stat-box"><div class="stat-title">Parameters</div><div class="stat-value" style="color:#a78bfa !important;">11.18M</div></div>', unsafe_allow_html=True)
        r4.markdown('<div class="stat-box"><div class="stat-title">Size / Speed</div><div class="stat-value" style="color:#fbbf24 !important;">42.73 MB</div></div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="glass-card" style="margin-top:16px;">
                <h4 style="color:#34d399 !important; margin-top:0;">🟢 ResNet18 (Transfer Learning) Highlights</h4>
                <p style="margin:0; color:#cbd5e1 !important;">
                    Pre-trained on ImageNet and fine-tuned on 64×64 RGB-replicated Arabic-Indic digits. Reached <b>99.77%</b> validation accuracy
                    and <b>99.41%</b> test accuracy with strong generalization on ambiguous handwriting styles.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p = REPORT_DIR / "resnet18_training_curves.png"
        if p.exists():
            st.image(str(p), caption="ResNet18 — Training & Validation Loss / Accuracy Curves", use_container_width=True)

# ---------- TAB 3: PIPELINE & ARCHITECTURE ----------
with tab_arch:
    st.markdown("### 🔄 End-to-End Recognition Pipeline")
    p1, p2, p3, p4 = st.columns(4)
    steps = [
        ("1. Preprocessing", "Grayscale conversion, Gaussian denoising, and Otsu inverse binarization (white ink on black background)."),
        ("2. Segmentation", "OpenCV contour detection (cv2.findContours), noise filtering, left-to-right sorting, and 28×28 aspect-preserving padding."),
        ("3. Classification", "Dual PyTorch inference via CustomArabicCNN (1.69 MB) or ResNet18 (42.73 MB) with Softmax confidence scores."),
        ("4. Assembly", "Sequential reconstruction into complete Arabic-Indic (٠–٩) and Western (0–9) multi-digit numbers."),
    ]
    for col, (st_title, st_desc) in zip([p1, p2, p3, p4], steps):
        with col:
            st.markdown(
                f"""
                <div class="glass-card" style="min-height:195px;">
                    <h4 style="color:#38bdf8 !important; margin-top:0;">{st_title}</h4>
                    <p style="color:#cbd5e1 !important; font-size:13.5px; line-height:1.6;">{st_desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )