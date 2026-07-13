"""Streamlit app for ship image simulation.

Provides interactive controls for all simulation parameters and
visualizes each pipeline step in order.

Usage:
    uv run streamlit run app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import numpy as np

from ship_sim.config import SimulationParams
from ship_sim.pipeline import ShipSimPipeline


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="舰船图像仿真系统",
    page_icon=":ship:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title(":ship: 舰船图像仿真系统")
st.markdown(
    "基于实验室舰船模型照片，仿真生成不同距离、视角、速度条件下的海面背景图像。"
    "调节左侧参数后点击 **生成仿真图像** 查看分步骤结果。"
)

# ---------------------------------------------------------------------------
# Sidebar: Parameters
# ---------------------------------------------------------------------------
st.sidebar.header("仿真参数")

# --- Ship parameters ---
st.sidebar.subheader(":ship: 舰船参数")
azimuth = st.sidebar.slider(
    "观测方位角 (°)", 0, 360, 90, 5,
    help="传感器相对舰船的水平角度。0° = 船头，90° = 右舷，180° = 船尾。"
)
distance = st.sidebar.slider(
    "观测距离 (km)", 0.5, 20.0, 5.0, 0.5,
    help="传感器到舰船的距离。距离越大，目标越小、大气衰减越强。"
)
ship_speed = st.sidebar.slider(
    "舰船速度 (kn)", 0, 30, 10, 1,
    help="舰船航行速度。速度越大，运动模糊越明显。"
)

# Manual source image selector
source_options = {"自动(根据方位角)": None}
for a in range(0, 181, 10):
    label = f"{a}°"
    if a == 0:
        label += " (船头)"
    elif a == 90:
        label += " (右舷)"
    elif a == 180:
        label += " (船尾)"
    source_options[label] = a

manual_angle_label = st.sidebar.selectbox(
    "实验室照片来源",
    options=list(source_options.keys()),
    index=0,
    help="默认根据方位角自动选择。可手动指定某张实验室照片。",
)
manual_angle_deg = source_options[manual_angle_label]

# --- Atmospheric parameters ---
st.sidebar.subheader(":sun_behind_rain_cloud: 大气参数")
visibility = st.sidebar.slider(
    "大气能见度 (km)", 1.0, 50.0, 15.0, 1.0,
    help="气象能见度距离。能见度越低，大气衰减越强。"
)
cn2 = st.sidebar.select_slider(
    "湍流强度 C_n² (m⁻²/³)",
    options=[1e-15, 5e-15, 1e-14, 5e-14, 1e-13, 5e-13, 1e-12, 5e-12],
    value=5e-14,
    help="折射率结构常数。值越大，湍流越强。"
)
sun_elevation = st.sidebar.slider(
    "太阳高度角 (°)", 0, 90, 45, 5,
    help="太阳相对海平面的高度角。影响海面亮度和耀斑。"
)

# --- Sea parameters ---
st.sidebar.subheader(":ocean: 海况参数")
sea_state = st.sidebar.slider(
    "海况等级 (Beaufort)", 0, 6, 3, 1,
    help="0=无浪, 3=轻浪, 6=大浪。影响波浪幅度和海面反射。"
)
wind_speed = st.sidebar.slider(
    "风速 (m/s)", 0.0, 20.0, 8.0, 1.0,
    help="海面10m高度风速。影响海面粗糙度和波浪。"
)

# --- Sensor parameters ---
st.sidebar.subheader(":camera: 传感器参数")
focal_length = st.sidebar.slider(
    "焦距 (mm)", 50, 500, 100, 10,
    help="传感器镜头焦距。焦距越大，目标在图像中越大。"
)
pixel_pitch = st.sidebar.slider(
    "像元尺寸 (μm)", 5.0, 20.0, 10.0, 1.0,
    help="探测器像元间距。影响分辨率和MTF。"
)
noise_level = st.sidebar.slider(
    "传感器噪声水平", 0.0, 0.1, 0.02, 0.005,
    help="传感器读出噪声标准差。"
)

# --- Output ---
st.sidebar.subheader(":straight_ruler: 输出设置")
output_width = st.sidebar.select_slider(
    "输出宽度 (px)", options=[320, 640, 800, 1024, 1280], value=640
)
output_height = st.sidebar.select_slider(
    "输出高度 (px)", options=[256, 512, 640, 768, 1024], value=512
)

# --- Sequence controls ---
st.sidebar.markdown("---")
st.sidebar.subheader(":film_frames: 序列输出")
sequence_mode = st.sidebar.selectbox(
    "序列模式",
    options=["横移", "接近"],
    index=0,
    help="横移：舰船从左向右穿越画面。接近：舰船逐渐靠近观测点。",
)
num_frames = st.sidebar.slider("序列帧数", 2, 20, 10, 1)

# Format Cn2 display
cn2_display = f"{cn2:.0e}".replace("e-0", "e-")

# --- Generate buttons ---
st.sidebar.markdown("---")
gen_single = st.sidebar.button(
    ":rocket: 生成单帧图像",
    type="primary",
)
gen_sequence = st.sidebar.button(
    ":film_frames: 生成序列图像",
    type="secondary",
)

# ---------------------------------------------------------------------------
# Main area: display pipeline steps
# ---------------------------------------------------------------------------

# Initialize pipeline
@st.cache_resource
def get_pipeline():
    return ShipSimPipeline()


pipeline = get_pipeline()


def format_cn2(val):
    if val >= 1e-12:
        return f"{val:.0e} (极强湍流)"
    elif val >= 1e-13:
        return f"{val:.0e} (强湍流)"
    elif val >= 1e-14:
        return f"{val:.0e} (中等湍流)"
    else:
        return f"{val:.0e} (弱湍流)"


def format_image(img: np.ndarray):
    if img.dtype == np.uint8:
        return img
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# Parameters summary
with st.expander(":clipboard: 当前参数一览", expanded=False):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("方位角", f"{azimuth}°")
        st.metric("距离", f"{distance:.1f} km")
        st.metric("舰速", f"{ship_speed} kn")
    with col2:
        st.metric("能见度", f"{visibility:.0f} km")
        st.metric("湍流 C_n²", format_cn2(cn2))
        st.metric("太阳高度角", f"{sun_elevation}°")
    with col3:
        st.metric("海况", f"{sea_state}/6")
        st.metric("风速", f"{wind_speed:.0f} m/s")
    with col4:
        st.metric("焦距", f"{focal_length} mm")
        st.metric("像元尺寸", f"{pixel_pitch:.0f} μm")
        st.metric("噪声水平", f"{noise_level:.1%}")

# Shared helper to build params
def build_params():
    return SimulationParams(
        azimuth_deg=float(azimuth),
        distance_km=distance,
        ship_speed_knots=float(ship_speed),
        manual_angle_deg=manual_angle_deg,
        visibility_km=visibility,
        cn2=cn2,
        sun_elevation_deg=float(sun_elevation),
        sea_state=int(sea_state),
        wind_speed_ms=wind_speed,
        sensor_noise_level=noise_level,
        focal_length_mm=float(focal_length),
        pixel_pitch_um=pixel_pitch,
        output_width=int(output_width),
        output_height=int(output_height),
        num_frames=num_frames,
        sequence_mode=sequence_mode,
    )


def show_step_grid(result):
    """Display pipeline steps in a 4-column grid, excluding 'final'."""
    steps = [s for s in result.list_steps() if s != "final"]
    step_titles = {
        "original_ship": "1 :舰船分割",
        "ship_placed": "2 :舰船放置",
        "composite": "4 :合成图像",
        "atmosphere": "5 :大气衰减",
        "turbulence": "6 :湍流退化",
        "motion_blur": "7 :运动模糊",
        "sensor_noise": "8 :传感器退化",
    }
    step_descriptions = {
        "original_ship": "从实验室照片中分割出舰船目标",
        "ship_placed": "根据距离和视角将舰船放置在画布上",
        "composite": "舰船与海面背景的初步合成",
        "atmosphere": "大气透过率衰减和路径辐射(雾霾)效应",
        "turbulence": "大气湍流引起的模糊和畸变",
        "motion_blur": "舰船运动引起的拖影模糊",
        "sensor_noise": "传感器MTF模糊和电子噪声",
    }

    for i in range(0, len(steps), 4):
        cols = st.columns(4)
        for j, col in enumerate(cols):
            idx = i + j
            if idx >= len(steps):
                break
            step_name = steps[idx]
            title = step_titles.get(step_name, step_name)
            desc = step_descriptions.get(step_name, "")
            with col:
                img = result.get(step_name)
                if img is not None:
                    st.image(
                        format_image(img),
                        caption=desc,
                        width='stretch',
                    )
                    st.caption(f"**{title}**")
                    st.caption(result.descriptions.get(step_name, ""))


def show_metrics(params):
    """Display physical metric cards."""
    tau_val = np.exp(-3.912 / params.visibility_km * params.distance_km)
    blur_len = (params.ship_speed_knots / max(params.distance_km, 0.5)) * 4.0
    turb_sigma = 0.5 + (params.cn2 / 1e-14) * (params.distance_km / 5.0) * 2.0
    scale = (params.focal_length_mm / 100.0) * (5.0 / max(params.distance_km, 0.5))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("大气透过率 τ", f"{tau_val:.1%}")
    with col2:
        st.metric("运动模糊长度", f"{blur_len:.1f} px")
    with col3:
        st.metric("湍流PSF σ", f"{min(turb_sigma, 20):.1f} px")
    with col4:
        st.metric("舰船缩放比例", f"{scale:.2f}×")


# ---------------------------------------------------------------------------
# Single-frame generation
# ---------------------------------------------------------------------------
if gen_single:
    params = build_params()
    progress_bar = st.progress(0, text=":hourglass_flowing_sand: 正在运行仿真管道...")

    try:
        result = pipeline.run(params)

        progress_bar.progress(0.15, text=":white_check_mark: 舰船分割完成")
        progress_bar.progress(0.30, text=":white_check_mark: 海面背景生成完成")
        progress_bar.progress(0.45, text=":white_check_mark: 图像合成完成")
        progress_bar.progress(0.60, text=":white_check_mark: 大气效应应用完成")
        progress_bar.progress(0.75, text=":white_check_mark: 湍流退化完成")
        progress_bar.progress(0.85, text=":white_check_mark: 运动模糊完成")
        progress_bar.progress(0.95, text=":white_check_mark: 传感器退化完成")
        progress_bar.progress(1.0, text=":white_check_mark: 仿真完成!")

        st.success("仿真生成成功！下方展示了每个步骤的中间结果。")

        # --- Final result ---
        final_img = format_image(result.get("final"))
        st.subheader(":trophy: 最终仿真结果")
        st.image(
            final_img,
            caption=f"距离 {distance:.1f}km | 方位角 {azimuth}° | 速度 {ship_speed}kn | 海况 {sea_state}/6",
            width='stretch',
        )

        # Download
        import io
        from PIL import Image
        final_pil = Image.fromarray(final_img)
        buf = io.BytesIO()
        final_pil.save(buf, format="PNG")
        buf.seek(0)
        st.download_button(
            label=":inbox_tray: 下载仿真图像 (PNG)",
            data=buf,
            file_name=f"ship_sim_d{distance:.0f}km_a{azimuth}deg_v{ship_speed}kn.png",
            mime="image/png",
        )

        # --- Step grid ---
        st.markdown("---")
        st.subheader(":bar_chart: 分步骤可视化")
        show_step_grid(result)

        # --- Metrics ---
        st.markdown("---")
        st.subheader(":chart_with_upwards_trend: 物理参数")
        show_metrics(params)

    except Exception as e:
        st.error(f"仿真运行出错: {e}")
        import traceback
        st.code(traceback.format_exc())
    finally:
        progress_bar.empty()

# ---------------------------------------------------------------------------
# Sequence generation
# ---------------------------------------------------------------------------
elif gen_sequence:
    params = build_params()
    progress_bar = st.progress(0, text=":hourglass_flowing_sand: 正在生成序列...")

    try:
        results = pipeline.generate_sequence(params)

        st.success(f"序列生成成功！共 {len(results)} 帧。")

        # Collect all final frames
        finals = [format_image(r.get("final")) for r in results]

        # Show mode switcher
        display_mode = st.radio(
            "展示模式",
            options=["网格展示", "单帧预览"],
            horizontal=True,
            index=0,
        )

        if display_mode == "网格展示":
            # Grid layout — up to 5 columns
            st.subheader(":film_frames: 序列帧")
            cols_per_row = min(5, num_frames)
            rows = (len(finals) + cols_per_row - 1) // cols_per_row
            for row in range(rows):
                cols = st.columns(cols_per_row)
                for j, col in enumerate(cols):
                    idx = row * cols_per_row + j
                    if idx >= len(finals):
                        break
                    with col:
                        st.image(
                            finals[idx],
                            caption=f"帧 {idx+1}",
                            width='stretch',
                        )
        else:
            # Single-frame preview with slider
            st.subheader(":mag: 单帧预览")
            frame_idx = st.slider("选择帧", 0, len(finals) - 1, 0)
            col1, col2 = st.columns([3, 1])
            with col1:
                st.image(finals[frame_idx], caption=f"帧 {frame_idx+1}", width='stretch')
            with col2:
                st.metric("当前帧", f"{frame_idx+1}/{len(finals)}")
                st.metric("序列模式", params.sequence_mode)
                st.metric("总帧数", str(len(finals)))

        # Download all frames as a zip
        import io
        import zipfile
        from PIL import Image

        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, final_img in enumerate(finals):
                pil_img = Image.fromarray(final_img)
                img_buf = io.BytesIO()
                pil_img.save(img_buf, format="PNG")
                img_buf.seek(0)
                zf.writestr(f"frame_{i+1:03d}.png", img_buf.read())
        zip_buf.seek(0)

        st.download_button(
            label=":inbox_tray: 下载全部帧 (ZIP)",
            data=zip_buf,
            file_name=f"ship_sim_sequence_{params.sequence_mode}_{num_frames}frames.zip",
            mime="application/zip",
        )

    except Exception as e:
        st.error(f"序列生成出错: {e}")
        import traceback
        st.code(traceback.format_exc())
    finally:
        progress_bar.empty()

else:
    # Placeholder before first generation
    st.info(":point_left: 在左侧调整仿真参数，然后点击「生成仿真图像」按钮。")

    st.markdown("---")
    st.subheader(":microscope: 仿真管道流程")
    st.markdown(
        """
        ```
        1 :舰船分割 → 2 :舰船放置 → 3 :海面背景 → 4 :图像合成 →
        5 :大气衰减 → 6 :湍流退化 → 7 :运动模糊 → 8 :传感器退化
        ```
        """
    )

    st.markdown(
        """
        ### 技术方案 (混合仿真)

        本系统基于技术报告中的 **方案 B：混合仿真（效率优先）** 实现：

        - **目标提取**：背景建模法从实验室转台照片中分割舰船
        - **视角变换**：利用 19 张不同角度 (0°–180°) 照片插值 + 镜像
        - **大气退化**：Beer-Lambert 透过率衰减 + 路径辐射（雾霾）
        - **湍流退化**：Cn² 依赖的高斯 PSF 卷积
        - **海面背景**：Perlin 噪声 + Cox-Munk 耀斑 + 方向波浪滤波
        - **运动模糊**：距离 / 速度依赖的线性运动模糊
        - **传感器退化**：MTF 高斯模糊 + 高斯/散粒/量化噪声

        参考: `ship_image_simulation_technical_report_v15.md`
        """
    )

# Footer
st.markdown("---")
st.caption("舰船图像仿真系统 v0.1.0 | 基于技术报告方案 B (混合仿真)")
