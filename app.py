"""
Hugging Face Spaces - Fruit Disease Detection & Diagnosis App
Framework: Gradio 6
Model: ConvNeXt-V2 Advanced CMTL (98.28% Accuracy, 15 Classes)
Architecture: Dual-Task ArcFace Species Margin + Spatial Peak-Lesion Attention Pooling + Gating
"""

import os
import sys

# Configure low-memory footprint and single-threaded execution for cloud containers (Render Free Tier 512MB RAM)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "1"
os.environ["MALLOC_TRIM_THRESHOLD_"] = "65536"
os.environ["MALLOC_MMAP_THRESHOLD_"] = "65536"

from pathlib import Path
from typing import Dict, Tuple, Optional, Any
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np

def create_side_by_side_comparison(orig_img, cam_img):
    """
    Tạo ảnh ghép song song 2 cột (Ảnh gốc vs Vùng bệnh Grad-CAM)
    với tiêu đề nhãn rõ ràng, tối ưu kích thước cân đối trên cả Desktop và Mobile.
    """
    try:
        if isinstance(orig_img, str):
            im_orig = ImageOps.exif_transpose(Image.open(orig_img)).convert("RGB")
        elif isinstance(orig_img, np.ndarray):
            im_orig = Image.fromarray(orig_img)
        elif isinstance(orig_img, Image.Image):
            im_orig = ImageOps.exif_transpose(orig_img).convert("RGB")
        else:
            return cam_img

        if isinstance(cam_img, str):
            im_cam = ImageOps.exif_transpose(Image.open(cam_img)).convert("RGB")
        elif isinstance(cam_img, np.ndarray):
            im_cam = Image.fromarray(cam_img)
        elif isinstance(cam_img, Image.Image):
            im_cam = cam_img.convert("RGB")
        else:
            return cam_img

        target_h = 320
        w_orig = max(10, int(im_orig.width * (target_h / im_orig.height)))
        im_orig_resized = im_orig.resize((w_orig, target_h), Image.Resampling.LANCZOS)

        w_cam = max(10, int(im_cam.width * (target_h / im_cam.height)))
        im_cam_resized = im_cam.resize((w_cam, target_h), Image.Resampling.LANCZOS)

        header_h = 32
        gap = 8
        total_w = w_orig + gap + w_cam
        total_h = target_h + header_h

        canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        # Ưu tiên font Unicode đóng gói sẵn trong repo -> font Linux -> font Windows
        font = None
        font_candidates = [
            str(Path(__file__).resolve().parent / "fonts" / "DejaVuSans-Bold.ttf"),
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
        ]
        for font_path in font_candidates:
            if os.path.exists(font_path):
                try:
                    font = ImageFont.truetype(font_path, 15)
                    break
                except Exception:
                    continue
        if font is None:
            font = ImageFont.load_default()

        # Nhãn văn bản tối giản, không icon, không ô vuông nền
        text_orig = "Ảnh gốc"
        text_cam = "Ảnh phân tích"
        text_color = (30, 41, 59)

        # Tính toán căn giữa phía trên mỗi ảnh
        bbox_orig = draw.textbbox((0, 0), text_orig, font=font)
        w_t_orig = bbox_orig[2] - bbox_orig[0]
        x_orig = max(8, (w_orig - w_t_orig) // 2)

        bbox_cam = draw.textbbox((0, 0), text_cam, font=font)
        w_t_cam = bbox_cam[2] - bbox_cam[0]
        x_cam = w_orig + gap + max(8, (w_cam - w_t_cam) // 2)

        draw.text((x_orig, 7), text_orig, fill=text_color, font=font)
        draw.text((x_cam, 7), text_cam, fill=text_color, font=font)

        canvas.paste(im_orig_resized, (0, header_h))
        canvas.paste(im_cam_resized, (w_orig + gap, header_h))
        return canvas
    except Exception as _e:
        print(f"[App] Lỗi ghép ảnh đối chứng: {_e}")
        return cam_img

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Disable Gradio SSR mode for container stability
os.environ["GRADIO_SSR_MODE"] = "false"

# Hugging Face ZeroGPU compatibility
try:
    import spaces
except ImportError:
    class _MockSpaces:
        @staticmethod
        def GPU(fn=None, duration=None):
            def decorator(f):
                return f
            return decorator(fn) if fn else decorator
    spaces = _MockSpaces()

import gradio as gr

from classes import FRUIT_CLASSES, FRUIT_VN_MAP, DISEASE_INFO
from gemini_service import explain_diagnosis_with_gemini, diagnose_full_with_gemini

# ============================================================
# High-Confidence Sample Images Selection
# ============================================================
TEST_IMAGES_DIR = ROOT_DIR / "test-images"
SAMPLE_CANDIDATES = [
    "test-images/3fruits/mango_anthracnose.jpg",
    "test-images/3fruits/mango_bacterial_canker.jpg",
    "test-images/ripe-mango-isolated-on-white-background-F2G431.jpg",
    "test-images/ripe-mango-on-white-background-CPTPNN.jpg",
    "test-images/3fruits/orange_citrus_canker.jpg",
    "test-images/3fruits/orange_citrus_melanose.jpg",
    "test-images/istockphoto-174652957-1024x1024.jpg",
    "test-images/OIP (6).webp",
    "test-images/3fruits/pomegranate_alternaria.jpg",
    "test-images/3fruits/pomegranate_bacterial_blight.jpg",
    "test-images/3fruits/pomegranate_healthy.jpg",
    "test-images/7_Luu_Chay_Vi_Khuan.jpg"
]

SAMPLE_IMAGES = []
for rel in SAMPLE_CANDIDATES:
    p = ROOT_DIR / rel
    if p.is_file():
        SAMPLE_IMAGES.append([str(p)])

# Fallback to scanning if specific candidates not found
if not SAMPLE_IMAGES and TEST_IMAGES_DIR.is_dir():
    SAMPLE_IMAGES = [
        [str(TEST_IMAGES_DIR / f)]
        for f in sorted(os.listdir(TEST_IMAGES_DIR))
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))
    ]

# ============================================================
# Core Prediction Callback Function
# ============================================================
def get_process_rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for l in f:
                if l.startswith("VmRSS:"):
                    return float(l.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def cleanup_temp_memory():
    """Giải phóng triệt để RAM trên Render Free Tier."""
    try:
        import gc
        gc.collect()
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


@spaces.GPU
def _save_session_result_image(pil_img, prev_result_path=None):
    """Lưu ảnh kết quả ra file tạm định danh riêng fdd_result_<uuid>.png cho phiên hiện tại."""
    import tempfile
    import uuid
    if pil_img is None:
        return None
    out_path = os.path.join(tempfile.gettempdir(), f"fdd_result_{uuid.uuid4().hex}.png")
    pil_img.save(out_path, format="PNG")
    # Chỉ dọn file kết quả cũ của chính tab/phiên này (tuyệt đối không ảnh hưởng tab/người dùng khác)
    if (
        isinstance(prev_result_path, str)
        and prev_result_path
        and prev_result_path != out_path
        and os.path.basename(prev_result_path).startswith("fdd_result_")
    ):
        try:
            if os.path.isfile(prev_result_path):
                os.remove(prev_result_path)
        except Exception:
            pass
    return out_path


def run_diagnosis(input_img, orig_cache=None, conf_threshold=0.50):
    """
    Handle inference request from Gradio interface.
    Quản lý state cô lập theo từng tab/session:
    - orig_cache = {"orig": <ảnh gốc gần nhất>, "last_result": <ảnh kết quả fdd_result_*.png gần nhất>}
    """
    state = orig_cache if isinstance(orig_cache, dict) else {"orig": orig_cache, "last_result": None, "last_md": None}
    saved_orig = state.get("orig")
    last_result = state.get("last_result")
    last_md = state.get("last_md")
    empty_state = {"orig": None, "last_result": None, "last_md": None}

    # Unpack dict if Gradio passes file metadata dict
    if isinstance(input_img, dict):
        input_img = input_img.get("path") or input_img.get("url")

    # TH1 & TH4: Chưa tải ảnh hoặc đã bấm X xóa ảnh -> KHÔNG phân tích lại ảnh cũ
    if not input_img:
        yield None, "**Vui lòng chọn hoặc tải một ảnh trái cây lên để phân tích.**", empty_state
        return

    # Kiểm tra input_img có phải ảnh kết quả từ lần phân tích trước không
    is_prev_result = False
    if isinstance(input_img, str):
        base_name = os.path.basename(input_img)
        if (last_result and input_img == last_result) or base_name.startswith("fdd_result_"):
            is_prev_result = True

    if is_prev_result:
        # TH3: Bấm Phân tích lại trên cùng ảnh đang hiển thị -> trả ngay kết quả đã cache (100% nhất quán, 0 gọi lại API)
        if last_result and last_md and os.path.isfile(last_result):
            yield last_result, last_md, state
            return
        if saved_orig and (not isinstance(saved_orig, str) or os.path.isfile(saved_orig)):
            actual_img = saved_orig
            cached_orig = saved_orig
        else:
            # TH6: Mất state hoặc tải ngược file fdd_result_* lên -> không phân tích chồng
            yield None, "**Vui lòng chọn hoặc tải lên ảnh trái cây gốc (không phải ảnh kết quả đã phân tích).**", empty_state
            return
    else:
        # TH2 & TH5: Ảnh mới (Upload / Webcam / Clipboard / Ảnh mẫu) -> cập nhật ảnh gốc mới
        actual_img = input_img
        cached_orig = input_img

    cleanup_temp_memory()
    rss_in = get_process_rss_mb()
    if rss_in > 0:
        print(f"[App] Diagnosis start - Current RSS: {rss_in:.1f} MB", flush=True)

    def _render_card(title: str, body_md: str, extra_class: str = "") -> str:
        cls = f"result-card {extra_class}".strip()
        return (
            f'<div class="{cls}">\n'
            f'<div class="result-card-header">{title}</div>\n'
            f'<div class="result-card-body">\n\n'
            f'{body_md.strip()}\n\n'
            f'</div>\n'
            f'</div>'
        )

    unsupported_fixed_md = _render_card(
        "Loại Quả Không Được Hỗ Trợ:",
        "- **Loại quả không được hỗ trợ.**\n- **Vui lòng chụp hoặc tải lên hình ảnh quả Xoài, Cam, Lựu.**",
        extra_class="result-card-warning"
    )

    # ⚡ LUỒNG CHÍNH: Toàn bộ quy trình dùng Gemini (1 lần gọi duy nhất + Grad-CAM từ tọa độ)
    full_gemini_res = diagnose_full_with_gemini(actual_img)
    if full_gemini_res is not None:
        gradcam_img = full_gemini_res.get("gradcam_image")
        if full_gemini_res.get("unsupported_fruit"):
            out_path = _save_session_result_image(gradcam_img, prev_result_path=last_result)
            yield out_path, unsupported_fixed_md, {"orig": cached_orig, "last_result": out_path, "last_md": unsupported_fixed_md}
            cleanup_temp_memory()
            rss_out = get_process_rss_mb()
            if rss_out > 0:
                print(f"[App] Diagnosis finish (Full Gemini - Unsupported) - RSS: {rss_out:.1f} MB", flush=True)
            return

        best = full_gemini_res["best"]
        comparison_img = create_side_by_side_comparison(cached_orig, gradcam_img)
        out_path = _save_session_result_image(comparison_img, prev_result_path=last_result)
        confidence_val = best.get("confidence", 0.0)
        if confidence_val < conf_threshold:
            threshold_pct = int(round(conf_threshold * 100)) if conf_threshold <= 1.0 else int(conf_threshold)
            warning_body = f"""
- **Tình trạng nhận diện**: **Chưa xác định rõ loại bệnh**

**Khuyến nghị**:
- Hình ảnh có thể bị mờ, thiếu sáng, góc chụp quá xa hoặc triệu chứng chưa rõ ràng.
- Vui lòng chụp hoặc tải lại ảnh cận cảnh, lấy nét trực tiếp vào vết bệnh để hệ thống chẩn đoán chính xác.
"""
            warning_md = _render_card(
                f"Chưa Đủ Độ Tin Cậy ({best.get('percentage', 'N/A')} < {threshold_pct}%):",
                warning_body,
                extra_class="result-card-warning"
            )
            yield out_path, warning_md, {"orig": cached_orig, "last_result": out_path, "last_md": warning_md}
            cleanup_temp_memory()
            return

        explanation_text = full_gemini_res.get("explanation", "").strip()
        pathogen_single_para = full_gemini_res.get("pathogen_analysis", "").strip()
        advice_text = full_gemini_res.get("advice", "").strip()
        pathogen_card_body = f"- {pathogen_single_para}" if pathogen_single_para else "- Không có tác nhân gây hại."

        pred_body = f"""
- **Tình trạng**: **{best.get('vn_name')}**
- **Độ tin cậy**: <span class="conf-highlight">{best.get('percentage', 'N/A')}</span>
- **Giải thích kết quả**: {explanation_text}
"""
        final_diagnosis_md = "\n\n".join([
            _render_card("Kết Quả Dự Đoán:", pred_body),
            _render_card("Tác Nhân Gây Bệnh:", pathogen_card_body),
            _render_card("Đề xuất xử lý:", advice_text),
        ])
        yield out_path, final_diagnosis_md, {"orig": cached_orig, "last_result": out_path, "last_md": final_diagnosis_md}
        cleanup_temp_memory()
        rss_out = get_process_rss_mb()
        if rss_out > 0:
            print(f"[App] Diagnosis finish (Full Gemini) - RSS: {rss_out:.1f} MB", flush=True)
        return

    # Fallback khi thiếu API key hoặc mất kết nối Gemini -> dùng ConvNeXt-V2 gốc
    from inference import predict_image
    result = predict_image(actual_img, conf_threshold=conf_threshold, generate_cam=True)

    best = result["best"]
    info = result["disease_info"]
    pathogen = result.get("pathogen_info", {})
    gradcam_img = result.get("gradcam_image")
    comparison_img = create_side_by_side_comparison(cached_orig, gradcam_img)

    # Kiểm tra nếu ảnh không thuộc 3 loại quả hỗ trợ (Xoài, Cam, Lựu)
    if result.get("unsupported_fruit"):
        out_path = _save_session_result_image(gradcam_img, prev_result_path=last_result)
        yield out_path, unsupported_fixed_md, {"orig": cached_orig, "last_result": out_path}
        cleanup_temp_memory()
        return

    out_path = _save_session_result_image(comparison_img, prev_result_path=last_result)
    next_state = {"orig": cached_orig, "last_result": out_path}

    # Kiểm tra nếu độ tin cậy chưa đạt ngưỡng yêu cầu
    confidence_val = best.get("confidence", 0.0)
    if confidence_val < conf_threshold:
        threshold_pct = int(round(conf_threshold * 100)) if conf_threshold <= 1.0 else int(conf_threshold)
        warning_body = f"""
- **Tình trạng nhận diện**: **Chưa xác định rõ loại bệnh**

**Khuyến nghị**:
- Hình ảnh có thể bị mờ, thiếu sáng, góc chụp quá xa hoặc triệu chứng chưa rõ ràng.
- Vui lòng chụp hoặc tải lại ảnh cận cảnh, lấy nét trực tiếp vào vết bệnh để hệ thống chẩn đoán chính xác.
"""
        warning_md = _render_card(
            f"Chưa Đủ Độ Tin Cậy ({best.get('percentage', 'N/A')} < {threshold_pct}%):",
            warning_body,
            extra_class="result-card-warning"
        )
        yield out_path, warning_md, next_state
        cleanup_temp_memory()
        return

    # Chuẩn bị dữ liệu tác nhân đối chiếu từ CSDL (dùng làm cơ sở cho Gemini hoặc fallback)
    tac_nhan_list = pathogen.get("tac_nhan", [])
    if tac_nhan_list:
        tac_nhan_str = ", ".join([f"*{tn}*" for tn in tac_nhan_list])
    else:
        tac_nhan_str = "Không có tác nhân gây hại (Cây/quả khỏe mạnh)"

    loai_tac_nhan = pathogen.get("loai", "Không có")
    ghi_chu = pathogen.get("ghi_chu", "")
    ghi_chu_md = f"\n- **Ghi chú thêm**: {ghi_chu}" if ghi_chu else ""
    initial_pathogen_md = f"- **Nhóm tác nhân**: {loai_tac_nhan}\n- **Tác nhân chính**: {tac_nhan_str}{ghi_chu_md}"

    # ⚡ YIELD GIAI ĐOẠN 1: Hiển thị ngay ảnh đối chứng (gốc song song Grad-CAM) và kết quả dự đoán sau ~0.5s
    stage1_pred_body = f"""
- **Tình trạng**: **{best.get('vn_name')}**
- **Độ tin cậy**: <span class="conf-highlight">{best.get('percentage', 'N/A')}</span>

*Đang hoàn tất phân tích chi tiết...*
"""
    stage1_md = "\n\n".join([
        _render_card("Kết Quả Dự Đoán:", stage1_pred_body),
        _render_card("Tác Nhân Gây Bệnh:", "- *Đang tổng hợp thông tin tác nhân gây bệnh...*"),
        _render_card("Đề xuất xử lý:", "- *Đang xây dựng khuyến nghị xử lý và bảo quản...*"),
    ])
    yield out_path, stage1_md, next_state

    # ⚡ GIAI ĐOẠN 2: Gọi Bác sĩ Nông sản (Gemini) để hoàn tất trọn vẹn cả 3 chức năng
    try:
        gemini_result = explain_diagnosis_with_gemini(
            gradcam_image=gradcam_img,
            best_prediction=best,
            pathogen_info=pathogen,
            disease_info=info
        )
        explanation_text = gemini_result.get("explanation", "").strip()
        pathogen_analysis_text = gemini_result.get("pathogen_analysis", "").strip()
        advice_text = gemini_result.get("advice", "").strip()

        # Gộp phần tác nhân gây bệnh thành đúng 1 đoạn có 1 dấu chấm tròn xanh lá ở đầu
        pathogen_single_para = " ".join(
            line.lstrip("-•* ").strip()
            for line in pathogen_analysis_text.splitlines()
            if line.strip()
        )
        pathogen_card_body = f"- {pathogen_single_para}" if pathogen_single_para else "- Không có tác nhân gây hại."

        pred_body = f"""
- **Tình trạng**: **{best.get('vn_name')}**
- **Độ tin cậy**: <span class="conf-highlight">{best.get('percentage', 'N/A')}</span>
- **Giải thích kết quả**: {explanation_text}
"""
        final_diagnosis_md = "\n\n".join([
            _render_card("Kết Quả Dự Đoán:", pred_body),
            _render_card("Tác Nhân Gây Bệnh:", pathogen_card_body),
            _render_card("Đề xuất xử lý:", advice_text),
        ])
        yield out_path, final_diagnosis_md, next_state

    except Exception as e:
        print(f"[App] Lỗi phân tích Gemini: {e}")
        fallback_pred_body = f"""
- **Tình trạng**: **{best.get('vn_name')}**
- **Độ tin cậy**: <span class="conf-highlight">{best.get('percentage', 'N/A')}</span>
"""
        fallback_advice_body = f"""
- **Phân loại**: {info.get('severity', 'Cảnh báo')}
- **Xử lý**: {info.get('treatment', 'Theo dõi sát diễn biến vết bệnh và kiểm tra bảo quản.')}
"""
        fallback_md = "\n\n".join([
            _render_card("Kết Quả Dự Đoán:", fallback_pred_body),
            _render_card("Tác Nhân Gây Bệnh:", initial_pathogen_md),
            _render_card("Đề xuất xử lý:", fallback_advice_body),
        ])
        yield out_path, fallback_md, next_state
    finally:
        del gradcam_img, comparison_img, result
        cleanup_temp_memory()
        rss_out = get_process_rss_mb()
        if rss_out > 0:
            print(f"[App] Diagnosis finish - RSS: {rss_out:.1f} MB", flush=True)


# ============================================================
# Gradio User Interface Definition
# ============================================================
CUSTOM_CSS = """
/* App styling customized like electronic_component_detection */
.main-header {
    text-align: center;
    padding: 16px 12px;
    background: linear-gradient(135deg, #10b981 0%, #059669 50%, #047857 100%);
    color: white;
    border-radius: 12px;
    margin-bottom: 16px;
    box-shadow: 0 4px 15px rgba(5, 150, 105, 0.2);
}
.main-header h1 {
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0;
    color: #ffffff;
    letter-spacing: 0.5px;
    text-wrap: balance !important;
}
@media (max-width: 768px) {
    .main-header {
        padding: 12px 10px !important;
        margin-bottom: 10px !important;
        border-radius: 8px !important;
    }
    .main-header h1 {
        font-size: 1.25rem !important;
        line-height: 1.35 !important;
        text-wrap: balance !important;
    }
    .tab-nav button, button[role="tab"] {
        font-size: 0.88rem !important;
        padding: 6px 12px !important;
    }
}
@media (max-width: 480px) {
    .main-header {
        padding: 10px 8px !important;
        margin-bottom: 8px !important;
        border-radius: 8px !important;
    }
    .main-header h1 {
        font-size: 1.05rem !important;
        line-height: 1.35 !important;
        text-wrap: balance !important;
        letter-spacing: 0 !important;
    }
    /* Tối ưu thanh 3 nút chọn nguồn: Tải ảnh, Chụp ảnh, Dán ảnh */
    .source-selection, [data-testid="source-select"] {
        gap: 4px !important;
        padding: 4px 2px !important;
    }
    .source-selection button, [data-testid="source-select"] button {
        height: 28px !important;
        padding: 3px 6px !important;
        gap: 3px !important;
        font-size: 0.76rem !important;
        white-space: nowrap !important;
    }
    .source-selection button svg, [data-testid="source-select"] button svg {
        width: 14px !important;
        height: 14px !important;
    }
    .source-selection button[aria-label*="Upload"]::after,
    [data-testid="source-select"] button[aria-label*="Upload"]::after,
    .source-selection button[aria-label*="camera"]::after,
    [data-testid="source-select"] button[aria-label*="camera"]::after,
    .source-selection button[aria-label*="clipboard"]::after,
    [data-testid="source-select"] button[aria-label*="clipboard"]::after {
        font-size: 0.76rem !important;
        margin-left: 2px !important;
    }
    /* Thu gọn nút công cụ góc phải trên khung ảnh để nhường chỗ */
    [data-testid="image"] .icon-button,
    [data-testid="image"] button[aria-label="Clear"],
    [data-testid="image"] button[aria-label="Download"],
    [data-testid="image"] button[aria-label="Share"],
    [data-testid="image"] button[aria-label="Fullscreen"] {
        width: 24px !important;
        height: 24px !important;
        padding: 2px !important;
    }
    /* Đẩy cụm nút công cụ xuống dưới thanh chọn nguồn để không đè lên nút 'Dán ảnh' */
    #image-input-box .icon-button-wrapper.top-panel,
    [data-testid="image"] .icon-button-wrapper.top-panel {
        top: 46px !important;
        right: 6px !important;
        z-index: 10 !important;
    }
    /* Chiều cao khung ảnh cân đối với màn hình 667px của iPhone SE */
    .image-container img, [data-testid="image"] img {
        max-height: 310px !important;
    }
    #image-input-box, #tab_detect [data-testid="image"] {
        min-height: 290px !important;
    }
    .prompt h2 {
        font-size: 1rem !important;
    }
    .prompt p {
        font-size: 0.82rem !important;
        line-height: 1.4 !important;
    }
    #btn-predict-action {
        font-size: 0.95rem !important;
        padding: 10px 14px !important;
    }
    .tab-nav button, button[role="tab"] {
        font-size: 0.82rem !important;
        padding: 5px 10px !important;
    }
}
@media (max-width: 360px) {
    .main-header h1 {
        font-size: 0.95rem !important;
    }
    .source-selection button, [data-testid="source-select"] button {
        padding: 2px 4px !important;
        font-size: 0.72rem !important;
    }
    .source-selection button[aria-label*="Upload"]::after,
    [data-testid="source-select"] button[aria-label*="Upload"]::after,
    .source-selection button[aria-label*="camera"]::after,
    [data-testid="source-select"] button[aria-label*="camera"]::after,
    .source-selection button[aria-label*="clipboard"]::after,
    [data-testid="source-select"] button[aria-label*="clipboard"]::after {
        font-size: 0.72rem !important;
    }
}
.diagnosis-box {
    border-left: 5px solid #10b981;
    background-color: #f8fafc;
    padding: 15px;
    border-radius: 8px;
    margin-top: 10px;
}
/* Đồng bộ khung ảnh hiển thị */
.image-container img, [data-testid="image"] img {
    max-height: 380px !important;
    object-fit: contain !important;
}
/* Thu hẹp khoảng cách giữa các khối chẩn đoán */
.diagnosis-container hr {
    margin: 8px 0 !important;
    border: none !important;
    border-top: 1px solid #e2e8f0 !important;
}
.diagnosis-container h3 {
    margin-top: 4px !important;
    margin-bottom: 6px !important;
    font-size: 1.15rem !important;
}
.diagnosis-container h4 {
    margin-top: 8px !important;
    margin-bottom: 4px !important;
    font-size: 1.05rem !important;
}
.diagnosis-container ul {
    margin-top: 2px !important;
    margin-bottom: 4px !important;
    padding-left: 18px !important;
}
.diagnosis-container li {
    margin-bottom: 3px !important;
    line-height: 1.45 !important;
}
.diagnosis-container p {
    margin-top: 2px !important;
    margin-bottom: 4px !important;
    line-height: 1.45 !important;
}
/* Tối ưu hiển thị tab điều hướng: vừa vặn kích thước chữ, dồn về bên trái */
.tab-nav {
    display: flex !important;
    flex-wrap: nowrap !important;
    justify-content: flex-start !important;
    align-items: center !important;
    overflow-x: auto !important;
    gap: 8px !important;
    border-bottom: 2px solid #e2e8f0 !important;
    padding-bottom: 2px !important;
    width: 100% !important;
    margin-bottom: 4px !important;
}
.tab-nav button, button[role="tab"] {
    flex: 0 0 auto !important;
    width: auto !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    padding: 8px 16px !important;
    white-space: nowrap !important;
    text-align: center !important;
}
@media (max-width: 768px) {
    .tab-nav button, button[role="tab"] {
        font-size: 0.85rem !important;
        padding: 6px 12px !important;
    }
}
/* Thu hẹp khoảng cách giữa thanh Tab và Khung Tải Ảnh */
.tab-wrapper {
    padding-bottom: 0 !important;
    margin-bottom: 0 !important;
}
.tabitem {
    padding-top: 6px !important;
    padding-bottom: 6px !important;
}
.tabitem > div:first-child, [data-testid="image"] {
    margin-top: 0 !important;
}
/* Đưa thanh 3 nút chọn nguồn (Upload / Camera / Clipboard) lên đầu khung ảnh và thêm nhãn text */
.upload-wrapper {
    display: flex !important;
    flex-direction: column !important;
}
.source-selection, [data-testid="source-select"] {
    order: -1 !important;
    border-top: none !important;
    border-bottom: 1px solid #e2e8f0 !important;
    background: #f8fafc !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 6px 4px !important;
    margin-bottom: 4px !important;
    display: flex !important;
    justify-content: center !important;
    gap: 8px !important;
    height: auto !important;
}
.source-selection button, [data-testid="source-select"] button {
    width: auto !important;
    height: 32px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    padding: 4px 10px !important;
    margin: 0 !important;
    border-radius: 6px !important;
    gap: 6px !important;
    cursor: pointer !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
.source-selection button svg, [data-testid="source-select"] button svg {
    width: 17px !important;
    height: 17px !important;
    flex-shrink: 0 !important;
}
.source-selection button[aria-label*="Upload"]::after,
[data-testid="source-select"] button[aria-label*="Upload"]::after {
    content: " Tải ảnh" !important;
    font-size: 0.85rem !important;
    line-height: 1 !important;
    margin-left: 2px !important;
}
.source-selection button[aria-label*="camera"]::after,
[data-testid="source-select"] button[aria-label*="camera"]::after {
    content: " Chụp ảnh" !important;
    font-size: 0.85rem !important;
    line-height: 1 !important;
    margin-left: 2px !important;
}
.source-selection button[aria-label*="clipboard"]::after,
[data-testid="source-select"] button[aria-label*="clipboard"]::after {
    content: " Dán ảnh" !important;
    font-size: 0.85rem !important;
    line-height: 1 !important;
    margin-left: 2px !important;
}
.source-selection button.selected, [data-testid="source-select"] button.selected {
    background: rgba(16, 185, 129, 0.12) !important;
    color: #059669 !important;
    font-weight: 600 !important;
}
.source-selection button:hover, [data-testid="source-select"] button:hover {
    background: #f1f5f9 !important;
}
/* Thu hẹp khoảng cách giữa tiêu đề 'Ảnh mẫu' và danh sách ảnh cuộn ngang */
.sample-header {
    margin-top: 8px !important;
    margin-bottom: 0 !important;
    padding: 0 !important;
}
.sample-header h3 {
    margin-top: 0 !important;
    margin-bottom: 2px !important;
    padding: 0 !important;
    font-size: 1.1rem !important;
}
/* Ẩn hoàn toàn thanh nhãn hamburger của khối ảnh mẫu */
#sample-images-dataset .label {
    display: none !important;
}
#sample-images-dataset, .gradio-container .contain #sample-images-dataset {
    margin-top: -15px !important;
    padding-top: 0 !important;
}
/* Bố trí ảnh mẫu theo 1 hàng ngang và cuộn ngang */
#sample-images-dataset .gallery {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    -webkit-overflow-scrolling: touch !important;
    gap: 10px !important;
    padding: 4px 2px 8px 2px !important;
}
#sample-images-dataset .gallery-item {
    flex: 0 0 auto !important;
    width: 72px !important;
    height: 72px !important;
    border-radius: 8px !important;
    border: 2px solid #e2e8f0 !important;
    overflow: hidden !important;
    cursor: pointer !important;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}
#sample-images-dataset .gallery-item:hover {
    border-color: #10b981 !important;
    transform: scale(1.06) !important;
    box-shadow: 0 4px 10px rgba(16, 185, 129, 0.25) !important;
}
#sample-images-dataset .gallery-item img {
    width: 100% !important;
    height: 100% !important;
    object-fit: cover !important;
}
/* Ẩn hoàn toàn khối phân trang */
#sample-images-dataset .paginate {
    display: none !important;
}
/* Tinh chỉnh thanh cuộn ngang thanh mảnh */
#sample-images-dataset .gallery::-webkit-scrollbar {
    height: 5px !important;
}
#sample-images-dataset .gallery::-webkit-scrollbar-track {
    background: #f1f5f9 !important;
    border-radius: 4px !important;
}
#sample-images-dataset .gallery::-webkit-scrollbar-thumb {
    background: #cbd5e1 !important;
    border-radius: 4px !important;
}
#sample-images-dataset .gallery::-webkit-scrollbar-thumb:hover {
    background: #10b981 !important;
}
/* Tối ưu responsive bảng Sổ tay bệnh trên màn hình nhỏ / di động */
#tab_handbook, #handbook-content {
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
    max-width: 100% !important;
}
#handbook-content table, #tab_handbook table {
    width: 100% !important;
    min-width: 620px !important;
    border-collapse: collapse !important;
    margin-top: 10px !important;
    font-size: 0.92rem !important;
}
#handbook-content th, #tab_handbook th {
    background: #f8fafc !important;
    color: #0f172a !important;
    font-weight: 600 !important;
    padding: 10px 14px !important;
    border-bottom: 2px solid #e2e8f0 !important;
    white-space: nowrap !important;
    text-align: left !important;
}
#handbook-content th:first-child, #handbook-content td:first-child,
#tab_handbook th:first-child, #tab_handbook td:first-child {
    text-align: center !important;
}
#handbook-content td, #tab_handbook td {
    padding: 9px 14px !important;
    border-bottom: 1px solid #f1f5f9 !important;
    vertical-align: middle !important;
}
#handbook-content tr:hover, #tab_handbook tr:hover {
    background: #f8fafc !important;
}
#handbook-content td:nth-child(1),
#handbook-content td:nth-child(2),
#handbook-content td:nth-child(3),
#handbook-content td:nth-child(5),
#tab_handbook td:nth-child(1),
#tab_handbook td:nth-child(2),
#tab_handbook td:nth-child(3),
#tab_handbook td:nth-child(5) {
    white-space: nowrap !important;
}
#handbook-content td code, #tab_handbook td code {
    font-size: 0.84rem !important;
    padding: 2px 6px !important;
    background: #f1f5f9 !important;
    border-radius: 4px !important;
    color: #0369a1 !important;
    white-space: nowrap !important;
}
/* Định dạng và căn chỉnh khu vực kéo thả / tải ảnh tiếng Việt */
.prompt h2 {
    font-size: 1.15rem !important;
    font-weight: 600 !important;
    color: #059669 !important;
    text-align: center !important;
    margin-bottom: 2px !important;
}
.prompt p {
    white-space: pre-line !important;
    text-align: center !important;
    line-height: 1.6 !important;
    margin-top: 4px !important;
    color: #64748b !important;
}
/* Ẩn hoàn toàn footer mặc định của Gradio (Use via API, Built with Gradio, Settings) */
footer, .gradio-container footer, [data-testid="footer"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    overflow: hidden !important;
}
/* Bố cục 2 cột trên Desktop (Trái: Tải ảnh + Nút + Ảnh mẫu | Phải: 3 khung kết quả xanh lá) */
#detect-main-row {
    display: flex !important;
    flex-direction: row !important;
    align-items: flex-start !important;
    gap: 18px !important;
    width: 100% !important;
}
#detect-left-col {
    min-width: 0 !important;
    overflow: hidden !important;
    gap: 12px !important;
    row-gap: 12px !important;
}
#detect-right-col {
    min-width: 0 !important;
}
#image-input-box,
#tab_detect [data-testid="image"] {
    max-width: 100% !important;
    width: 100% !important;
}
#btn-predict-action {
    max-width: 100% !important;
    display: block !important;
    width: 100% !important;
    margin-top: 2px !important;
}
/* 3 khung kết quả viền xanh lá tách biệt */
.diagnosis-container {
    width: 100% !important;
    padding: 0 !important;
}
.result-card {
    background: #ffffff !important;
    border: 1.5px solid #059669 !important;
    border-radius: 12px !important;
    margin-bottom: 8px !important;
    overflow: hidden !important;
    box-shadow: 0 2px 8px rgba(5, 150, 105, 0.07) !important;
}
.result-card:last-child {
    margin-bottom: 0 !important;
}
.result-card-header {
    display: inline-block !important;
    background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 0.90rem !important;
    padding: 4px 14px 5px 12px !important;
    border-radius: 0 0 12px 0 !important;
    line-height: 1.3 !important;
    letter-spacing: 0.2px !important;
}
.result-card-body {
    padding: 3px 3px 3px !important;
    font-size: 0.86rem !important;
    color: #1e293b !important;
}
.result-card-body ul {
    margin: 2px 0 2px 0 !important;
    padding-left: 18px !important;
}
.result-card-body li {
    margin-bottom: 3px !important;
    font-size: 0.86rem !important;
    line-height: 1.42 !important;
}
.result-card-body li::marker {
    color: #059669 !important;
}
.result-card-body p {
    margin: 2px 0 3px 0 !important;
    font-size: 0.86rem !important;
    line-height: 1.42 !important;
}
.conf-highlight {
    color: #dc2626 !important;
    font-weight: 700 !important;
}
.result-card-warning {
    border-color: #d97706 !important;
    box-shadow: 0 2px 8px rgba(217, 119, 6, 0.08) !important;
}
.result-card-warning .result-card-header {
    background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%) !important;
}
/* Responsive: Trên điện thoại / tablet dọc tự động đẩy về 1 cột dọc */
@media (max-width: 900px) {
    #detect-main-row {
        flex-direction: column !important;
        gap: 12px !important;
    }
    #detect-left-col,
    #detect-right-col {
        width: 100% !important;
        flex: 1 1 100% !important;
        max-width: 100% !important;
    }
    .result-card {
        margin-bottom: 8px !important;
    }
    .result-card-body {
        padding: 3px 3px 3px !important;
        font-size: 0.84rem !important;
    }
    .result-card-body li,
    .result-card-body p {
        font-size: 0.84rem !important;
    }
}
"""

with gr.Blocks(title="Hệ thống nhận diện và chẩn đoán bệnh cây ăn quả") as demo:
    # Header
    gr.HTML("""
    <div class="main-header">
        <h1>Hệ thống nhận diện và chẩn đoán bệnh cây ăn quả</h1>
    </div>
    """)

    # Main Tabs
    with gr.Tabs(overflow_behavior="wrap"):
        # Tab 1: Image & Camera Diagnosis (2 cột trên Desktop, 1 cột dọc trên Mobile)
        with gr.TabItem("Nhận diện", id="tab_detect"):
            orig_state = gr.State(value={"orig": None, "last_result": None, "last_md": None})
            with gr.Row(equal_height=False, elem_id="detect-main-row"):
                # CỘT TRÁI: Khung ảnh, nút Phân tích, danh sách Ảnh mẫu
                with gr.Column(scale=11, min_width=0, elem_id="detect-left-col"):
                    img_input = gr.Image(
                        sources=["upload", "webcam", "clipboard"],
                        type="filepath",
                        show_label=False,
                        height=380,
                        buttons=["download", "share", "fullscreen"],
                        placeholder="# Kéo thả ảnh vào đây\n- hoặc -\nBấm để tải ảnh lên",
                        webcam_options=gr.WebcamOptions(
                            mirror=False,
                            constraints={
                                "video": {
                                    "facingMode": {"ideal": "environment"},
                                    "width": {"ideal": 960},
                                    "height": {"ideal": 720},
                                }
                            },
                        ),
                        elem_id="image-input-box"
                    )
                    btn_predict = gr.Button("Phân Tích & Chẩn Đoán", variant="primary", size="lg", elem_id="btn-predict-action")

                    if SAMPLE_IMAGES:
                        gr.Markdown("### Ảnh mẫu", elem_classes=["sample-header"])
                        gr.Examples(
                            examples=SAMPLE_IMAGES,
                            inputs=img_input,
                            label="",
                            elem_id="sample-images-dataset",
                            examples_per_page=100
                        )

                # CỘT PHẢI: 3 khung kết quả viền xanh lá tách biệt
                INITIAL_DIAGNOSIS_MD = (
                    '<div class="result-card">\n'
                    '<div class="result-card-header">Kết Quả Dự Đoán:</div>\n'
                    '<div class="result-card-body">\n\n'
                    "*Tải ảnh lên hoặc chụp camera rồi bấm **'Phân Tích & Chẩn Đoán'** để xem kết quả.*\n\n"
                    '</div>\n'
                    '</div>\n\n'
                    '<div class="result-card">\n'
                    '<div class="result-card-header">Tác Nhân Gây Bệnh:</div>\n'
                    '<div class="result-card-body">\n\n'
                    "*Thông tin tác nhân gây bệnh sẽ hiển thị sau khi phân tích.*\n\n"
                    '</div>\n'
                    '</div>\n\n'
                    '<div class="result-card">\n'
                    '<div class="result-card-header">Đề xuất xử lý:</div>\n'
                    '<div class="result-card-body">\n\n'
                    "*Khuyến nghị kiểm tra, xử lý và bảo quản sẽ hiển thị sau khi phân tích.*\n\n"
                    '</div>\n'
                    '</div>'
                )
                with gr.Column(scale=10, min_width=0, elem_id="detect-right-col"):
                    diagnosis_output = gr.Markdown(
                        INITIAL_DIAGNOSIS_MD,
                        elem_classes=["diagnosis-container"]
                    )

            img_input.clear(
                fn=lambda: ({"orig": None, "last_result": None, "last_md": None}, INITIAL_DIAGNOSIS_MD),
                outputs=[orig_state, diagnosis_output]
            )

            btn_predict.click(
                fn=run_diagnosis,
                inputs=[img_input, orig_state],
                outputs=[img_input, diagnosis_output, orig_state],
                concurrency_limit=1
            )

        # Tab 2: Handbook & Classes
        with gr.TabItem("Sổ tay bệnh", id="tab_handbook"):
            gr.Markdown("""
### Danh Sách 15 Lớp Bệnh Được Huấn Luyện Trong Mô Hình (ConvNeXt-V2 Advanced CMTL):

| STT | Loại Quả | Tên Lớp Kỹ Thuật | Tên Bệnh Tiếng Việt | Mức Độ |
| :---: | :---: | :--- | :--- | :---: |
| 1 | Xoài | `mango_Anthracnose` | Bệnh thán thư xoài | 🔴 Nguy hiểm |
| 2 | Xoài | `mango_Bacterial_Canker` | Bệnh loét vi khuẩn xoài | 🔴 Nguy hiểm |
| 3 | Xoài | `mango_Healthy` | Xoài khỏe mạnh | 🟢 An toàn |
| 4 | Xoài | `mango_Powdery_Mildew` | Bệnh phấn trắng xoài | 🟡 Trung bình |
| 5 | Xoài | `mango_Scab` | Bệnh vảy nấm ghẻ xoài | 🟡 Trung bình |
| 6 | Xoài | `mango_Sooty_Mould` | Bệnh bồ hóng muội đen xoài | 🟡 Trung bình |
| 7 | Xoài | `mango_Stem_End_Rot` | Bệnh thối đầu cuống quả xoài | 🔴 Nguy hiểm |
| 8 | Cam | `orange_Citrus_Canker` | Bệnh loét vi khuẩn trên cam | 🔴 Nguy hiểm |
| 9 | Cam | `orange_Citrus_Melanose` | Bệnh đốm sẹo gôm đen Melanose | 🟡 Trung bình |
| 10 | Cam | `orange_Healthy` | Cam khỏe mạnh | 🟢 An toàn |
| 11 | Lựu | `pomegranate_Alternaria` | Bệnh đốm thối đen Alternaria | 🔴 Nguy hiểm |
| 12 | Lựu | `pomegranate_Anthracnose` | Bệnh thán thư quả lựu | 🟡 Trung bình |
| 13 | Lựu | `pomegranate_Bacterial_Blight` | Bệnh cháy vi khuẩn trên lựu | 🔴 Nguy hiểm |
| 14 | Lựu | `pomegranate_Cercospora` | Bệnh đốm mắt chim Cercospora | 🟡 Trung bình |
| 15 | Lựu | `pomegranate_Healthy` | Lựu khỏe mạnh | 🟢 An toàn |
            """, elem_id="handbook-content")

def _start_anti_sleep_thread():
    """
    Tầng 2 Anti-Sleep (chỉ chạy trên Render khi có biến RENDER_EXTERNAL_URL):
    Tự động gửi GET /robots.txt (26 bytes) mỗi 8 phút trong khung giờ 06:00 - 23:00 (UTC+7).
    - Không đi qua hàng đợi suy luận Gradio (0% ảnh hưởng inference & giao diện).
    - Sau 23:00 (11h tối) giờ VN tự ngừng để Render ngủ đông và xả sạch RAM mỗi đêm.
    """
    import threading
    import time
    import urllib.request
    from datetime import datetime, timezone, timedelta

    base_url = (os.environ.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
    if not base_url:
        return

    vn_tz = timezone(timedelta(hours=7))

    def _loop():
        time.sleep(60)
        while True:
            try:
                now_vn = datetime.now(vn_tz)
                hm = (now_vn.hour, now_vn.minute)
                if (6, 0) <= hm < (23, 0):
                    ping_url = f"{base_url}/robots.txt"
                    req = urllib.request.Request(
                        ping_url,
                        headers={"User-Agent": "Render-KeepAlive-Internal/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        if resp.status == 200:
                            print(f"[Anti-Sleep] Internal ping OK at {now_vn.strftime('%H:%M')} VN (HTTP 200)", flush=True)
            except Exception as _e:
                print(f"[Anti-Sleep] Ping notice: {_e}", flush=True)
            time.sleep(480)

    threading.Thread(target=_loop, daemon=True, name="AntiSleepKeepAliveThread").start()


CLIENT_UPLOAD_COMPRESS_HEAD = """
<script>
(function () {
    if (window.__fddUploadCompressPatched || typeof window.fetch !== "function") return;
    window.__fddUploadCompressPatched = true;

    const MAX_DIM = 800;
    const JPEG_QUALITY = 0.82;
    const MIN_BYTES_TO_COMPRESS = 120 * 1024;
    const origFetch = window.fetch.bind(window);

    function toJpegName(name) {
        const base = (name && typeof name === "string") ? name : "image.jpg";
        return /\\.[a-z0-9]+$/i.test(base) ? base.replace(/\\.[a-z0-9]+$/i, ".jpg") : base + ".jpg";
    }

    async function decodeImage(blob) {
        if (typeof createImageBitmap === "function") {
            try {
                const bmp = await createImageBitmap(blob);
                return { source: bmp, width: bmp.width, height: bmp.height, cleanup: () => bmp.close && bmp.close() };
            } catch (_) {
                // fallback to HTMLImageElement below
            }
        }
        return await new Promise((resolve, reject) => {
            const url = URL.createObjectURL(blob);
            const img = new Image();
            img.onload = () => resolve({
                source: img,
                width: img.naturalWidth || img.width,
                height: img.naturalHeight || img.height,
                cleanup: () => URL.revokeObjectURL(url)
            });
            img.onerror = (err) => {
                URL.revokeObjectURL(url);
                reject(err);
            };
            img.src = url;
        });
    }

    async function compressImageFile(file) {
        try {
            if (!(file instanceof Blob)) return file;
            const mime = (file.type || "").toLowerCase();
            if (!mime.startsWith("image/") || mime === "image/svg+xml" || mime === "image/gif") return file;
            if (file.size <= MIN_BYTES_TO_COMPRESS) return file;

            const decoded = await decodeImage(file);
            try {
                const w = decoded.width;
                const h = decoded.height;
                if (!w || !h) return file;

                const scale = Math.min(1, MAX_DIM / Math.max(w, h));
                const tw = Math.max(1, Math.round(w * scale));
                const th = Math.max(1, Math.round(h * scale));

                const canvas = document.createElement("canvas");
                canvas.width = tw;
                canvas.height = th;
                const ctx = canvas.getContext("2d");
                if (!ctx) return file;

                ctx.fillStyle = "#ffffff";
                ctx.fillRect(0, 0, tw, th);
                ctx.drawImage(decoded.source, 0, 0, tw, th);

                const jpegBlob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", JPEG_QUALITY));
                canvas.width = 0;
                canvas.height = 0;

                if (!jpegBlob || jpegBlob.size >= file.size) return file;
                return new File([jpegBlob], toJpegName(file.name), {
                    type: "image/jpeg",
                    lastModified: Date.now()
                });
            } finally {
                try { decoded.cleanup(); } catch (_) {}
            }
        } catch (_) {
            return file;
        }
    }

    window.fetch = async function (input, init) {
        try {
            const url = typeof input === "string" ? input : (input && input.url ? input.url : "");
            const method = (init && init.method ? String(init.method) : "GET").toUpperCase();
            if (method === "POST" && url.includes("/upload") && init && init.body instanceof FormData) {
                const newForm = new FormData();
                let changed = false;
                for (const [key, val] of init.body.entries()) {
                    if (val instanceof Blob) {
                        const processed = await compressImageFile(val);
                        if (processed !== val) changed = true;
                        newForm.append(key, processed, processed.name || val.name || "image.jpg");
                    } else {
                        newForm.append(key, val);
                    }
                }
                if (changed) {
                    return origFetch(input, Object.assign({}, init, { body: newForm }));
                }
            }
        } catch (_) {
            // Fallback to original request if anything unexpected happens
        }
        return origFetch(input, init);
    };
})();
</script>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    print(f"[App] Pre-warming model and memory...", flush=True)
    try:
        from inference import warmup_model
        warmup_model()
        import gc
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
    except Exception as _e:
        print(f"[App] Warmup notice: {_e}", flush=True)

    _start_anti_sleep_thread()
    print(f"[App] Starting Gradio web server on 0.0.0.0:{port}...", flush=True)
    demo.queue(default_concurrency_limit=1, max_size=4).launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False,
        theme=gr.themes.Soft(primary_hue="emerald"),
        css=CUSTOM_CSS,
        head=CLIENT_UPLOAD_COMPRESS_HEAD,
    )
