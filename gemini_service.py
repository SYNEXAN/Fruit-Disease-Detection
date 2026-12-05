"""
Module: gemini_service.py
Mục đích: Tích hợp Gemini API dưới góc độ Bác sĩ Nông sản để giải thích
          kết quả chẩn đoán một cách gần gũi, dễ hiểu cho bà con nông dân.
"""

from typing import Optional, Dict, Any, Tuple
from PIL import Image
import numpy as np

import os
from pathlib import Path

# ============================================================
# CẤU HÌNH GEMINI API KEY & MODELS
# Đọc API Key từ .env hoặc biến môi trường hệ thống
# ============================================================
_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _ENV_PATH.is_file():
    try:
        for _line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
    except Exception:
        pass

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# Chuỗi mô hình ưu tiên: 3.5-flash-lite (chính, quota cao) -> 3.1-flash-lite (fallback 1) -> 3.5-flash (fallback 2)
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.1-flash-lite"
PREFERRED_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash"
]

_CACHED_CLIENT = None
_CACHED_KEY = None

def _get_client(api_key: str):
    global _CACHED_CLIENT, _CACHED_KEY
    if _CACHED_CLIENT is None or _CACHED_KEY != api_key:
        from google import genai
        _CACHED_CLIENT = genai.Client(api_key=api_key)
        _CACHED_KEY = api_key
    return _CACHED_CLIENT


def classify_fruit_species_with_gemini(
    image: Any,
    api_key: Optional[str] = None
) -> Optional[Dict[str, str]]:
    """
    Nhận diện ngầm loại trái cây:
    - Thuộc 3 loài hỗ trợ -> {"species": "mango" | "orange" | "pomegranate", "detected_name": ""}
    - Ngoài 3 loài hỗ trợ -> {"species": "other", "detected_name": "<Tên tiếng Việt ngắn gọn>"}
    - Thiếu key / lỗi mạng -> trả về None để fallback về mô hình ConvNeXt-V2 gốc.
    """
    active_key = (
        api_key
        if api_key is not None
        else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or GEMINI_API_KEY)
    ).strip()
    if not active_key:
        return None

    pil_img: Optional[Image.Image] = None
    try:
        if isinstance(image, Image.Image):
            pil_img = image.convert("RGB").copy()
        elif isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image.astype(np.uint8)).convert("RGB")
        else:
            return None

        pil_img.thumbnail((256, 256), Image.Resampling.BILINEAR)

        from google.genai import types
        client = _get_client(active_key)
        prompt = (
            "Identify the main object/fruit in this image.\n"
            "- If it is a mango (xoài), reply EXACTLY: mango\n"
            "- If it is an orange/citrus tangerine (cam/quýt), reply EXACTLY: orange\n"
            "- If it is a pomegranate (lựu), reply EXACTLY: pomegranate\n"
            "- If it is ANY OTHER fruit or NOT a fruit, reply EXACTLY in this format: "
            "other|<short Vietnamese name, e.g. Quả táo, Quả chuối, Quả ổi, Quả thanh long, Không phải trái cây>\n"
            "Output ONLY that single line, nothing else."
        )

        # Chuỗi ưu tiên: 3.5-flash-lite (MINIMAL thinking) -> 3.1-flash-lite (MINIMAL) -> 3.5-flash (thinking_budget=0)
        species_attempts = [
            ("gemini-3.5-flash-lite", types.GenerateContentConfig(
                max_output_tokens=32,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL")
            )),
            ("gemini-3.1-flash-lite", types.GenerateContentConfig(
                max_output_tokens=32,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL")
            )),
            ("gemini-3.5-flash", types.GenerateContentConfig(
                max_output_tokens=32,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0)
            )),
        ]

        for model_name, gen_config in species_attempts:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[pil_img, prompt],
                    config=gen_config
                )
                if response and response.text:
                    raw_line = response.text.strip().splitlines()[0].strip()
                    low = raw_line.lower()
                    if low.startswith("other"):
                        detected_name = ""
                        if "|" in raw_line:
                            detected_name = raw_line.split("|", 1)[1].strip(" .\"'")
                        return {
                            "species": "other",
                            "detected_name": detected_name or "Đối tượng ngoài danh mục hỗ trợ"
                        }
                    for candidate in ("mango", "orange", "pomegranate"):
                        if candidate in low:
                            return {"species": candidate, "detected_name": ""}
            except Exception:
                continue
        return None
    except Exception:
        return None
    finally:
        if pil_img is not None:
            try:
                pil_img.close()
            except Exception:
                pass


def explain_diagnosis_with_gemini(
    gradcam_image: Any,
    best_prediction: Dict[str, Any],
    pathogen_info: Dict[str, Any],
    disease_info: Dict[str, Any],
    api_key: Optional[str] = None
) -> Dict[str, str]:
    """
    Đóng vai trò Bác sĩ Cây trồng, giải thích kết quả và đưa ra lời khuyên thực tế.
    
    Returns:
        Dict gồm:
            - "explanation": Đoạn giải thích ngắn gọn để hiển thị ngay dưới nhãn Đối tượng.
            - "advice": Hướng dẫn điều kiện phát sinh và cách xử lý thực tế cho nhà nông.
    """
    active_key = (GEMINI_API_KEY if api_key is None else api_key).strip()

    vn_name = best_prediction.get("vn_name", "Không xác định")
    fruit = disease_info.get("fruit", "Trái cây")
    percentage = best_prediction.get("percentage", "N/A")
    class_name = best_prediction.get("class", "")
    is_healthy = "healthy" in class_name.lower()
    
    loai_tac_nhan = pathogen_info.get("loai", "Chưa phân loại")
    tac_nhan_list = [tn.strip() for tn in pathogen_info.get("tac_nhan", []) if tn.strip()]
    has_specific_pathogen = len(tac_nhan_list) > 0
    tac_nhan_formatted = ", ".join([f"*{tn}*" for tn in tac_nhan_list]) if has_specific_pathogen else ""
    tac_nhan_str = ", ".join(tac_nhan_list) if has_specific_pathogen else "Không có tác nhân cụ thể"
    ghi_chu = pathogen_info.get("ghi_chu", "")

    # Xác định mức độ phân loại chuẩn theo Tiếng Việt: An toàn / Trung bình / Nguy hiểm
    raw_status = str(disease_info.get("status", "")).lower()
    raw_severity = str(disease_info.get("severity", "")).lower()
    if is_healthy or raw_status == "healthy" or "an toàn" in raw_severity or "không" in raw_severity:
        phan_loai_tab3 = "An toàn"
    elif raw_status == "danger" or "cao" in raw_severity or "nguy hiểm" in raw_severity:
        phan_loai_tab3 = "Nguy hiểm"
    else:
        phan_loai_tab3 = "Trung bình"

    # Trường hợp 1: Không có API Key -> Trả về nội dung mặc định dễ hiểu
    if not active_key:
        return _get_default_farmer_fallback(
            vn_name=vn_name,
            fruit=fruit,
            is_healthy=is_healthy,
            phan_loai_tab3=phan_loai_tab3,
            has_specific_pathogen=has_specific_pathogen,
            tac_nhan_formatted=tac_nhan_formatted,
            loai_tac_nhan=loai_tac_nhan
        )

    # Chuyển đổi định dạng ảnh sang PIL.Image & tối ưu dung lượng payload (thumbnail max 384px)
    pil_img: Optional[Image.Image] = None
    if gradcam_image is not None:
        try:
            if isinstance(gradcam_image, Image.Image):
                pil_img = gradcam_image.copy()
            elif isinstance(gradcam_image, np.ndarray):
                pil_img = Image.fromarray(gradcam_image.astype(np.uint8))

            if pil_img is not None:
                # Thu nhỏ ảnh 256x256 để tiết kiệm RAM tối đa cho container 512MB
                pil_img.thumbnail((256, 256), Image.Resampling.BILINEAR)
        except Exception as e:
            print(f"[GeminiService] Cảnh báo chuyển đổi/nén ảnh: {e}")

    # Nhiệt độ tham khảo chuẩn theo từng loại quả
    temp_guide = {
        "Táo": "1°C - 3°C, độ ẩm 85% - 90%",
        "Xoài": "12°C - 13°C, độ ẩm 85% - 90% (tránh dưới 10°C làm thâm da)",
        "Ổi": "8°C - 10°C, độ ẩm 85% - 90%",
        "Lựu": "5°C - 7°C, độ ẩm 90% - 95%"
    }.get(fruit, "kho mát 8°C - 12°C, độ ẩm 85% - 90%")

    # Chỉ dẫn Phần 2: Tác nhân gây bệnh (Văn xuôi tự nhiên, không gạch đầu dòng)
    if is_healthy:
        phan_2_instruction = """[PHẦN 2: PHÂN TÍCH TÁC NHÂN GÂY BỆNH]
(Viết đúng 1 câu ngắn gọn xác nhận: Bề mặt vỏ quả nguyên vẹn, tế bào biểu bì phát triển tốt, không ghi nhận dấu hiệu xâm nhiễm của các loài nấm bệnh hay vi khuẩn.)"""
    elif has_specific_pathogen:
        phan_2_instruction = f"""[PHẦN 2: PHÂN TÍCH TÁC NHÂN GÂY BỆNH]
(Viết 1 đoạn văn xuôi tự nhiên 2 - 3 câu, TUYỆT ĐỐI KHÔNG dùng gạch đầu dòng: BẮT BUỘC phải đề cập trực tiếp tên khoa học cụ thể {tac_nhan_formatted} thuộc nhóm {loai_tac_nhan} ngay trong câu mở đầu của đoạn văn, sau đó phân tích cụ thể con đường xâm nhập và lây lan của chính tác nhân này trên quả {fruit}.)"""
    else:
        phan_2_instruction = f"""[PHẦN 2: PHÂN TÍCH TÁC NHÂN GÂY BỆNH]
(Viết 1 đoạn văn xuôi tự nhiên 2 - 3 câu, TUYỆT ĐỐI KHÔNG dùng gạch đầu dòng: Trình bày tự nhiên về nhóm tác nhân {loai_tac_nhan.lower()} gây hại thường gặp trên quả {fruit} và phân tích con đường lây lan của mầm bệnh qua nước mưa, gió hoặc độ ẩm cao. TUYỆT ĐỐI KHÔNG nhắc đến cơ sở dữ liệu hay máy móc.)"""

    # Chỉ dẫn Phần 3: Đề xuất xử lý
    if is_healthy:
        phan_3_instruction = f"""[PHẦN 3: ĐỀ XUẤT XỬ LÝ]
Yêu cầu trình bày chính xác theo dạng gạch đầu dòng in đậm như sau:
- **Phân loại**: An toàn
- **Điều chỉnh bảo quản**: (Viết 1 câu: Nêu mức nhiệt độ chuẩn {temp_guide} và độ ẩm phù hợp cho quả {fruit} để giữ quả tươi ngon lâu nhất, hạn chế đọng nước và tổn thương cơ học.)"""
    else:
        phan_3_instruction = f"""[PHẦN 3: ĐỀ XUẤT XỬ LÝ]
Yêu cầu trình bày chính xác theo dạng gạch đầu dòng in đậm như sau:
- **Phân loại**: {phan_loai_tab3}
- **Cách ly tạm thời**: (Viết 1 câu: Hướng dẫn cách ly quả {fruit} bị {vn_name} ra khỏi lô trái cây khỏe mạnh để hạn chế nguy cơ lây nhiễm chéo.)
- **Kiểm tra bổ sung**: (Viết 1 câu: Hướng dẫn quan sát mức độ lan rộng của vết bệnh {vn_name}, kiểm tra độ mềm, tình trạng thối và các dấu hiệu bất thường khác trên quả {fruit}.)
- **Điều chỉnh bảo quản**: (Viết 1 câu: Nêu nhiệt độ {temp_guide} và độ ẩm phù hợp cho {fruit}, lưu ý cách giữ vỏ ráo thoáng, hạn chế đọng nước và tổn thương cơ học.)
- **Chuyển kiểm định khi cần**: (Viết 1 câu: Nêu rõ nếu vết bệnh thối sâu, lan rộng hoặc nghi ngờ mầm bệnh nguy hiểm thì chuyển mẫu đến bộ phận kiểm định chuyên môn.)"""

    prompt_text = f"""Bạn là một Bác sĩ Cây trồng (Bác sĩ Nông sản) giàu kinh nghiệm thực tế, đang trực tiếp thăm khám và tư vấn cho bà con nông dân.
Hình ảnh đính kèm là hình ảnh quả nông sản được khoanh vùng màu đỏ, cam, vàng làm nổi bật các dấu hiệu tổn thương trên vỏ (hoặc bao phủ đều màu nếu quả khỏe mạnh).

Thông tin chẩn đoán:
- Đối tượng quả: {fruit}
- Tình trạng: {vn_name} (Độ tin cậy: {percentage})
- Mức độ bệnh (theo sổ tay phân loại Tab 3): {phan_loai_tab3}
- Tác nhân từ cơ sở dữ liệu: {tac_nhan_str} ({loai_tac_nhan})
{f"- Ghi chú thêm: {ghi_chu}" if ghi_chu else ""}

CÁC NGUYÊN TẮC BẮT BUỘC:
1. KHÔNG viết lời chào hỏi. Bắt đầu ngay vào nội dung.
2. TUYỆT ĐỐI KHÔNG sử dụng các thuật ngữ kỹ thuật máy móc như: "Grad-CAM", "EfficientNet-B0", "mô hình AI", "mạng nơ-ron", "bản đồ nhiệt", "cơ sở dữ liệu".
3. VIẾT THẬT NGẮN GỌN, SÚC TÍCH, đi thẳng vào trọng tâm.
4. Trình bày chính xác theo đúng 3 phần được phân tách bằng thẻ đánh dấu bên dưới:

[PHẦN 1: GIẢI THÍCH KẾT QUẢ]
(Chỉ viết 1 - 2 câu: Vùng khoanh màu đỏ/vàng trên vỏ chỉ ra triệu chứng gì; vì sao nhận định quả đang trong tình trạng {vn_name}.)

{phan_2_instruction}

{phan_3_instruction}"""

    raw_response = None
    last_error = None

    try:
        from google.genai import types
        client = _get_client(active_key)
        contents = [pil_img, prompt_text] if pil_img is not None else [prompt_text]

        # Chuỗi ưu tiên: 3.5-flash-lite (MINIMAL thinking) -> 3.1-flash-lite (MINIMAL) -> 3.5-flash (thinking_budget=0)
        explain_attempts = [
            ("gemini-3.5-flash-lite", types.GenerateContentConfig(
                max_output_tokens=700,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL")
            )),
            ("gemini-3.1-flash-lite", types.GenerateContentConfig(
                max_output_tokens=700,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL")
            )),
            ("gemini-3.5-flash", types.GenerateContentConfig(
                max_output_tokens=700,
                temperature=0.2,
                thinking_config=types.ThinkingConfig(thinking_budget=0)
            )),
        ]

        for model_name, gen_config in explain_attempts:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=gen_config
                )
                if response and response.text:
                    raw_response = response.text.strip()
                    break
            except Exception as model_err:
                last_error = model_err
                print(f"[GeminiService] Thử model {model_name} thất bại: {model_err}")
                continue

    except Exception as general_err:
        last_error = general_err
        print(f"[GeminiService] Lỗi kết nối Google GenAI: {general_err}")
    finally:
        if pil_img is not None:
            try:
                pil_img.close()
            except Exception:
                pass

    if raw_response:
        explanation, pathogen_analysis, advice = _parse_farmer_response(
            raw_response,
            is_healthy=is_healthy,
            phan_loai_tab3=phan_loai_tab3,
            has_specific_pathogen=has_specific_pathogen,
            tac_nhan_list=tac_nhan_list,
            tac_nhan_formatted=tac_nhan_formatted,
            loai_tac_nhan=loai_tac_nhan
        )
        return {"explanation": explanation, "pathogen_analysis": pathogen_analysis, "advice": advice}

    return _get_default_farmer_fallback(
        vn_name=vn_name,
        fruit=fruit,
        is_healthy=is_healthy,
        phan_loai_tab3=phan_loai_tab3,
        has_specific_pathogen=has_specific_pathogen,
        tac_nhan_formatted=tac_nhan_formatted,
        loai_tac_nhan=loai_tac_nhan
    )


def _parse_farmer_response(
    text: str,
    is_healthy: bool,
    phan_loai_tab3: str = "Nguy hiểm",
    has_specific_pathogen: bool = False,
    tac_nhan_list: Optional[list] = None,
    tac_nhan_formatted: str = "",
    loai_tac_nhan: str = "Vi nấm"
) -> Tuple[str, str, str]:
    """Tách 3 phần: giải thích kết quả, phân tích tác nhân và đề xuất xử lý từ câu trả lời của Gemini."""
    p1_tag = "[PHẦN 1: GIẢI THÍCH KẾT QUẢ]"
    p2_tag = "[PHẦN 2: PHÂN TÍCH TÁC NHÂN GÂY BỆNH]"
    p3_tag = "[PHẦN 3: ĐỀ XUẤT XỬ LÝ]"

    explanation = ""
    pathogen_analysis = ""
    advice = ""

    if p1_tag in text and p2_tag in text and p3_tag in text:
        parts_1 = text.split(p2_tag)
        explanation = parts_1[0].replace(p1_tag, "").strip()
        parts_2 = parts_1[1].split(p3_tag)
        pathogen_analysis = parts_2[0].strip()
        advice = parts_2[1].strip()
    elif p1_tag in text and p2_tag in text:
        parts = text.split(p2_tag)
        explanation = parts[0].replace(p1_tag, "").strip()
        pathogen_analysis = parts[1].strip()
    elif p1_tag in text and p3_tag in text:
        parts = text.split(p3_tag)
        explanation = parts[0].replace(p1_tag, "").strip()
        advice = parts[1].strip()
    else:
        explanation = text.strip()

    # Dọn dẹp nếu có lời chào sót lại
    for greeting in ["Chào bạn,", "Chào bà con,", "Xin chào,"]:
        if explanation.startswith(greeting):
            explanation = explanation[len(greeting):].strip()

    # Chuẩn hóa advice thành dạng bullet point in đậm nếu có dính số thứ tự
    if advice:
        import re
        # Chuyển đổi các định dạng số: "1. Phân loại:" -> "- **Phân loại**:"
        advice = re.sub(r'^\s*1\.\s*(?:\*\*)?Phân loại(?:\*\*)?:?\s*', '- **Phân loại**: ', advice, flags=re.MULTILINE)
        advice = re.sub(r'^\s*2\.\s*(?:\*\*)?Cách ly tạm thời(?:\*\*)?:?\s*\n?', '- **Cách ly tạm thời**: ', advice, flags=re.MULTILINE)
        advice = re.sub(r'^\s*3\.\s*(?:\*\*)?Kiểm tra bổ sung(?:\*\*)?:?\s*\n?', '- **Kiểm tra bổ sung**: ', advice, flags=re.MULTILINE)
        advice = re.sub(r'^\s*4\.\s*(?:\*\*)?Điều chỉnh bảo quản(?:\*\*)?:?\s*\n?', '- **Điều chỉnh bảo quản**: ', advice, flags=re.MULTILINE)
        advice = re.sub(r'^\s*5\.\s*(?:\*\*)?Chuyển kiểm định khi cần(?:\*\*)?:?\s*\n?', '- **Chuyển kiểm định khi cần**: ', advice, flags=re.MULTILINE)
        # Nếu dòng nào có số thứ tự dạng 2. Điều chỉnh bảo quản
        advice = re.sub(r'^\s*2\.\s*(?:\*\*)?Điều chỉnh bảo quản(?:\*\*)?:?\s*\n?', '- **Điều chỉnh bảo quản**: ', advice, flags=re.MULTILINE)

    if not advice:
        temp_guide = {
            "Táo": "1°C - 3°C, độ ẩm 85% - 90%",
            "Xoài": "12°C - 13°C, độ ẩm 85% - 90%",
            "Ổi": "8°C - 10°C, độ ẩm 85% - 90%",
            "Lựu": "5°C - 7°C, độ ẩm 90% - 95%"
        }.get(fruit, "kho mát 8°C - 12°C, độ ẩm 85% - 90%")

        if is_healthy:
            advice = f"""- **Phân loại**: An toàn
- **Điều chỉnh bảo quản**: Bảo quản {fruit} ở điều kiện {temp_guide}, tránh ánh nắng trực tiếp và hạn chế đọng nước để giữ quả tươi ngon lâu nhất."""
        else:
            advice = f"""- **Phân loại**: {phan_loai_tab3}
- **Cách ly tạm thời**: Tách ngay những quả {fruit} có vết bệnh khỏi lô hàng để ngăn bào tử lây nhiễm chéo sang các quả khỏe mạnh.
- **Kiểm tra bổ sung**: Quan sát kỹ độ lan rộng của vết {vn_name}, kiểm tra độ mềm của thịt quả xung quanh vết thương để đánh giá mức độ thối.
- **Điều chỉnh bảo quản**: Duy trì điều kiện {temp_guide}, giữ bề mặt quả khô ráo và kho chứa thông thoáng để ức chế nấm phát triển.
- **Chuyển kiểm định khi cần**: Nếu vết bệnh ăn sâu vào thịt quả hoặc xuất hiện trên diện rộng của lô hàng, chuyển mẫu đến bộ phận kiểm định chuyên môn để xử lý kịp thời."""

    if not pathogen_analysis:
        if is_healthy:
            pathogen_analysis = "Bề mặt vỏ quả nguyên vẹn, tế bào biểu bì phát triển tốt, không ghi nhận dấu hiệu xâm nhiễm của các loài nấm bệnh hay vi khuẩn."
        elif has_specific_pathogen:
            pathogen_analysis = f"Bệnh do {loai_tac_nhan.lower()} {tac_nhan_formatted} tấn công vào mô vỏ quả. Bào tử mầm bệnh lây lan mạnh qua nước mưa, gió và phát triển nhanh khi gặp điều kiện độ ẩm cao."
        else:
            pathogen_analysis = f"Bệnh do các loài {loai_tac_nhan.lower()} gây hại tấn công vào lớp vỏ quả. Bào tử nấm phát tán mạnh qua nước mưa, gió và lây lan nhanh khi gặp điều kiện nóng ẩm cao."
    else:
        # Sanity check: Nếu có tên cụ thể trong CSDL mà câu trả lời chưa nhắc tới tên nào, ghép tự nhiên vào đầu câu
        if has_specific_pathogen and tac_nhan_list:
            found_any = any(tn.lower() in pathogen_analysis.lower() for tn in tac_nhan_list)
            if not found_any:
                pathogen_analysis = f"Bệnh do {loai_tac_nhan.lower()} {tac_nhan_formatted} gây hại. {pathogen_analysis}"

    return explanation, pathogen_analysis, advice


def _get_default_farmer_fallback(
    vn_name: str,
    fruit: str,
    is_healthy: bool,
    phan_loai_tab3: str = "Nguy hiểm",
    has_specific_pathogen: bool = False,
    tac_nhan_formatted: str = "",
    loai_tac_nhan: str = "Vi nấm"
) -> Dict[str, str]:
    """Nội dung mặc định theo văn phong bác sĩ cây trồng khi chưa có API Key hoặc mất mạng."""
    temp_guide = {
        "Táo": "1°C - 3°C, độ ẩm 85% - 90%",
        "Xoài": "12°C - 13°C, độ ẩm 85% - 90%",
        "Ổi": "8°C - 10°C, độ ẩm 85% - 90%",
        "Lựu": "5°C - 7°C, độ ẩm 90% - 95%"
    }.get(fruit, "kho mát 8°C - 12°C, độ ẩm 85% - 90%")

    if is_healthy:
        explanation = f"Vùng sáng trên ảnh bao phủ đều bề mặt quả, vỏ căng bóng mịn màng, không phát hiện vết thâm nám hay dấu vết nấm bệnh bất thường. Quả phát triển tốt và đạt tiêu chuẩn chất lượng."
        pathogen_analysis = "Bề mặt vỏ quả lành lặn, tế bào biểu bì nguyên vẹn, không có sự xâm nhiễm của các loài vi nấm hay vi khuẩn gây hại."
        advice = f"""- **Phân loại**: An toàn
- **Điều chỉnh bảo quản**: Bảo quản {fruit} ở điều kiện {temp_guide}, tránh ánh nắng trực tiếp và hạn chế đọng nước để giữ quả tươi ngon lâu nhất."""
    else:
        explanation = f"Vùng khoanh màu đỏ/vàng trên vỏ quả đang chỉ ra các vết thâm đốm hoặc vùng mô tổn thương đặc trưng của **{vn_name}**. Những vết này làm hỏng lớp vỏ ngoài và dễ làm thịt quả bên trong bị thối nhũn."
        if has_specific_pathogen:
            pathogen_analysis = f"Bệnh do {loai_tac_nhan.lower()} {tac_nhan_formatted} tấn công vào mô vỏ quả. Bào tử mầm bệnh phát tán mạnh qua nước mưa, gió hoặc vết thương cơ học và lây lan nhanh trong điều kiện độ ẩm cao."
        else:
            pathogen_analysis = f"Bệnh do các loài {loai_tac_nhan.lower()} gây hại tấn công vào lớp vỏ quả. Bào tử nấm phát tán mạnh qua nước mưa, gió và lây lan nhanh khi gặp điều kiện nóng ẩm cao."

        advice = f"""- **Phân loại**: {phan_loai_tab3}
- **Cách ly tạm thời**: Tách ngay những quả {fruit} có vết bệnh khỏi lô hàng để ngăn bào tử lây nhiễm chéo sang các quả khỏe mạnh.
- **Kiểm tra bổ sung**: Quan sát kỹ độ lan rộng của vết {vn_name}, kiểm tra độ mềm của thịt quả xung quanh vết thương để đánh giá mức độ thối.
- **Điều chỉnh bảo quản**: Duy trì điều kiện {temp_guide}, giữ bề mặt quả khô ráo và kho chứa thông thoáng để ức chế nấm phát triển.
- **Chuyển kiểm định khi cần**: Nếu vết bệnh ăn sâu vào thịt quả hoặc xuất hiện trên diện rộng của lô hàng, chuyển mẫu đến bộ phận kiểm định chuyên môn để xử lý kịp thời."""

    return {"explanation": explanation, "pathogen_analysis": pathogen_analysis, "advice": advice}
