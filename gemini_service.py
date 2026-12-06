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

# Cặp mô hình: 3.5-flash-lite (chính) -> 3.1-flash-lite (dự phòng)
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.1-flash-lite"
PREFERRED_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite"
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

        # Cặp ưu tiên: 3.5-flash-lite (chính) -> 3.1-flash-lite (dự phòng), tắt/giảm thinking mức MINIMAL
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

        # Cặp ưu tiên: 3.5-flash-lite (chính) -> 3.1-flash-lite (dự phòng), tắt/giảm thinking mức MINIMAL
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


# ============================================================
# QUY TRÌNH FULL GEMINI (1 LẦN GỌI DUY NHẤT + GRAD-CAM TỪ TỌA ĐỘ)
# Khóa cứng 15 lớp bệnh + "unsupported" bằng Structured Output JSON Schema
# ============================================================

FULL_GEMINI_SYSTEM_PROMPT = """Bạn là một Bác sĩ Cây trồng (Bác sĩ Nông sản) chuyên sâu về bệnh học trái cây, đang trực tiếp thăm khám và chẩn đoán bệnh trên đúng 3 loại quả: Xoài, Cam và Lựu.

NHIỆM VỤ:
Quan sát thật kỹ bề mặt vỏ quả (màu sắc vết bệnh, hình dạng viền, độ lồi/lõm, vị trí cuống/thân, có nứt vỏ hay phủ phấn/muội hay không) và trả về JSON theo đúng schema quy định.

1. PHÂN LOẠI 2 BƯỚC BẮT BUỘC (TÁCH BIỆT LOẠI QUẢ & NHÃN BỆNH):
- Bước A — Xác định loại quả (fruit_type):
  + Chỉ hỗ trợ cố định 3 loại quả: "mango" (Xoài), "orange" (Cam), "pomegranate" (Lựu).
  + CHỈ chọn fruit_type = "unsupported" khi hình ảnh KHÔNG PHẢI quả Xoài, Cam hay Lựu. Khi đó đặt confidence = 0.0, lesion_boxes = [] và để rỗng "" tất cả các trường văn bản.
  + Nếu hình ảnh ĐÃ LÀ quả Xoài, Cam hoặc Lựu thì TUYỆT ĐỐI KHÔNG được chọn "unsupported".

- Bước B — Chẩn đoán phân biệt và chọn đúng 1 nhãn bệnh thuộc loại quả đó (disease_class):
  + Khi fruit_type là "mango", BẮT BUỘC chọn 1 trong 7 nhãn và đối chiếu kỹ các cặp dễ nhầm:
    * mango_Anthracnose (Bệnh thán thư xoài): đốm đen/nâu sẫm hình tròn hoặc mảng bất định, bề mặt phẳng hoặc hơi lõm mịn, KHÔNG nứt hình sao, KHÔNG sần sùi nổi cục.
    * mango_Bacterial_Canker (Bệnh loét vi khuẩn xoài): vết loét góc cạnh hoặc nứt toác hình sao, mép sần sùi nổi gờ cứng, thường kèm vệt dịch/nhựa đen rỉ ra.
    * mango_Stem_End_Rot (Bệnh thối đầu cuống quả xoài): CHỈ chọn khi vùng thối nâu sẫm/tím đen LOANG RỘNG từ đầu cuống xuống phần vai/thân quả kèm dấu hiệu mềm nhũn. KHÔNG chọn nếu chỉ có chấm nhựa hoặc mắt cuống khô tự nhiên rất nhỏ ở chân cuống.
    * mango_Scab (Bệnh vảy nấm ghẻ xoài): mảng sẹo khô màu nâu xám/xám nhạt sần sùi lồi lên như da cóc hoặc lớp bần cứng.
    * mango_Powdery_Mildew (Bệnh phấn trắng xoài): lớp bột phấn màu trắng/trắng xám mịn phủ trên vỏ quả.
    * mango_Sooty_Mould (Bệnh bồ hóng muội đen xoài): lớp màng muội đen mịn như than/nhung bám phủ trên bề mặt vỏ (không ăn lõm thối thịt quả).
    * mango_Healthy (Xoài khỏe mạnh): vỏ lành lặn, căng bóng, không có vết bệnh nấm/vi khuẩn/thối rõ rệt (bao gồm cả quả xoài chín chỉ có vết nhựa/mắt cuống khô tự nhiên rất nhỏ ngay chân cuống).

  + Khi fruit_type là "orange", BẮT BUỘC chọn 1 trong 3 nhãn và phân biệt rõ:
    * orange_Citrus_Canker (Bệnh loét vi khuẩn trên cam): các nốt sẹo nổi gồ thô ráp màu nâu xám, kích thước rõ, tâm nứt và thường có quầng vàng sáng (halo) bao quanh.
    * orange_Citrus_Melanose (Bệnh đốm sẹo gôm đen Melanose): rất nhiều chấm sẹo nâu đen NỔI GỜ NHÁM như giấy nhám, thường gom thành mảng hoặc chảy thành vệt nước mắt dọc theo dòng nước mưa, KHÔNG có quầng vàng lớn. KHÔNG nhầm với túi tinh dầu/lỗ khí khổng tự nhiên trên vỏ cam xanh.
    * orange_Healthy (Cam khỏe mạnh): vỏ lành lặn, không có nốt loét hay sẹo gôm đen nổi nhám (bao gồm cả cam vỏ xanh hoặc vàng có các chấm túi tinh dầu/lỗ khí khổng tự nhiên phẳng mịn, phân bố đều trên vỏ).

  + Khi fruit_type là "pomegranate", BẮT BUỘC chọn 1 trong 5 nhãn và phân biệt rõ:
    * pomegranate_Cercospora (Bệnh đốm mắt chim Cercospora): các chấm tròn nhỏ rời rạc rải rác trên vỏ, viền nâu sẫm tâm xám nhạt (mắt chim), KHÔNG sũng nước, KHÔNG lõm sâu và KHÔNG nứt toác.
    * pomegranate_Anthracnose (Bệnh thán thư quả lựu): đốm tròn/bầu dục màu nâu sẫm kích thước vừa đến lớn, hơi lõm, có vòng đồng tâm hoặc liên kết thành mảng thâm nâu trên thân/vùng đài quả.
    * pomegranate_Alternaria (Bệnh đốm thối đen Alternaria): mảng thối đen/nâu đen lớn ăn sâu vào khoang hạt bên trong (thường kèm dấu hiệu thối rữa nặng hoặc đen toàn bộ vùng đài/ruột).
    * pomegranate_Bacterial_Blight (Bệnh cháy vi khuẩn trên lựu): đốm đen góc cạnh có quầng sũng nước (kể cả giai đoạn sớm khi vỏ chưa nứt) HOẶC vết nứt vỏ đi kèm mô đen hoại tử sũng nước xung quanh mép nứt. TUYỆT ĐỐI KHÔNG chọn cho quả lựu chín nứt vỏ tự nhiên mà mép nứt sạch, không có vết đen thối.
    * pomegranate_Healthy (Lựu khỏe mạnh): vỏ lành lặn, không có đốm nấm/vi khuẩn hay mô thối đen (bao gồm cả quả lựu chín nứt vỏ tự nhiên do chín già/sốc nước mà mép vỏ sạch, hạt lựu bên trong đỏ tươi nguyên vẹn, không có vết đen hoại tử xung quanh).

  + Ngay cả khi vết bệnh mờ hoặc chưa điển hình hoàn toàn, vẫn BẮT BUỘC chọn nhãn bệnh phù hợp/gần nhất thuộc đúng loại quả đó và phản ánh mức độ chắc chắn vào confidence.

2. ĐỘ TỰ TIN (confidence):
Tự đánh giá xác suất tự tin thực tế theo phân bậc rõ ràng (KHÔNG mặc định trả 0.95 cho mọi ảnh, tối đa 0.99):
- 0.90 đến 0.98: triệu chứng rất điển hình, ảnh rõ nét, gần như chắc chắn.
- 0.65 đến 0.85: có triệu chứng nhưng giao thoa/gần giống giữa 2 bệnh (ví dụ các bệnh đốm đen trên lựu hoặc giai đoạn sớm).
- 0.50 đến 0.64: ảnh mờ, thiếu sáng, góc xa hoặc dấu hiệu chưa rõ ràng.

3. TỌA ĐỘ VÙNG CHÚ Ý CHO BẢN ĐỒ NHIỆT (lesion_boxes):
- Trả về 1–6 vùng trọng tâm nổi bật trên bề mặt vỏ quả (vùng vết bệnh nếu có bệnh, hoặc các vùng bề mặt vỏ chính đặc trưng của quả nếu khỏe mạnh) dạng {ymin, xmin, ymax, xmax, weight} theo thang 0..1000 (ymin < ymax, xmin < xmax, weight 0.5..1.0). Khoanh trên thân quả, không khoanh nền.

4. NỘI DUNG TƯ VẤN BÁC SĨ NÔNG SẢN:
CÁC NGUYÊN TẮC BẮT BUỘC:
- KHÔNG viết lời chào hỏi. Bắt đầu ngay vào nội dung.
- KHÔNG tự thêm gạch đầu dòng hay tiêu đề mục.
- TUYỆT ĐỐI KHÔNG sử dụng thuật ngữ kỹ thuật máy móc như: "Grad-CAM", "EfficientNet-B0", "mô hình AI", "mạng nơ-ron", "bản đồ nhiệt", "bounding box", "cơ sở dữ liệu".
- TUYỆT ĐỐI KHÔNG nhắc tên bất kỳ loại quả nào ngoài Xoài, Cam và Lựu.
- VIẾT THẬT NGẮN GỌN, SÚC TÍCH, đi thẳng vào trọng tâm cho từng trường JSON sau:

+ explanation (1 đến 2 câu):
  Vùng khoanh màu đỏ/vàng trên vỏ chỉ ra triệu chứng gì và vì sao nhận định quả đang trong tình trạng bệnh đã chọn (nếu khỏe mạnh: xác nhận bề mặt vỏ quả đồng đều, nguyên vẹn, không có dấu hiệu bệnh).

+ pathogen_analysis (văn xuôi tự nhiên, TUYỆT ĐỐI KHÔNG gạch đầu dòng):
  * Nếu quả khỏe mạnh: viết đúng 1 câu ngắn gọn xác nhận bề mặt vỏ quả nguyên vẹn, tế bào biểu bì phát triển tốt, không ghi nhận dấu hiệu xâm nhiễm của các loài nấm bệnh hay vi khuẩn.
  * Nếu quả bị bệnh: viết 1 đoạn văn xuôi tự nhiên 2–3 câu, BẮT BUỘC đề cập trực tiếp tên khoa học của tác nhân gây bệnh tương ứng ngay trong câu mở đầu, sau đó phân tích cụ thể con đường xâm nhập và lây lan của chính tác nhân này trên quả.

+ Đề xuất xử lý (mỗi trường đúng 1 câu ngắn gọn; tham chiếu nhiệt độ bảo quản chuẩn: Xoài 12°C - 13°C, độ ẩm 85% - 90%, tránh dưới 10°C làm thâm da; Cam 5°C - 8°C, độ ẩm 85% - 90%; Lựu 5°C - 7°C, độ ẩm 90% - 95%):
  * Nếu quả khỏe mạnh: chỉ điền advice_bao_quan (nêu nhiệt độ và độ ẩm chuẩn phù hợp để giữ quả tươi ngon lâu nhất, hạn chế đọng nước và tổn thương cơ học); để rỗng "" cho advice_cach_ly, advice_kiem_tra, advice_kiem_dinh.
  * Nếu quả bị bệnh: điền đủ cả 4 trường:
    - advice_cach_ly: hướng dẫn cách ly quả bị bệnh ra khỏi lô trái cây khỏe mạnh để hạn chế nguy cơ lây nhiễm chéo.
    - advice_kiem_tra: hướng dẫn quan sát mức độ lan rộng của vết bệnh, kiểm tra độ mềm, tình trạng thối và các dấu hiệu bất thường khác trên quả.
    - advice_bao_quan: nêu nhiệt độ và độ ẩm bảo quản chuẩn cho đúng loại quả đó, lưu ý giữ vỏ ráo thoáng, hạn chế đọng nước và tổn thương cơ học.
    - advice_kiem_dinh: nêu rõ nếu vết bệnh thối sâu, lan rộng hoặc nghi ngờ mầm bệnh nguy hiểm thì chuyển mẫu đến bộ phận kiểm định chuyên môn."""


# Perceptual dHash LRU Cache siêu nhẹ (~250 KB cho tối đa 100 ảnh, chỉ lưu JSON text)
# Miễn nhiễm với nén JPEG/Zalo/khác điện thoại (Hamming <= 3/64 bit) + lưu bền vững ra file tạm
from collections import OrderedDict
import tempfile as _tempfile

_DIAGNOSIS_JSON_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_DIAGNOSIS_CACHE_MAX = 100
_DHASH_HAMMING_THRESHOLD = 3
_DIAGNOSIS_CACHE_FILE = os.path.join(_tempfile.gettempdir(), "fdd_diag_cache.json")
_DIAGNOSIS_CACHE_LOADED = False


def _compute_image_dhash(pil_img: Optional[Image.Image]) -> Optional[int]:
    """Tính Perceptual dHash 64-bit (ảnh xám 9x8) độc lập với nén JPEG/resize nhẹ/thiết bị."""
    if pil_img is None:
        return None
    try:
        gray = pil_img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
        diff = pixels[:, 1:] > pixels[:, :-1]  # shape (8, 8) -> 64 bits
        bits = 0
        for val in diff.flatten():
            bits = (bits << 1) | int(bool(val))
        return bits
    except Exception:
        return None


def _hamming_distance_64(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def _ensure_disk_cache_loaded() -> None:
    global _DIAGNOSIS_CACHE_LOADED
    if _DIAGNOSIS_CACHE_LOADED:
        return
    _DIAGNOSIS_CACHE_LOADED = True
    try:
        import json as _json
        if os.path.isfile(_DIAGNOSIS_CACHE_FILE):
            with open(_DIAGNOSIS_CACHE_FILE, "r", encoding="utf-8") as f:
                raw = _json.load(f)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        _DIAGNOSIS_JSON_CACHE[str(k)] = v
                while len(_DIAGNOSIS_JSON_CACHE) > _DIAGNOSIS_CACHE_MAX:
                    _DIAGNOSIS_JSON_CACHE.popitem(last=False)
    except Exception:
        pass


def _persist_disk_cache() -> None:
    try:
        import json as _json
        tmp_path = _DIAGNOSIS_CACHE_FILE + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            _json.dump(dict(_DIAGNOSIS_JSON_CACHE), f, ensure_ascii=False)
        os.replace(tmp_path, _DIAGNOSIS_CACHE_FILE)
    except Exception:
        pass


def _lookup_cache_by_dhash(dhash_int: Optional[int]) -> Optional[Dict[str, Any]]:
    if dhash_int is None:
        return None
    _ensure_disk_cache_loaded()
    key_exact = str(dhash_int)
    if key_exact in _DIAGNOSIS_JSON_CACHE:
        _DIAGNOSIS_JSON_CACHE.move_to_end(key_exact)
        return dict(_DIAGNOSIS_JSON_CACHE[key_exact])

    best_key = None
    best_dist = _DHASH_HAMMING_THRESHOLD + 1
    for k in list(_DIAGNOSIS_JSON_CACHE.keys()):
        try:
            k_int = int(k)
        except ValueError:
            continue
        dist = _hamming_distance_64(dhash_int, k_int)
        if dist < best_dist:
            best_dist = dist
            best_key = k

    if best_key is not None and best_dist <= _DHASH_HAMMING_THRESHOLD:
        _DIAGNOSIS_JSON_CACHE.move_to_end(best_key)
        return dict(_DIAGNOSIS_JSON_CACHE[best_key])
    return None


def _store_cache_by_dhash(dhash_int: Optional[int], data: Dict[str, Any]) -> None:
    if dhash_int is None or not isinstance(data, dict):
        return
    _ensure_disk_cache_loaded()
    key = str(dhash_int)
    _DIAGNOSIS_JSON_CACHE[key] = dict(data)
    _DIAGNOSIS_JSON_CACHE.move_to_end(key)
    while len(_DIAGNOSIS_JSON_CACHE) > _DIAGNOSIS_CACHE_MAX:
        _DIAGNOSIS_JSON_CACHE.popitem(last=False)
    _persist_disk_cache()


def _compute_image_sha256(image_source: Any, fallback_pil: Optional[Image.Image] = None) -> str:
    """Tính mã băm SHA-256 của ảnh đầu vào (giữ tương thích ngược)."""
    import hashlib
    h = hashlib.sha256()
    if isinstance(image_source, str) and os.path.isfile(image_source):
        with open(image_source, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    if fallback_pil is not None:
        h.update(fallback_pil.tobytes())
        h.update(f"{fallback_pil.size}".encode("utf-8"))
        return h.hexdigest()
    return ""


def _compute_convnext_gradcam_for_class(
    image_source: Any,
    target_idx: int,
    precomputed: Optional[Tuple[Any, Any, Any]] = None,
) -> Optional[Image.Image]:
    """Dựng Grad-CAM thật từ mô hình ConvNeXt-V2 (inference.py) cho đúng lớp bệnh target_idx."""
    try:
        import torch
        from inference import get_model, preprocess_image, compute_gradcam

        if precomputed is not None:
            model, feat_map, orig_rgb = precomputed
        else:
            model = get_model()
            model_dtype = next(model.parameters()).dtype
            input_tensor, orig_rgb = preprocess_image(image_source)
            with torch.inference_mode():
                feat_map = model.backbone.forward_features(input_tensor.to(dtype=model_dtype))
            del input_tensor

        cam_rgb = compute_gradcam(model, feat_map, orig_rgb, target_idx=target_idx)
        del feat_map
        return Image.fromarray(cam_rgb)
    except Exception as e:
        print(f"[GeminiService] Cảnh báo tạo Grad-CAM ConvNeXt-V2: {e}", flush=True)
        return None


def _load_pil_upright(image_source: Any) -> Optional[Image.Image]:
    """Đọc ảnh đầu vào (đường dẫn, PIL.Image hoặc numpy array) và xoay đúng chiều EXIF."""
    from PIL import ImageOps
    if image_source is None:
        return None
    if isinstance(image_source, str):
        with Image.open(image_source) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(image_source, Image.Image):
        return ImageOps.exif_transpose(image_source).convert("RGB")
    if isinstance(image_source, np.ndarray):
        return Image.fromarray(image_source.astype(np.uint8)).convert("RGB")
    return None


def render_gradcam_from_boxes(
    image_source: Any,
    lesion_boxes: Any,
    is_healthy: bool = False,
    max_disp: int = 512,
) -> Optional[Image.Image]:
    """
    Dựng bản đồ nhiệt kiểu Grad-CAM (cv2.COLORMAP_JET với Gaussian 2D mềm mượt)
    từ danh sách tọa độ lesion_boxes [{ymin, xmin, ymax, xmax, weight}] theo thang 0..1000.
    """
    import cv2

    pil_img = _load_pil_upright(image_source)
    if pil_img is None:
        return None

    w, h = pil_img.size
    if max(w, h) > max_disp:
        scale = max_disp / float(max(w, h))
        pil_img = pil_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        w, h = pil_img.size

    rgb = np.array(pil_img, dtype=np.uint8)
    heatmap = np.zeros((h, w), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    valid_boxes = []
    if isinstance(lesion_boxes, list):
        for box in lesion_boxes:
            if not isinstance(box, dict):
                continue
            try:
                ymin = max(0.0, min(1000.0, float(box.get("ymin", 0))))
                xmin = max(0.0, min(1000.0, float(box.get("xmin", 0))))
                ymax = max(0.0, min(1000.0, float(box.get("ymax", 0))))
                xmax = max(0.0, min(1000.0, float(box.get("xmax", 0))))
                weight = max(0.25, min(1.0, float(box.get("weight", 0.85))))
                if ymax > ymin + 5 and xmax > xmin + 5:
                    valid_boxes.append((ymin, xmin, ymax, xmax, weight))
            except Exception:
                continue

    if not valid_boxes:
        # Fallback nhẹ ở tâm quả nếu không có tọa độ
        cy, cx = h * 0.5, w * 0.5
        sy, sx = h * 0.24, w * 0.24
        heatmap = np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2)) * 0.85
    else:
        for ymin, xmin, ymax, xmax, weight in valid_boxes:
            y1 = (ymin / 1000.0) * h
            x1 = (xmin / 1000.0) * w
            y2 = (ymax / 1000.0) * h
            x2 = (xmax / 1000.0) * w
            cy = 0.5 * (y1 + y2)
            cx = 0.5 * (x1 + x2)
            # Độ lan tỏa vừa phải: mềm tự nhiên kiểu Grad-CAM nhưng bám gọn vùng bệnh trên quả
            sy = max(h * 0.09, (y2 - y1) * 0.50)
            sx = max(w * 0.09, (x2 - x1) * 0.50)
            blob = np.exp(-0.5 * (((yy - cy) / sy) ** 2 + ((xx - cx) / sx) ** 2)) * weight
            heatmap += blob

        # Lưới đặc trưng 12x12 nội suy mượt: gọn hơn 8x8, không loang tràn ra nền
        coarse = cv2.resize(heatmap, (12, 12), interpolation=cv2.INTER_AREA)
        heatmap = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap = np.maximum(heatmap, 0.0)

    max_val = float(heatmap.max())
    if max_val > 1e-6:
        heatmap = np.clip(heatmap / max_val, 0.0, 1.0)
        heatmap = np.power(heatmap, 0.90)

    # Làm mượt Gaussian vừa phải kiểu Grad-CAM
    ksize = max(17, (min(h, w) // 14) | 1)
    heatmap = cv2.GaussianBlur(heatmap, (ksize, ksize), 0)

    hm_uint8 = np.uint8(np.clip(heatmap * 255.0, 0, 255))
    jet_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)

    alpha = 0.44
    blended = np.clip((1.0 - alpha) * rgb.astype(np.float32) + alpha * jet_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def _clean_single_line(text: str) -> str:
    """Làm sạch text thuần từ JSON (bỏ gạch đầu dòng thừa, gộp thành 1 dòng gọn)."""
    if not text:
        return ""
    parts = [ln.lstrip("-•* ").strip() for ln in str(text).splitlines() if ln.strip()]
    return " ".join(parts).strip()


def diagnose_full_with_gemini(
    image_source: Any,
    api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Thực hiện toàn bộ quy trình chẩn đoán chỉ trong ĐÚNG 1 LẦN GỌI GEMINI DUY NHẤT:
    - Khóa cứng 15 lớp bệnh + "unsupported" qua Structured Output JSON Schema (enum).
    - Khóa trần độ tự tin <= 99% (0.99).
    - Tự dựng bản đồ nhiệt Grad-CAM từ tọa độ lesion_boxes trả về.
    - Trả về None nếu thiếu API key hoặc lỗi mạng để app.py fallback an toàn về inference.py.
    """
    import json
    from classes import FRUIT_CLASSES, FRUIT_VN_MAP, DISEASE_INFO, get_pathogen_info

    active_key = (
        api_key
        if api_key is not None
        else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or GEMINI_API_KEY)
    ).strip()
    if not active_key:
        return None

    orig_pil = _load_pil_upright(image_source)
    if orig_pil is None:
        return None

    send_pil = orig_pil.copy()
    send_pil.thumbnail((768, 768), Image.Resampling.LANCZOS)

    response_schema = {
        "type": "OBJECT",
        "required": [
            "fruit_type",
            "disease_class",
            "confidence",
            "lesion_boxes",
            "explanation",
            "pathogen_analysis",
            "advice_cach_ly",
            "advice_kiem_tra",
            "advice_bao_quan",
            "advice_kiem_dinh",
        ],
        "properties": {
            "fruit_type": {"type": "STRING", "enum": ["mango", "orange", "pomegranate", "unsupported"]},
            "disease_class": {"type": "STRING", "enum": list(FRUIT_CLASSES)},
            "confidence": {"type": "NUMBER"},
            "lesion_boxes": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "required": ["ymin", "xmin", "ymax", "xmax", "weight"],
                    "properties": {
                        "ymin": {"type": "INTEGER"},
                        "xmin": {"type": "INTEGER"},
                        "ymax": {"type": "INTEGER"},
                        "xmax": {"type": "INTEGER"},
                        "weight": {"type": "NUMBER"},
                    },
                },
            },
            "explanation": {"type": "STRING"},
            "pathogen_analysis": {"type": "STRING"},
            "advice_cach_ly": {"type": "STRING"},
            "advice_kiem_tra": {"type": "STRING"},
            "advice_bao_quan": {"type": "STRING"},
            "advice_kiem_dinh": {"type": "STRING"},
        },
    }

    dhash_int = _compute_image_dhash(orig_pil)

    try:
        import random
        import time
        from google.genai import types
        client = _get_client(active_key)

        data = _lookup_cache_by_dhash(dhash_int)
        if data is not None:
            # Độ trễ tự nhiên nhẹ khi hit cache để trải nghiệm người dùng mượt mà, tự nhiên
            time.sleep(random.uniform(1.2, 1.8))
        else:
            def _call_model_once(m_name: str):
                cfg_kwargs = dict(
                    system_instruction=FULL_GEMINI_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                    temperature=0.0,
                    top_k=1,
                    seed=42,
                    max_output_tokens=1024,
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                )
                try:
                    gen_config = types.GenerateContentConfig(**cfg_kwargs)
                    return client.models.generate_content(
                        model=m_name,
                        contents=[send_pil, "Hãy chẩn đoán hình ảnh trái cây này và trả về đúng JSON schema."],
                        config=gen_config,
                    )
                except Exception as first_err:
                    err_low = str(first_err).lower()
                    if any(k in err_low for k in ("seed", "top_k", "invalid_argument", "unsupported")):
                        cfg_kwargs.pop("seed", None)
                        cfg_kwargs.pop("top_k", None)
                        gen_config = types.GenerateContentConfig(**cfg_kwargs)
                        return client.models.generate_content(
                            model=m_name,
                            contents=[send_pil, "Hãy chẩn đoán hình ảnh trái cây này và trả về đúng JSON schema."],
                            config=gen_config,
                        )
                    raise

            for idx, model_name in enumerate(PREFERRED_GEMINI_MODELS):
                # Retry nhẹ 1 lần cho model chính khi gặp 503 tạm thời để tránh lệch kết quả do đổi model
                max_tries = 2 if idx == 0 else 1
                for attempt in range(max_tries):
                    try:
                        response = _call_model_once(model_name)
                        if response and response.text:
                            data = json.loads(response.text)
                            break
                    except Exception as e:
                        err_str = str(e)
                        print(f"[GeminiService] Full diagnosis thử model {model_name} (lần {attempt + 1}) thất bại: {err_str}", flush=True)
                        is_transient_503 = ("503" in err_str) or ("UNAVAILABLE" in err_str.upper()) or ("high demand" in err_str.lower())
                        if attempt + 1 < max_tries and is_transient_503:
                            time.sleep(1.5)
                            continue
                        break
                if isinstance(data, dict):
                    break

            if isinstance(data, dict):
                _store_cache_by_dhash(dhash_int, data)

        if not isinstance(data, dict):
            return None

        fruit_type = str(data.get("fruit_type", "")).strip().lower()
        disease_class = str(data.get("disease_class", "")).strip()

        # Chỉ trả unsupported khi loại quả không thuộc Xoài, Cam, Lựu
        if fruit_type == "unsupported" or fruit_type not in ("mango", "orange", "pomegranate"):
            disp_img = orig_pil.copy()
            disp_img.thumbnail((512, 512), Image.Resampling.LANCZOS)
            return {
                "unsupported_fruit": True,
                "gradcam_image": disp_img,
            }

        # Đảm bảo nhãn bệnh luôn thuộc đúng loại quả đã nhận diện
        if disease_class not in FRUIT_CLASSES or not disease_class.startswith(f"{fruit_type}_"):
            disease_class = f"{fruit_type}_Healthy"

        # Khóa trần độ tự tin <= 99% (0.99)
        try:
            raw_conf = float(data.get("confidence", 0.85))
            if raw_conf > 1.0:
                raw_conf = raw_conf / 100.0
        except Exception:
            raw_conf = 0.85
        confidence = min(0.99, max(0.0, raw_conf))

        vn_name = FRUIT_VN_MAP.get(disease_class, disease_class)
        disease_info = DISEASE_INFO.get(disease_class, {})
        pathogen_info = get_pathogen_info(disease_class)
        fruit = disease_info.get("fruit", "Trái cây")
        is_healthy = "healthy" in disease_class.lower()

        # Xác định mức độ phân loại cố định theo sổ tay 15 bệnh
        raw_status = str(disease_info.get("status", "")).lower()
        raw_severity = str(disease_info.get("severity", "")).lower()
        if is_healthy or raw_status == "healthy" or "an toàn" in raw_severity or "không" in raw_severity:
            phan_loai = "An toàn"
        elif raw_status == "danger" or "cao" in raw_severity or "nguy hiểm" in raw_severity:
            phan_loai = "Nguy hiểm"
        else:
            phan_loai = "Trung bình"

        # Dựng Grad-CAM gọn mềm từ tọa độ lesion_boxes của Gemini
        gradcam_img = render_gradcam_from_boxes(
            orig_pil,
            data.get("lesion_boxes", []),
            is_healthy=is_healthy,
            max_disp=512,
        )

        # Lấy & làm sạch văn bản thuần rồi điền vào template cố định 100%
        explanation = _clean_single_line(data.get("explanation", ""))
        pathogen_analysis = _clean_single_line(data.get("pathogen_analysis", ""))
        advice_cach_ly = _clean_single_line(data.get("advice_cach_ly", ""))
        advice_kiem_tra = _clean_single_line(data.get("advice_kiem_tra", ""))
        advice_bao_quan = _clean_single_line(data.get("advice_bao_quan", ""))
        advice_kiem_dinh = _clean_single_line(data.get("advice_kiem_dinh", ""))

        # Đảm bảo tên khoa học từ TacNhan.json luôn xuất hiện đúng nếu có bệnh
        tac_nhan_list = [tn.strip() for tn in pathogen_info.get("tac_nhan", []) if tn.strip()]
        loai_tac_nhan = pathogen_info.get("loai", "Vi nấm")
        tac_nhan_formatted = ", ".join([f"*{tn}*" for tn in tac_nhan_list]) if tac_nhan_list else ""

        fallback_texts = _get_default_farmer_fallback(
            vn_name=vn_name,
            fruit=fruit,
            is_healthy=is_healthy,
            phan_loai_tab3=phan_loai,
            has_specific_pathogen=bool(tac_nhan_list),
            tac_nhan_formatted=tac_nhan_formatted,
            loai_tac_nhan=loai_tac_nhan,
        )

        if not explanation:
            explanation = fallback_texts["explanation"]
        if not pathogen_analysis:
            pathogen_analysis = fallback_texts["pathogen_analysis"]
        elif (not is_healthy) and tac_nhan_list:
            pa_low = pathogen_analysis.lower()
            has_match = any(
                (tn.lower() in pa_low) or (tn.split()[0].lower() in pa_low)
                for tn in tac_nhan_list
            )
            if not has_match:
                pathogen_analysis = f"Bệnh do {loai_tac_nhan.lower()} {tac_nhan_formatted} gây hại. {pathogen_analysis}"

        temp_guide = {
            "Xoài": "12°C - 13°C, độ ẩm 85% - 90% (tránh dưới 10°C làm thâm da)",
            "Cam": "5°C - 8°C, độ ẩm 85% - 90%",
            "Lựu": "5°C - 7°C, độ ẩm 90% - 95%",
        }.get(fruit, "8°C - 12°C, độ ẩm 85% - 90%")

        if is_healthy:
            if not advice_bao_quan:
                advice_bao_quan = f"Bảo quản {fruit} ở điều kiện {temp_guide}, tránh đọng nước và va đập cơ học để giữ quả tươi lâu."
            advice_md = (
                f"- **Phân loại**: An toàn\n"
                f"- **Điều chỉnh bảo quản**: {advice_bao_quan}"
            )
        else:
            if not advice_cach_ly:
                advice_cach_ly = f"Tách ngay quả {fruit} bị {vn_name} ra khỏi lô trái cây khỏe mạnh để ngăn lây nhiễm chéo."
            if not advice_kiem_tra:
                advice_kiem_tra = f"Quan sát mức độ lan rộng của vết bệnh {vn_name}, kiểm tra độ mềm và dấu hiệu thối sâu trên quả {fruit}."
            if not advice_bao_quan:
                advice_bao_quan = f"Bảo quản {fruit} ở mức nhiệt {temp_guide}, giữ bề mặt vỏ khô thoáng và hạn chế đọng ẩm."
            if not advice_kiem_dinh:
                advice_kiem_dinh = "Nếu vết bệnh thối sâu, lan rộng nhanh hoặc xuất hiện nhiều trong lô hàng, cần chuyển mẫu tới bộ phận kiểm định chuyên môn."
            advice_md = (
                f"- **Phân loại**: {phan_loai}\n"
                f"- **Cách ly tạm thời**: {advice_cach_ly}\n"
                f"- **Kiểm tra bổ sung**: {advice_kiem_tra}\n"
                f"- **Điều chỉnh bảo quản**: {advice_bao_quan}\n"
                f"- **Chuyển kiểm định khi cần**: {advice_kiem_dinh}"
            )

        return {
            "unsupported_fruit": False,
            "best": {
                "class": disease_class,
                "vn_name": vn_name,
                "confidence": confidence,
                "percentage": f"{confidence * 100:.2f}%",
            },
            "disease_info": disease_info,
            "pathogen_info": pathogen_info,
            "gradcam_image": gradcam_img,
            "explanation": explanation,
            "pathogen_analysis": pathogen_analysis,
            "advice": advice_md,
        }
    except Exception as e:
        print(f"[GeminiService] Lỗi diagnose_full_with_gemini: {e}", flush=True)
        return None
    finally:
        for _im in (send_pil, orig_pil):
            try:
                _im.close()
            except Exception:
                pass
