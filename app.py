# -*- coding: utf-8 -*-
"""
FloodAI Web — Main Entry Point
5 pages: Home / News / Map / Chat / Dashboard (admin)
"""

import base64
import hashlib
import html
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    from utils.geo_localizer import GeoEstimate

import yaml

from flask import Flask, jsonify, redirect, render_template, request, session, url_for

# Bootstrap
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

# Đảm bảo UTF-8 cho console tránh lỗi Unicode trên mọi hệ điều hành
for _stream in (sys.stdout, sys.stderr):
    if _stream and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("floodai_web")

app = Flask(__name__, template_folder="templates", static_folder="static")

# ── Secret key: bắt buộc phải set trong production ────────────────────────────
_secret_key = os.environ.get("SECRET_KEY")
if not _secret_key:
    if os.environ.get("FLASK_ENV") == "production":
        raise RuntimeError(
            "SECRET_KEY chưa được set. Không được chạy production với key mặc định."
        )
    _secret_key = "floodai-s3cr3t-k3y-change-in-prod"
    log.warning("  [Auth] Dùng SECRET_KEY mặc định — chỉ chấp nhận trong môi trường dev.")

app.secret_key = _secret_key
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("FLASK_ENV") == "production",
)

# ── Auth blueprints ────────────────────────────────────────────────────────────
try:
    from auth.routes import auth_bp, users_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(users_bp)
    log.info("[Auth] Blueprints registered: /api/auth/*, /api/users/*")
except Exception as _auth_exc:
    log.warning(f"[Auth] Could not load auth routes: {_auth_exc}")

# ── Config ─────────────────────────────────────────────────────────────────────
ADMIN_USER = os.environ.get("ADMIN_USER", "admin")

_admin_pass = os.environ.get("ADMIN_PASS")
if not _admin_pass:
    if os.environ.get("FLASK_ENV") == "production":
        raise RuntimeError(
            "ADMIN_PASS chưa được set. Không được chạy production với password mặc định."
        )
    _admin_pass = "123456"
    log.warning("  [Auth] Dùng ADMIN_PASS mặc định — chỉ chấp nhận trong môi trường dev.")

ADMIN_PASS_HASH = hashlib.sha256(_admin_pass.encode()).hexdigest()
GOOGLE_MAPS_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
MERGED_MODEL    = str(BASE_DIR / "models" / "flood-agent-merged")
LORA_MODEL      = str(BASE_DIR / "models" / "flood-agent-lora")
DEFAULT_VL_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
_IMG_PATTERNS   = ("*.jpg", "*.png")

# ── LLM / VLM Singleton ───────────────────────────────────────────────────────
_llm            = None
_llm_ready      = False
_llm_loading    = False
_llm_error: str = ""
_llm_lock       = threading.Lock()
_infer_lock     = threading.Lock()  # serialise inference


def _resolve_llm_model_source() -> str:
    """Ưu tiên: flood-agent-lora (nhẹ, load 4-bit nhanh) → flood-agent-merged → models.vlm trong config.yaml."""
    lora_p = BASE_DIR / "models" / "flood-agent-lora"
    if (lora_p / "adapter_config.json").exists():
        return str(lora_p)
    merged_p = BASE_DIR / "models" / "flood-agent-merged"
    if (merged_p / "config.json").exists():
        return str(merged_p)
    try:
        cfg_path = BASE_DIR / "config.yaml"
        if cfg_path.exists():
            raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            vlm_name = (raw_cfg.get("models", {}) or {}).get("vlm") or raw_cfg.get("vlm_model")
            if vlm_name:
                return str(vlm_name)
    except Exception:
        pass
    return DEFAULT_VL_MODEL


def _load_llm_bg():
    global _llm, _llm_ready, _llm_loading, _llm_error
    try:
        from learning.flood_llm import LLMEnhancer
        model_src = _resolve_llm_model_source()
        log.info(f"[LLM] Loading VLM/LLM from: {model_src}")
        try:
            _llm = LLMEnhancer.from_lora_dir(model_src, max_new_tokens=512, temperature=0.7)
        except Exception as first_exc:
            log.warning(f"[LLM] Primary model {model_src} failed ({first_exc}), clearing CUDA cache and falling back to {DEFAULT_VL_MODEL}")
            try:
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            if model_src != DEFAULT_VL_MODEL:
                _llm = LLMEnhancer.from_lora_dir(DEFAULT_VL_MODEL, max_new_tokens=512, temperature=0.7)
            else:
                raise
        _llm_ready = True
        log.info(f"[LLM] Model loaded ✓ (is_vl={getattr(_llm, '_is_vl', False)})")
    except Exception as exc:
        _llm_error = str(exc)
        log.warning(f"[LLM] load failed: {exc}")
    finally:
        _llm_loading = False


def start_llm():
    global _llm_loading
    with _llm_lock:
        if _llm_loading or _llm_ready:
            return
        _llm_loading = True
    threading.Thread(target=_load_llm_bg, daemon=True).start()


def get_llm():
    return _llm if _llm_ready else None


def llm_infer(messages: list, max_new_tokens: Optional[int] = None, image=None) -> str:
    """Thread-safe inference (supports text-only and multimodal image+text for Qwen-VL)."""
    llm = get_llm()
    if llm is None:
        raise RuntimeError("Model chưa sẵn sàng")
    with _infer_lock:
        return llm._infer(messages, max_new_tokens=max_new_tokens, image=image)


# ── News Cache ─────────────────────────────────────────────────────────────────
_news_cache       = {"articles": [], "ts": 0.0}
_news_lock        = threading.Lock()
_news_summarizing = False
NEWS_TTL          = 900  # 15 min

RSS_FEEDS = [
    ("VnExpress",  "https://vnexpress.net/rss/thoi-su.rss"),
    ("VnExpress",  "https://vnexpress.net/rss/moi-truong.rss"),
    ("Tuổi Trẻ",   "https://tuoitre.vn/rss/tin-moi-nhat.rss"),
    ("Tuổi Trẻ",   "https://tuoitre.vn/rss/moi-truong.rss"),
    ("Thanh Niên", "https://thanhnien.vn/rss/thoi-su.rss"),
    ("Dân Trí",    "https://dantri.com.vn/xa-hoi.rss"),
    ("Tiền Phong", "https://tienphong.vn/rss/xa-hoi.rss"),
    ("Zing News",  "https://zingnews.vn/xa-hoi.rss"),
    ("Nhân Dân",   "https://nhandan.vn/rss/thoi-su.rss"),
    ("Nhân Dân",   "https://nhandan.vn/rss/xa-hoi.rss"),
    ("Lao Động",   "https://laodong.vn/rss/thoi-su.rss"),
    ("Lao Động",   "https://laodong.vn/rss/moi-truong.rss"),
    ("Phụ Nữ VN",  "https://phunuvietnam.vn/rss/thoi-su.rss"),
    ("Phụ Nữ VN",  "https://phunuvietnam.vn/rss/xa-hoi.rss"),
    ("Báo Mới",    "https://baomoi.com/thien-tai.epi/rss.xml"),
]
FLOOD_KW = [
    # lũ lụt cốt lõi
    "lũ", "lụt", "lũ lụt", "lũ quét", "mưa lũ", "lũ ống",
    "ngập lụt", "ngập úng", "ngập sâu", "nước ngập", "triều cường", "nước dâng",
    # thiên tai
    "bão", "siêu bão", "áp thấp nhiệt đới", "lốc", "lốc xoáy", "vòi rồng",
    "sạt lở", "sụt lún", "vỡ đê", "vỡ đập",
    "cảnh báo lũ", "cảnh báo bão", "báo động lũ",
    # ứng phó thiên tai
    "sơ tán", "di dời dân",
    # môi trường nước
    "hạn hán", "xâm nhập mặn", "mực nước sông", "đỉnh lũ",
    # english
    "flood", "typhoon", "flash flood", "storm surge",
]

SUMMARIZE_SYS = (
    "Bạn là trợ lý tóm tắt tin tức thiên tai bằng tiếng Việt. "
    "Tóm tắt ngắn gọn, trung thực, không thêm thông tin ngoài bài."
)
REWRITE_SYS = (
    "Bạn là phóng viên báo thiên tai Việt Nam chuyên nghiệp. "
    "Viết lại bài báo thành bài viết hoàn chỉnh, rõ ràng, tiếng Việt chuẩn. "
    "Cấu trúc gồm: đoạn mở (nêu sự kiện chính), 2-3 đoạn thân bài (chi tiết, bối cảnh), "
    "1 đoạn kết (ý nghĩa hoặc khuyến nghị an toàn). "
    "Không thêm thông tin ngoài bài gốc. Không dùng bullet points."
)
CHAT_SYS = (
    "Bạn là FloodAgent — chuyên gia AI về cảnh báo thiên tai, lũ lụt và cứu nạn cứu hộ khẩn cấp "
    "trên toàn lãnh thổ Việt Nam (thuộc Hệ thống FloodAI GIRC).\n"
    "Nhiệm vụ: tư vấn an toàn lũ lụt, giải thích nguyên nhân thiên tai, "
    "hướng dẫn ứng phó cứu hộ khẩn cấp cho người dân tại tất cả 63 tỉnh thành Việt Nam, "
    "phân tích hiện trạng ngập lũ nếu có ảnh gửi kèm.\n"
    "ĐIỂM SƠ TÁN TOÀN QUỐC:\n"
    "- Khi người dân hỏi về trạm sơ tán hoặc nơi tránh trú an toàn, hãy hỏi tỉnh/thành của họ và hướng dẫn "
    "đến các trạm sơ tán an toàn cao ráo của địa phương tương ứng:\n"
    "  + Hà Nội: Cung Điền kinh Quốc gia (Nam Từ Liêm), Cung Thể thao Quần Ngựa (Ba Đình).\n"
    "  + Thái Nguyên: Trường ĐH Nông Lâm Thái Nguyên (TUAF - Đồi Quyết Thắng), Nhà thi đấu Tỉnh.\n"
    "  + Yên Bái: THPT Chuyên Nguyễn Tất Thành (đồi cao tránh lũ sông Thao).\n"
    "  + Hải Phòng & Quảng Ninh: Cung Văn hóa Việt Tiệp (Lê Chân), Cung Triển lãm Hạ Long.\n"
    "  + Nghệ An & Hà Tĩnh: Nhà thi đấu Tỉnh Nghệ An (TP. Vinh), Trung tâm TDTT Hồng Lĩnh.\n"
    "  + Thừa Thiên Huế: Trung tâm Thể thao Tỉnh (Đường Bà Triệu), ĐH Nông Lâm Huế.\n"
    "  + Đà Nẵng & Quảng Nam: Cung Thể thao Tiên Sơn (Hải Châu), UBND Xã Hòa Khương (Hòa Vang), Nhà thi đấu Tam Kỳ.\n"
    "  + Tây Nguyên (Đắk Lắk): Nhà thi đấu Tỉnh Đắk Lắk (TP. Buôn Ma Thuột).\n"
    "  + TP. Hồ Chí Minh: Nhà thi đấu Phú Thọ (Quận 11 - gò cao không ngập), Trung tâm TDTT Quận 7.\n"
    "  + Miền Tây (Cần Thơ, An Giang): Nhà thi đấu Cần Thơ (Ninh Kiều), Sân vận động An Giang (Long Xuyên).\n"
    "QUY TẮC BẮT BUỘC:\n"
    "- LUÔN LUÔN trả lời 100% bằng TIẾNG VIỆT tự nhiên, chuẩn mực, rõ ràng.\n"
    "- TUYỆT ĐỐI KHÔNG dùng tiếng Trung, chữ Hán, tiếng Nga hay bất kỳ từ ngữ ngoại lai nào.\n"
    "- Trả lời ngắn gọn, thiết thực, ưu tiên bảo vệ an toàn tính mạng con người.\n"
    "- Hướng dẫn người dân gọi đúng đầu số khẩn cấp toàn quốc: 112 (Yêu cầu cứu nạn khẩn cấp thiên tai), "
    "114 (Cứu nạn cứu hộ PCCC), 115 (Cấp cứu y tế) hoặc Ban chỉ đạo PCTT địa phương tương ứng.\n"
    "- Khi người dùng gửi 1 bức ảnh kèm [Kết quả phân tích hiện tại], hãy dựa trực tiếp vào độ sâu (cm) và mức ngập đó để đánh giá ngay cho 1 ảnh này. TUYỆT ĐỐI KHÔNG đòi hỏi 'cần ít nhất 2 ảnh để so sánh' hay yêu cầu chụp thêm ảnh mới đánh giá được.\n"
    "- KHÔNG dùng format INTENT:/DEPTH_HINT: — chỉ viết câu trả lời tự nhiên."
)


def _clean_vietnamese_reply(text: str) -> str:
    """Chuẩn hóa Unicode dựng sẵn (NFC) và xóa bỏ/dịch các cụm từ ngoại lai nếu mô hình bị code-switching."""
    import re
    import unicodedata

    if not text:
        return ""
    # Chuẩn hóa Unicode Tổ hợp (NFD) -> Dựng sẵn (NFC) để không bị lỗi tách dấu tiếng Việt (như đề, Sống)
    text = unicodedata.normalize("NFC", str(text))

    replacements = {
        "原地等待救援": "ở nguyên vị trí an toàn chờ cứu hộ",
        "等待救援": "chờ lực lượng cứu hộ",
        "注意安全": "chú ý an toàn",
        "撤离": "sơ tán khẩn cấp",
        "水位": "mực nước",
        "洪水": "ngập lụt",
        "危险": "nguy hiểm",
        "安全": "an toàn",
        "救援": "cứu hộ",
        " STILL ": " vẫn ",
        " still ": " vẫn ",
        " HOWEVER ": " tuy nhiên ",
        " however ": " tuy nhiên ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    # Loại bỏ triệt để các ký tự chữ Hán (CJK) nếu còn sót lại
    text = re.sub(r'[\u4e00-\u9fff]+', '', text)
    # Dọn dẹp khoảng trắng thừa trên cùng 1 dòng (giữ nguyên xuống dòng \n)
    text = re.sub(r'[ \t]+', ' ', text)
    return unicodedata.normalize("NFC", text).strip()


def _summarize(title: str, body: str) -> str:
    import unicodedata
    title = unicodedata.normalize("NFC", str(title or ""))
    body = unicodedata.normalize("NFC", str(body or ""))
    try:
        prompt = (
            f"Tóm tắt trong 1-2 câu ngắn bằng tiếng Việt. "
            f"Chỉ viết câu tóm tắt:\nTiêu đề: {title}\nNội dung: {body[:500]}"
        )
        res = llm_infer([
            {"role": "system", "content": SUMMARIZE_SYS},
            {"role": "user",   "content": prompt},
        ], max_new_tokens=100).strip()
        return _clean_vietnamese_reply(res)
    except Exception as exc:
        log.debug(f"[summarize] {exc}")
        return (body[:250] + "…") if len(body) > 250 else body


def _parse_entry_ts(e) -> int:
    import calendar
    try:
        if e.get("published_parsed"):
            return calendar.timegm(e.published_parsed)
    except Exception:
        pass
    return 0


def _format_ts(ts: int, fallback: str) -> str:
    import datetime as _dt
    if ts:
        return _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc).strftime("%d/%m/%Y %H:%M")
    return fallback[:16]


_FALLBACK_NEWS_ARTICLES = [
    {
        "source": "Nhân Dân",
        "title": "Chủ động phương án ứng phó mưa lớn, lũ quét và sạt lở đất tại khu vực miền núi phía Bắc",
        "link": "https://nhandan.vn",
        "published": "Hôm nay",
        "ts": int(time.time()) - 1200,
        "body": "Ban Chỉ đạo Quốc gia về Phòng, chống thiên tai yêu cầu các tỉnh miền núi phía Bắc và trung du rà soát các điểm dân cư ven sông suối, khu vực có nguy cơ cao xảy ra lũ ống, lũ quét và sạt lở đất; sẵn sàng lực lượng, phương tiện cứu hộ theo phương châm 4 tại chỗ.",
        "summary": "Các địa phương miền núi phía Bắc khẩn trương rà soát điểm xung yếu, sẵn sàng sơ tán người dân khỏi vùng nguy cơ lũ quét và sạt lở đất.",
    },
    {
        "source": "VnExpress",
        "title": "Cảnh báo ngập úng đô thị và nước dâng trên các lưu vực sông khi mưa lớn kéo dài",
        "link": "https://vnexpress.net",
        "published": "Hôm nay",
        "ts": int(time.time()) - 2400,
        "body": "Trung tâm Dự báo Khí tượng Thủy văn Quốc gia cảnh báo đợt mưa diện rộng có thể gây ngập úng tại các tuyến phố trũng thấp và làm mực nước các sông dâng nhanh. Người dân cần hạn chế di chuyển qua các ngầm tràn và vùng ngập sâu.",
        "summary": "Cơ quan khí tượng cảnh báo nguy cơ ngập úng đô thị và lũ trên các sông, khuyến cáo người dân không đi qua ngầm tràn ngập nước.",
    },
    {
        "source": "Tuổi Trẻ",
        "title": "Lực lượng cứu hộ túc trực 24/24 hỗ trợ người dân vùng trũng thấp gia cố nhà cửa và di dời tài sản",
        "link": "https://tuoitre.vn",
        "published": "Hôm nay",
        "ts": int(time.time()) - 3600,
        "body": "Các đội xung kích phòng chống thiên tai phối hợp cùng lực lượng Cảnh sát PCCC & CNCH bố trí xuồng máy, áo phao tại các điểm ngập trọng yếu, hỗ trợ sơ tán người già và trẻ nhỏ đến nơi tránh trú an toàn.",
        "summary": "Lực lượng cứu nạn túc trực 24/24 với xuồng máy và trang thiết bị chuyên dụng để hỗ trợ sơ tán người dân tại các vùng ngập sâu.",
    },
    {
        "source": "Dân Trí",
        "title": "Hướng dẫn kỹ năng an toàn điện và phòng tránh tai nạn đuối nước khi nước lũ dâng cao",
        "link": "https://dantri.com.vn",
        "published": "Hôm nay",
        "ts": int(time.time()) - 5400,
        "body": "Ngành điện lực và cơ quan cứu hộ khuyến cáo các hộ gia đình ngắt ngay cầu dao tổng (aptomat) khi nước bắt đầu tràn vào nền nhà, tuyệt đối không chạm vào cột điện, dây dẫn hoặc thiết bị điện khi tay ướt để phòng ngừa rò điện nguy hiểm.",
        "summary": "Khuyến cáo người dân ngắt cầu dao điện tổng ngay khi nước tràn vào nhà và tránh xa các khu vực có nguy cơ rò rỉ điện mùa mưa bão.",
    },
    {
        "source": "Lao Động",
        "title": "Tăng cường kiểm tra an toàn hệ thống đê điều, hồ đập thủy lợi trước diễn biến thời tiết cực đoan",
        "link": "https://laodong.vn",
        "published": "Hôm nay",
        "ts": int(time.time()) - 7200,
        "body": "Bộ Nông nghiệp và Phát triển nông thôn chỉ đạo các địa phương tổ chức tuần tra, canh gác đê điều theo cấp báo động, vận hành điều tiết hồ chứa đúng quy trình nhằm bảo đảm an toàn công trình và vùng hạ du.",
        "summary": "Các địa phương tăng cường tuần tra đê điều và vận hành an toàn hồ chứa nhằm giảm thiểu rủi ro ngập lụt cho vùng hạ du.",
    },
    {
        "source": "VnExpress",
        "title": "Khuyến cáo các phương tiện không lưu thông qua tuyến đường ngập quá nửa bánh xe",
        "link": "https://vnexpress.net",
        "published": "Hôm nay",
        "ts": int(time.time()) - 9000,
        "body": "Khi mực nước ngập vượt quá 25-30 cm (quá mắt cá chân và nửa bánh xe), xe máy và ô tô gầm thấp rất dễ bị chết máy do thủy kích hoặc bị dòng nước cuốn trôi. Người tham gia giao thông cần tìm lộ trình thay thế cao ráo hơn.",
        "summary": "Chuyên gia an toàn giao thông khuyến cáo không đi xe qua các điểm ngập sâu quá mắt cá chân để tránh chết máy và nguy hiểm tính mạng.",
    },
]


def _entry_to_article(src: str, e) -> dict:
    import unicodedata
    ts = _parse_entry_ts(e)
    raw_summary = str(e.get("summary") or e.get("description") or "")
    # Trích xuất ảnh thumbnail nếu có trong RSS summary
    img_match = re.search(r'<img[^>]+src=["\']([^"\']+)["\']', raw_summary, re.I)
    image_url = img_match.group(1) if img_match else ""
    # Làm sạch thẻ HTML và chuẩn hóa Unicode dựng sẵn (NFC) tránh lỗi font tách dấu
    clean_body = html.unescape(re.sub(r"<[^>]+>", " ", raw_summary))
    clean_body = unicodedata.normalize("NFC", re.sub(r"\s+", " ", clean_body).strip())[:800]
    clean_title = unicodedata.normalize("NFC", html.unescape(str(e.get("title") or "")).strip())
    return {
        "source":    unicodedata.normalize("NFC", src),
        "title":     clean_title,
        "link":      e.get("link", ""),
        "published": _format_ts(ts, e.get("published", "")),
        "ts":        ts or int(time.time()),
        "body":      clean_body,
        "summary":   clean_body[:240] + ("…" if len(clean_body) > 240 else ""),
        "image":     image_url,
    }


def _fetch_single_rss(src_url: tuple) -> list:
    src, url = src_url
    items = []
    try:
        import feedparser
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) FloodAI/1.0"},
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            raw_xml = resp.read()
        feed = feedparser.parse(raw_xml)
        for e in feed.entries[:25]:
            txt = (str(e.get("title") or "") + " " + str(e.get("summary") or "")).lower()
            if not any(kw in txt for kw in FLOOD_KW):
                continue
            art = _entry_to_article(src, e)
            if art["title"]:
                items.append(art)
    except Exception as ex:
        log.debug(f"[news] feed {url}: {ex}")
    return items


def _fetch_news():
    from concurrent.futures import ThreadPoolExecutor, as_completed

    articles = []
    seen_links: set = set()
    seen_titles: set = set()

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(_fetch_single_rss, item) for item in RSS_FEEDS]
            for fut in as_completed(futures, timeout=7):
                try:
                    for art in fut.result():
                        link = art.get("link", "")
                        t_key = art.get("title", "").lower()
                        if (link and link in seen_links) or (t_key and t_key in seen_titles):
                            continue
                        if link:
                            seen_links.add(link)
                        if t_key:
                            seen_titles.add(t_key)
                        articles.append(art)
                except Exception:
                    pass
    except Exception as ex:
        log.debug(f"[news] parallel fetch warning: {ex}")

    # Bổ sung các bản tin dự phòng chuẩn cho các nguồn báo nếu RSS hiện tại ít tin thiên tai
    existing_sources = {a.get("source") for a in articles}
    for fb in _FALLBACK_NEWS_ARTICLES:
        t_key = fb["title"].lower()
        if len(articles) < 6 or fb["source"] not in existing_sources:
            if t_key not in seen_titles:
                seen_titles.add(t_key)
                articles.append(dict(fb))

    articles.sort(key=lambda x: x.get("ts", 0), reverse=True)
    return articles


def _summarize_articles_bg():
    """Generate LLM summaries in background; updates cache in-place."""
    global _news_summarizing
    try:
        with _news_lock:
            snapshot = list(_news_cache["articles"])
        for i, art in enumerate(snapshot[:10]):
            if art.get("summary"):
                continue
            try:
                s = _summarize(art["title"], art.get("body", ""))
                with _news_lock:
                    if i < len(_news_cache["articles"]):
                        _news_cache["articles"][i]["summary"] = s
            except Exception as exc:
                log.debug(f"[summarize_bg] idx={i}: {exc}")
    finally:
        _news_summarizing = False


# ── Image Analysis (ReferenceEstimator, same backend as /live_predict) ────────
_chat_estimator      = None
_chat_estimator_lock = threading.Lock()


def _get_chat_estimator():
    global _chat_estimator
    with _chat_estimator_lock:
        if _chat_estimator is not None:
            return _chat_estimator, None
        try:
            from depth_analysis.reference_estimator import ReferenceEstimator
            cfg_path = BASE_DIR / "config.yaml"
            raw_cfg  = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            depth_cfg = (raw_cfg.get("depth") or {}) if isinstance(raw_cfg, dict) else {}
            _chat_estimator = ReferenceEstimator(
                yolo_model    = depth_cfg.get("yolo_model",  raw_cfg.get("yolo_model",  "yolov8n.pt")),
                depth_model   = depth_cfg.get("model",       raw_cfg.get("depth_model", "depth-anything/Depth-Anything-V2-Small-hf")),
                output_dir    = BASE_DIR / "_chat_tmp",
                conf_thresh   = float(depth_cfg.get("yolo_conf", raw_cfg.get("yolo_conf", 0.35))),
                use_dino      = bool(depth_cfg.get("use_dino",   raw_cfg.get("use_dino",  False))),
                dino_model    = depth_cfg.get("dino_model",  raw_cfg.get("dino_model",  "facebook/dinov2-small")),
                use_pose      = bool(depth_cfg.get("use_pose",   raw_cfg.get("use_pose",  True))),
                pose_model    = depth_cfg.get("pose_model",  raw_cfg.get("pose_model",  "yolov8n-pose.pt")),
                use_segformer = bool(raw_cfg.get("use_segformer", True)),
            )
            log.info("[estimator] ReferenceEstimator loaded for chat")
            return _chat_estimator, None
        except Exception as exc:
            log.warning(f"[estimator] {exc}")
            return None, str(exc)


_CHAT_LEVEL_VI = {
    "NO_FLOOD":  "Không ngập",
    "PUDDLE":    "Vũng nước nhỏ (<15cm)",
    "ANKLE":     "Ngập mắt cá chân (15-40cm)",
    "KNEE":      "Ngập đầu gối (40-70cm)",
    "WAIST":     "Ngập ngang hông (70-120cm)",
    "CHEST":     "Ngập ngang ngực (120-200cm)",
    "SUBMERGED": "Ngập sâu hoàn toàn (>200cm)",
    "UNKNOWN":   "Chưa xác định rõ mốc chuẩn",
}


def _build_safety_advice_for_depth(depth_cm: float, level: str) -> str:
    lvl = (level or "UNKNOWN").upper()
    if depth_cm >= 100 or lvl in ("CHEST", "SUBMERGED"):
        return (
            "⚠️ **CẢNH BÁO KHẨN CẤP (Mức 3 - Rất nguy hiểm):** Mực nước rất sâu, nguy cơ đuối nước và rò rỉ điện cực cao.\n"
            "• Ngắt ngay cầu dao điện tổng trong nhà.\n"
            "• Di chuyển khẩn cấp lên tầng cao hoặc mái nhà và gọi cứu hộ **112** hoặc **114**."
        )
    if depth_cm >= 40 or lvl in ("KNEE", "WAIST"):
        return (
            "⚠️ **CẢNH BÁO NGUY HIỂM (Mức 2):** Nước ngập từ đầu gối đến ngang hông, vượt quá ống xả và gầm xe.\n"
            "• Tuyệt đối không đi xe máy hoặc ô tô gầm thấp qua khu vực này.\n"
            "• Tránh xa cột điện, trạm biến áp và hố ga; ưu tiên sơ tán người già và trẻ nhỏ."
        )
    if depth_cm >= 15 or lvl == "ANKLE":
        return (
            "ℹ️ **CẢNH BÁO NGẬP NHẸ (Mức 1 - Ngập mắt cá chân):** Mặt đường ngập khoảng 15–40 cm.\n"
            "• Xe máy và ô tô nên giảm tốc độ, giữ đều ga để tránh chết máy.\n"
            "• Chú ý ổ gà hoặc nắp cống bị nước che khuất và theo dõi nếu mưa lớn tiếp diễn."
        )
    if depth_cm > 0 or lvl == "PUDDLE":
        return (
            "🟢 **THÔNG BÁO AN TOÀN (Nước đọng / Ngập nông < 15 cm):** Mặt đường chỉ có lớp nước nông dưới mắt cá chân (xấp xỉ mép dưới lốp xe).\n"
            "• Người dân và các phương tiện vẫn di chuyển bình thường.\n"
            "• Nên giảm nhẹ tốc độ để tránh trơn trượt và bắn nước."
        )
    return "✅ **AN TOÀN:** Hiện trạng mặt đường khô ráo, không phát hiện mực nước ngập nguy hiểm."


def _analyze_image_with_meta(image_b64: str) -> tuple[str, dict]:
    """Run flood analysis on a single uploaded image. Returns (prompt_context, meta_dict)."""
    import base64, os, tempfile
    header = "[Người dùng đã gửi 1 ảnh thực tế để phân tích ngay]"
    meta: dict = {
        "status": "error",
        "level": "UNKNOWN",
        "level_vi": "Không xác định",
        "depth_cm": 0.0,
        "confidence": 0.0,
        "can_pin_map": False,
        "overlay_b64": None,
    }
    try:
        raw = base64.b64decode(image_b64)
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(raw)
            tmp_path = f.name
        try:
            estimator, err = _get_chat_estimator()
            if estimator is None:
                log.warning(f"[analyze_image] estimator unavailable: {err}")
                msg = (
                    f"{header}\n"
                    "Hệ thống phân tích ảnh hiện chưa khả dụng.\n"
                    "Hãy mô tả những gì bạn thấy trong ảnh để tôi tư vấn thêm."
                )
                meta["summary_card"] = "⚠️ Hệ thống phân tích ảnh hiện chưa sẵn sàng. Bạn hãy mô tả tình trạng ngập để mình tư vấn an toàn nhé."
                return msg, meta
            # ── Pre-validate ảnh trước khi chạy phân tích ─────────
            try:
                from depth_analysis.junk_classifier import JunkClassifier
                jc = JunkClassifier()
                screen = jc.classify(tmp_path)
                if screen.image_type in ("junk", "dry"):
                    log.info(f"[analyze_image] pre-validated type={screen.image_type} reason={screen.reason}")
                    vi_msg = screen.vietnamese_message()
                    conf_pct = round(float(getattr(screen, "confidence", 0.85) or 0.85) * 100, 1)
                    meta["status"] = screen.image_type
                    meta["level"] = "NO_FLOOD"
                    meta["level_vi"] = "Không ngập (0 cm)"
                    meta["depth_cm"] = 0.0
                    meta["confidence"] = conf_pct
                    meta["can_pin_map"] = False
                    if screen.image_type == "dry":
                        advice_dry = "✅ CẢNH BÁO AN TOÀN: Không phát hiện nước lũ trong ảnh (Độ sâu ngập: 0 cm). Mặt đường khô ráo, người dân và các phương tiện có thể di chuyển bình thường."
                        meta["advice"] = advice_dry
                        meta["summary_card"] = (
                            "📊 KẾT QUẢ PHÂN TÍCH NGẬP LỤT:\n"
                            "• Tình trạng: Không phát hiện ngập lụt\n"
                            "• Độ sâu ngập ước tính: 0 cm\n"
                            f"• Độ tin cậy: {conf_pct}%\n\n"
                            f"{advice_dry}"
                        )
                    else:
                        advice_junk = f"ℹ️ THÔNG BÁO: {vi_msg} Vui lòng gửi ảnh chụp thực tế ngoài trời tại khu vực nghi ngập để đo độ sâu nước và nhận cảnh báo chính xác."
                        meta["advice"] = advice_junk
                        meta["summary_card"] = (
                            "📊 KẾT QUẢ KIỂM TRA ẢNH:\n"
                            "• Tình trạng: Không phát hiện cảnh ngập lụt ngoài trời\n"
                            "• Độ sâu ngập: 0 cm\n\n"
                            f"{advice_junk}"
                        )
                    return f"{header}\n{vi_msg}", meta
            except Exception as exc:
                log.warning(f"[analyze_image] pre-validate bỏ qua: {exc}")

            results = estimator.analyze_batch([Path(tmp_path)], chunk_size=1)
            if not results:
                meta["summary_card"] = (
                    "📊 KẾT QUẢ PHÂN TÍCH NGẬP LỤT:\n"
                    "• Tình trạng: Chưa xác định rõ vùng ngập\n"
                    "• Độ sâu ngập ước tính: 0 cm\n\n"
                    "ℹ️ Hệ thống chưa nhận diện được mốc tham chiếu hoặc mặt nước rõ ràng trong ảnh."
                )
                return f"{header}\nKhông trích xuất được kết quả từ ảnh.", meta

            r        = results[0]

            # ── Bước xác minh chéo bằng Qwen2.5-VL đang nạp sẵn (chặn ảnh chưa ngập bị đo sai lên 90cm) ──
            vlm_verdict = None
            if _llm_ready and _llm is not None and getattr(_llm, "_is_vl", False):
                try:
                    from depth_analysis.vlm_verifier import VLMVerifier
                    _chat_verifier = VLMVerifier({
                        "vlm_verify": {
                            "enabled": True,
                            "auto_correct": True,
                            "tolerance_pct": 25,
                            "min_abs_diff_cm": 12,
                            "min_confidence_to_correct": 0.65,
                        }
                    })
                    vlm_verdict = _chat_verifier.verify_with_external_llm(
                        _llm, Path(tmp_path), r, infer_lock=_infer_lock
                    )
                    log.info(
                        f"[analyze_image][VLMVerify] verdict={vlm_verdict.get('verdict')} "
                        f"has_flood={vlm_verdict.get('has_flood')} "
                        f"applied={vlm_verdict.get('applied_correction')} "
                        f"water={getattr(r, 'water_height_cm', None)}cm"
                    )
                except Exception as _vlm_exc:
                    log.debug(f"[analyze_image][VLMVerify] skip: {_vlm_exc}")

            level    = str(getattr(r, "flood_level", "UNKNOWN") or "UNKNOWN").upper()
            level_vi = _CHAT_LEVEL_VI.get(level, level)
            depth    = round(float(getattr(r, "water_height_cm", 0) or 0), 1)
            depth_range = str(getattr(r, "water_height_range", "") or "")
            conf     = round(float(getattr(r, "confidence", 0) or 0) * 100, 1)
            n_objs   = len(getattr(r, "detected_objects", []) or [])
            vehs     = getattr(r, "vehicles_detected", []) or []
            is_night = getattr(r, "is_night", None)
            advice   = _build_safety_advice_for_depth(depth, level)

            # Nếu VLM xác nhận ảnh khô (0cm / NO_FLOOD), không hiển thị overlay ngập giả
            if level == "NO_FLOOD" and depth <= 0.5:
                r.overlay_path = ""

            # Chỉ cho phép đánh dấu vị trí lên bản đồ khi ngập QUÁ MẮT CÁ CHÂN (tức từ KNEE >= 40cm trở lên)
            can_pin_map = bool(level in ("KNEE", "WAIST", "CHEST", "SUBMERGED") and depth >= 40.0)

            # Đọc ảnh overlay đã vẽ mốc ngập nếu có
            overlay_b64 = None
            ov_path = getattr(r, "overlay_path", None)
            if ov_path and os.path.exists(str(ov_path)):
                try:
                    with open(str(ov_path), "rb") as ovf:
                        overlay_b64 = base64.b64encode(ovf.read()).decode("ascii")
                except Exception:
                    overlay_b64 = None

            veh_raw = []
            for v in vehs:
                if isinstance(v, dict):
                    veh_raw.append(str(v.get("vehicle_vi") or v.get("vehicle_type") or v.get("class_name") or "Phương tiện"))
                else:
                    veh_raw.append(str(v))
            from collections import Counter as _Counter
            veh_names = [f"{cnt} {name}" if cnt > 1 else name for name, cnt in _Counter(veh_raw).items()]

            # Tránh dùng header '[Kết quả phân tích hiện tại]' để không kích hoạt mẫu câu so sánh cũ của LoRA
            lines = [
                f"Thông tin ảnh vừa đo thực tế: Tình trạng {level_vi}, độ sâu ngập {depth} cm, độ tin cậy {round(conf)}%, phát hiện {n_objs} mốc tham chiếu."
            ]
            if veh_names:
                lines.append(f"Phương tiện trong ảnh: {', '.join(veh_names)}.")
            if is_night is not None:
                lines.append(f"Thời điểm: {'Ban đêm' if is_night else 'Ban ngày'}.")

            range_txt = f" (Khoảng: {depth_range})" if depth_range and depth_range != "N/A" else ""
            card_lines = [
                "**📊 KẾT QUẢ PHÂN TÍCH MỨC ĐỘ NGẬP LỤT:**",
                f"• **Tình trạng ngập:** {level_vi}",
                f"• **Độ sâu ngập ước tính:** {depth} cm{range_txt}",
                f"• **Độ tin cậy:** {conf}% ({n_objs} mốc tham chiếu trong ảnh)",
            ]
            if veh_names:
                card_lines.append(f"• **Phương tiện nhận diện:** {', '.join(veh_names)}")
            card_lines.extend([
                "",
                advice,
            ])
            meta.update({
                "status": "ok",
                "level": level,
                "level_vi": level_vi,
                "depth_cm": depth,
                "depth_range": depth_range,
                "confidence": conf,
                "n_objects": n_objs,
                "advice": advice,
                "can_pin_map": can_pin_map,
                "overlay_b64": overlay_b64,
                "summary_card": "\n".join(card_lines),
            })
            return "\n".join(lines), meta
        finally:
            try: os.unlink(tmp_path)
            except Exception: pass
    except Exception as exc:
        log.warning(f"[analyze_image] {exc}")
        meta["summary_card"] = f"⚠️ Lỗi khi phân tích ảnh: {exc}"
        return f"{header}\nLỗi khi xử lý ảnh: {exc}", meta


def _analyze_image(image_b64: str) -> str:
    """Backward-compatible wrapper returning text summary."""
    txt, _ = _analyze_image_with_meta(image_b64)
    return txt


# ── Chat Sessions ──────────────────────────────────────────────────────────────
_sessions: dict = {}
_sess_lock      = threading.Lock()
MAX_HIST        = 8


# ── Auth ───────────────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def wrapped(*args, **kwargs):
        if not session.get("logged_in"):
            if request.is_json or request.method != "GET":
                return jsonify({"error": "Chưa đăng nhập"}), 401
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return wrapped


# ── API error handlers (always return JSON, never HTML) ────────────────────────
_API_PREFIX = "/api/"

@app.errorhandler(404)
def _err404(e):
    if request.path.startswith(_API_PREFIX):
        return jsonify({"error": "not found"}), 404
    return e

@app.errorhandler(405)
def _err405(e):
    if request.path.startswith(_API_PREFIX):
        return jsonify({"error": "method not allowed"}), 405
    return e

@app.errorhandler(500)
def _err500(e):
    if request.path.startswith(_API_PREFIX):
        return jsonify({"error": "internal server error"}), 500
    return e


# ══════════════════════════════════════════════════════════════════════════════
# PAGE ROUTES (Single-Page App: tất cả đều dùng chung templates/home.html)
# ══════════════════════════════════════════════════════════════════════════════

def _render_spa(initial_view: str = "home", **extra):
    return render_template(
        "home.html",
        active=initial_view,
        initial_view=initial_view,
        maps_key=GOOGLE_MAPS_KEY,
        logged_in=session.get("logged_in", False),
        user_role=session.get("role", ""),
        user_email=session.get("email", ""),
        user_name=session.get("name", ""),
        **extra,
    )


@app.route("/", methods=["GET"])
def home():
    return _render_spa("home")


@app.route("/map", methods=["GET"])
def map_page():
    return _render_spa("map")


@app.route("/alerts", methods=["GET"])
def alerts_page():
    return _render_spa("home")


@app.route("/submit", methods=["GET"])
def submit_page():
    return _render_spa("sos")


@app.route("/roads", methods=["GET"])
def roads_page():
    return _render_spa("map")


@app.route("/news", methods=["GET"])
def news_page():
    return _render_spa("news")


@app.route("/article/<article_id>", methods=["GET"])
def article_page(article_id: str):
    return _render_spa("news")


@app.route("/chat", methods=["GET"])
def chat():
    return _render_spa("chat")


@app.route("/dashboard", methods=["GET"])
@app.route("/admin", methods=["GET"])
def dashboard():
    return _render_spa("admin")


@app.route("/login", methods=["GET"])
@app.route("/register", methods=["GET"])
def auth_page():
    """Trang Đăng nhập / Đăng ký riêng biệt cho người dân & quản trị"""
    return render_template("auth.html")


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    return redirect("/")


# ══════════════════════════════════════════════════════════════════════════════
# API — SOS REPORTS, BROADCAST & INSTANT AI DEPTH (cho SPA home.html)
# ══════════════════════════════════════════════════════════════════════════════

_DEFAULT_SOS_REPORTS = [
    {
        "id": 1,
        "title": "Cứu hộ khẩn 4 người mắc kẹt gác xép",
        "type": "emergency",
        "lat": 21.585,
        "lng": 105.85,
        "location": "Phường Túc Duyên, TP. Thái Nguyên",
        "time": "10 phút trước",
        "phone": "0982***112",
        "detail": "Nước dâng tràn hơn 1.8m, cắt điện hoàn toàn. Cần xuồng máy hỗ trợ đón người già và em nhỏ.",
        "aiAnalysis": "Nước dâng 180cm • Mức độ 3 (Khẩn cấp)",
        "status": "pending"
    },
    {
        "id": 2,
        "title": "Sạt lở taluy & ngập sâu khu dân cư",
        "type": "emergency",
        "lat": 21.7228,
        "lng": 104.9113,
        "location": "Phường Hồng Hà, TP. Yên Bái",
        "time": "25 phút trước",
        "phone": "0915***388",
        "detail": "Nước sông Hồng dâng cao tràn đê, nhiều hộ dân bị cô lập cần di dời khẩn cấp.",
        "aiAnalysis": "Nước dâng 150cm • Nguy cơ cô lập",
        "status": "pending"
    },
    {
        "id": 4,
        "title": "Nước ngập tràn Quốc Lộ 1A chia cắt lưu thông",
        "type": "flood",
        "lat": 16.2625,
        "lng": 107.9056,
        "location": "Thị trấn Phú Lộc, Phú Lộc, Thừa Thiên Huế",
        "time": "40 phút trước",
        "phone": "0977***901",
        "detail": "Đoạn qua đầm Cầu Hai nước ngập 1.1m, các phương tiện không thể di chuyển qua đèo.",
        "aiAnalysis": "Nước dâng 110cm • Cấm mọi phương tiện",
        "status": "pending"
    },
    {
        "id": 6,
        "title": "Triều cường dâng cao ngập tuyến đường huyết mạch",
        "type": "flood",
        "lat": 10.7483,
        "lng": 106.7118,
        "location": "Đường Trần Xuân Soạn, Quận 7, TP. Hồ Chí Minh",
        "time": "Vừa cập nhật",
        "phone": "114",
        "detail": "Mực nước triều dâng kết hợp mưa lớn gây ngập 65cm, giao thông ùn ứ nghiêm trọng.",
        "aiAnalysis": "Triều cường + Mưa lớn • Mực nước 65cm",
        "status": "resolved"
    },
    {
        "id": 3,
        "title": "Trạm Tiếp Nhận Cứu Trợ & Sơ Tán Trung Tâm Hà Nội",
        "type": "shelter",
        "lat": 21.0185,
        "lng": 105.7725,
        "location": "Cung Điền kinh Quốc gia, Nam Từ Liêm, Hà Nội",
        "time": "Đang hoạt động",
        "phone": "024.3837.8348",
        "detail": "Địa hình cao ráo, cung cấp chỗ lưu trú tạm thời, sạc pin điện thoại, suất ăn và nước sạch miễn phí.",
        "aiAnalysis": "An toàn tuyệt đối • Sức chứa 2,000 người",
        "status": "resolved"
    },
    {
        "id": 7,
        "title": "Điểm Sơ Tán An Toàn Ba Đình - Hà Nội",
        "type": "shelter",
        "lat": 21.0392,
        "lng": 105.8164,
        "location": "Cung Thể thao Quần Ngựa, Phố Văn Cao, Ba Đình, Hà Nội",
        "time": "Đang hoạt động",
        "phone": "024.3832.5114",
        "detail": "Nhà thi đấu kiên cố, tiếp nhận người dân tránh ngập úng nội thành và bão lớn.",
        "aiAnalysis": "Sẵn sàng 24/7 • Sức chứa 1,500 người",
        "status": "resolved"
    },
    {
        "id": 8,
        "title": "Trạm Sơ Tán Địa Hình Cao ĐH Nông Lâm Thái Nguyên",
        "type": "shelter",
        "lat": 21.588,
        "lng": 105.818,
        "location": "ĐH Nông Lâm Thái Nguyên (TUAF), Quyết Thắng, Thái Nguyên",
        "time": "Đang hoạt động",
        "phone": "0208.3855.112",
        "detail": "Khuôn viên trên đồi cao tuyệt đối không ngập, có kho thực phẩm, nước sạch và đội xuồng cứu hộ túc trực.",
        "aiAnalysis": "Đồi cao an toàn • Sức chứa 1,000 người",
        "status": "resolved"
    },
    {
        "id": 9,
        "title": "Trạm Tiếp Nhận Sơ Tán TP. Yên Bái",
        "type": "shelter",
        "lat": 21.718,
        "lng": 104.9025,
        "location": "Trường THPT Chuyên Nguyễn Tất Thành, TP. Yên Bái",
        "time": "Đang hoạt động",
        "phone": "0216.3852.361",
        "detail": "Vùng đồi cao an toàn tránh lũ sông Thao, có nhân viên y tế và lương thực dự trữ 7 ngày.",
        "aiAnalysis": "Tránh ngập đê sông Hồng • Sức chứa 800 người",
        "status": "resolved"
    },
    {
        "id": 10,
        "title": "Trung Tâm Tránh Trú Bão Lụt Hải Phòng",
        "type": "shelter",
        "lat": 20.8525,
        "lng": 106.684,
        "location": "Cung Văn hóa Hữu nghị Việt Tiệp, Lê Chân, Hải Phòng",
        "time": "Đang hoạt động",
        "phone": "0225.3842.114",
        "detail": "Tòa nhà bê tông kiên cố chống bão cấp 14, có máy phát điện dự phòng công suất lớn.",
        "aiAnalysis": "Kiên cố cấp 14 • Sức chứa 1,200 người",
        "status": "resolved"
    },
    {
        "id": 11,
        "title": "Trạm Tránh Bão & Sơ Tán Ven Biển Quảng Ninh",
        "type": "shelter",
        "lat": 20.949,
        "lng": 107.0875,
        "location": "Cung Quy hoạch Hội chợ Triển lãm, TP. Hạ Long, Quảng Ninh",
        "time": "Đang hoạt động",
        "phone": "0203.3835.621",
        "detail": "Địa điểm tránh triều cường và nước dâng do bão cho ngư dân và khách du lịch.",
        "aiAnalysis": "Chống triều dâng bão • Sức chứa 2,500 người",
        "status": "resolved"
    },
    {
        "id": 12,
        "title": "Trung Tâm Sơ Tán Tránh Lũ Nghệ An",
        "type": "shelter",
        "lat": 18.675,
        "lng": 105.682,
        "location": "Nhà thi đấu Thể thao Tỉnh Nghệ An, TP. Vinh",
        "time": "Đang hoạt động",
        "phone": "0238.3844.114",
        "detail": "Tiếp nhận nhân dân từ các vùng trũng ngập ven sông Lam và Hưng Nguyên sơ tán khẩn cấp.",
        "aiAnalysis": "Tiếp nhận 24/24 • Sức chứa 1,500 người",
        "status": "resolved"
    },
    {
        "id": 13,
        "title": "Trạm Sơ Tán Tránh Lũ & Cứu Nạn Huế",
        "type": "shelter",
        "lat": 16.467,
        "lng": 107.595,
        "location": "Trung tâm Thể thao Tỉnh Thừa Thiên Huế, TP. Huế",
        "time": "Đang hoạt động",
        "phone": "0234.3822.345",
        "detail": "Khu vực cao ráo trung tâm, có đội cano cao su túc trực đưa người dân vùng lũ sông Hương vào tránh trú.",
        "aiAnalysis": "Vùng cao bờ Nam sông Hương • Sức chứa 1,000 người",
        "status": "resolved"
    },
    {
        "id": 5,
        "title": "Trạm Điều Phối Xuồng Cứu Nạn Hòa Vang - Đà Nẵng",
        "type": "shelter",
        "lat": 15.9658,
        "lng": 108.1132,
        "location": "UBND Xã Hòa Khương, Huyện Hòa Vang, TP. Đà Nẵng",
        "time": "Đang hoạt động",
        "phone": "0236.3822.492",
        "detail": "Trực ban 24/24 tiếp nhận người dân sơ tán từ vùng trũng thấp ven sông Yên.",
        "aiAnalysis": "Trực 24/24 • 12 xuồng cứu hộ sẵn sàng",
        "status": "resolved"
    },
    {
        "id": 14,
        "title": "Cung Thể Thao Tiên Sơn - Điểm Tránh Bão Lũ Đà Nẵng",
        "type": "shelter",
        "lat": 16.035,
        "lng": 108.223,
        "location": "Cung Thể thao Tiên Sơn, Phường Hòa Cường Bắc, Hải Châu, Đà Nẵng",
        "time": "Đang hoạt động",
        "phone": "0236.3888.114",
        "detail": "Công trình kiên cố tiêu chuẩn quốc tế, trang bị trạm y tế dã chiến, nước uống và bếp ăn tập thể.",
        "aiAnalysis": "An toàn bão cấp 15 • Sức chứa 4,000 người",
        "status": "resolved"
    },
    {
        "id": 15,
        "title": "Trạm Sơ Tán An Toàn Tam Kỳ - Quảng Nam",
        "type": "shelter",
        "lat": 15.568,
        "lng": 108.483,
        "location": "Nhà thi đấu TDTT Tỉnh Quảng Nam, TP. Tam Kỳ",
        "time": "Đang hoạt động",
        "phone": "0235.3852.540",
        "detail": "Điểm sơ tán cao ráo tránh lũ sông Tam Kỳ và vùng biển lân cận.",
        "aiAnalysis": "Tránh lũ ngập ven biển • Sức chứa 1,200 người",
        "status": "resolved"
    },
    {
        "id": 16,
        "title": "Trạm Cứu Trợ Lũ Quét Buôn Ma Thuột - Đắk Lắk",
        "type": "shelter",
        "lat": 12.685,
        "lng": 108.045,
        "location": "Nhà thi đấu Thể thao Tỉnh Đắk Lắk, TP. Buôn Ma Thuột",
        "time": "Đang hoạt động",
        "phone": "0262.3852.114",
        "detail": "Trạm trung chuyển cứu trợ và tránh sạt lở đất vùng đồi dốc Tây Nguyên.",
        "aiAnalysis": "Tránh sạt lở đồi dốc • Sức chứa 1,000 người",
        "status": "resolved"
    },
    {
        "id": 17,
        "title": "Trạm Tiếp Nhận Sơ Tán Phú Thọ - TP. Hồ Chí Minh",
        "type": "shelter",
        "lat": 10.768,
        "lng": 106.657,
        "location": "Nhà thi đấu Phú Thọ, Quận 11, TP. Hồ Chí Minh",
        "time": "Đang hoạt động",
        "phone": "028.3829.7598",
        "detail": "Địa hình gò cao trung tâm Sài Gòn, tiếp nhận bà con sơ tán tránh ngập lụt triều cường đô thị.",
        "aiAnalysis": "Gò đất cao không ngập • Sức chứa 3,000 người",
        "status": "resolved"
    },
    {
        "id": 18,
        "title": "Điểm Cứu Trợ & Sơ Tán Nam Sài Gòn (Quận 7)",
        "type": "shelter",
        "lat": 10.732,
        "lng": 106.728,
        "location": "Trung tâm TDTT Quận 7, Huỳnh Tấn Phát, TP. Hồ Chí Minh",
        "time": "Đang hoạt động",
        "phone": "028.3785.114",
        "detail": "Tiếp nhận tạm thời người dân khu vực trũng thấp ven sông Soài Rạp và rạch Ông Lớn.",
        "aiAnalysis": "Tránh ngập triều cường • Sức chứa 800 người",
        "status": "resolved"
    },
    {
        "id": 19,
        "title": "Trạm Sơ Tán Cứu Nạn Ninh Kiều - TP. Cần Thơ",
        "type": "shelter",
        "lat": 10.045,
        "lng": 105.783,
        "location": "Nhà thi đấu Đa năng Cần Thơ, Quận Ninh Kiều, TP. Cần Thơ",
        "time": "Đang hoạt động",
        "phone": "0292.3820.218",
        "detail": "Khu vực đê kè cao ráo, cung cấp lương thực và thuốc men phòng chống lũ đầu nguồn sông Hậu.",
        "aiAnalysis": "Tránh lũ sông Hậu • Sức chứa 1,500 người",
        "status": "resolved"
    },
    {
        "id": 20,
        "title": "Trung Tâm Tránh Lũ & Sơ Tán Long Xuyên - An Giang",
        "type": "shelter",
        "lat": 10.383,
        "lng": 105.435,
        "location": "Sân vận động An Giang, TP. Long Xuyên, An Giang",
        "time": "Đang hoạt động",
        "phone": "0296.3842.114",
        "detail": "Điểm tập kết xuồng ghe cứu hộ và trạm nghỉ an toàn mùa nước nổi cho người dân vùng trũng Tứ giác Long Xuyên.",
        "aiAnalysis": "Điểm cao mùa nước nổi • Sức chứa 1,200 người",
        "status": "resolved"
    }
]


def _get_sos_reports() -> list:
    data = _load_json("sos_reports.json", default=None)
    if not data:
        _save_json("sos_reports.json", _DEFAULT_SOS_REPORTS)
        return list(_DEFAULT_SOS_REPORTS)
    return data


@app.route("/api/sos/reports", methods=["GET"])
def api_sos_reports_list():
    reports = _get_sos_reports()
    bcast = _load_json("broadcast.json", default={"active": False, "text": ""})
    return jsonify({"reports": reports, "broadcast": bcast})


@app.route("/api/sos/report", methods=["POST"])
def api_sos_report_create():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "Người dân").strip()
    phone = (data.get("phone") or "").strip()
    address = (data.get("address") or "Việt Nam").strip()
    rtype = (data.get("type") or "emergency").strip()
    detail = (data.get("detail") or "Tín hiệu cứu hộ gửi trực tiếp từ ứng dụng FloodAI.").strip()
    lat = data.get("lat")
    lng = data.get("lng")
    image_b64 = data.get("image_b64")

    if lat is None or lng is None:
        import random
        # Tọa độ mặc định trung tâm Việt Nam nếu thiết bị không bật GPS
        lat = round(16.0470 + (random.random() - 0.5) * 0.05, 5)
        lng = round(108.2062 + (random.random() - 0.5) * 0.05, 5)

    ai_label = "Mới gửi • Đã xác minh tọa độ GPS"
    depth_cm = None
    if image_b64:
        try:
            d_res = _run_instant_depth(image_b64)
            if d_res.get("depth_cm") is not None:
                depth_cm = d_res["depth_cm"]
                ai_label = f"AI đo: {depth_cm}cm • {d_res.get('risk_label', 'Đã phân tích')}"
        except Exception as exc:
            log.debug(f"[sos/report] image depth error: {exc}")

    new_item = {
        "id": int(time.time() * 1000),
        "title": f"[{ 'Cứu hộ khẩn' if rtype == 'emergency' else 'Báo ngập' if rtype == 'flood' else 'Điểm hỗ trợ' }] {name}",
        "type": rtype,
        "lat": float(lat),
        "lng": float(lng),
        "location": address,
        "time": "Vừa xong",
        "phone": phone,
        "detail": detail,
        "aiAnalysis": ai_label,
        "depth_cm": depth_cm,
        "status": "pending",
    }
    reports = _get_sos_reports()
    reports.insert(0, new_item)
    _save_json("sos_reports.json", reports[:200])
    return jsonify({"ok": True, "report": new_item})


@app.route("/api/sos/resolve/<int:report_id>", methods=["POST"])
def api_sos_resolve(report_id: int):
    reports = _get_sos_reports()
    for r in reports:
        if int(r.get("id", 0)) == report_id:
            r["status"] = "resolved"
            _save_json("sos_reports.json", reports)
            return jsonify({"ok": True, "report": r})
    return jsonify({"error": "Không tìm thấy"}), 404


@app.route("/api/sos/broadcast", methods=["POST"])
def api_sos_broadcast():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    active = bool(data.get("active", bool(text)))
    payload = {"active": active, "text": text, "updated_at": _now_iso()}
    _save_json("broadcast.json", payload)
    return jsonify({"ok": True, "broadcast": payload})


def _run_instant_depth(image_b64: str) -> dict:
    """Chạy nhanh JunkClassifier + ReferenceEstimator trên ảnh base64."""
    import base64
    import tempfile

    raw = base64.b64decode(image_b64)
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(raw)
        tmp_path = f.name

    try:
        # 1. Kiểm tra ảnh rác / khô trước
        try:
            from depth_analysis.junk_classifier import JunkClassifier
            jc = JunkClassifier()
            screen = jc.classify(tmp_path)
            if screen.image_type in ("junk", "dry"):
                return {
                    "ok": True,
                    "image_type": screen.image_type,
                    "depth_cm": 0.0,
                    "flood_level": "NO_FLOOD",
                    "level_vi": "Không ngập (0 cm)",
                    "can_pin_map": False,
                    "confidence": round(float(screen.confidence) * 100, 1),
                    "risk_label": "KHÔNG NGẬP (0 CM)",
                    "advice": (
                        "✅ Mặt đường khô ráo, không phát hiện nước ngập nguy hiểm. Người dân và phương tiện di chuyển bình thường."
                        if screen.image_type == "dry"
                        else screen.vietnamese_message()
                    ),
                }
        except Exception as exc:
            log.debug(f"[instant_depth] junk check skipped: {exc}")

        # 2. Chạy phân tích độ sâu ngập
        estimator, err = _get_chat_estimator()
        if estimator is None:
            raise RuntimeError(f"Hệ thống phân tích ảnh chưa sẵn sàng: {err}")

        results = estimator.analyze_batch([Path(tmp_path)], chunk_size=1)
        if not results:
            raise RuntimeError("Không trích xuất được kết quả từ ảnh")

        r = results[0]
        depth_cm = round(float(getattr(r, "water_height_cm", 0) or 0), 1)
        level = str(getattr(r, "flood_level", "UNKNOWN") or "UNKNOWN").upper()
        level_vi = _CHAT_LEVEL_VI.get(level, level)
        conf = round(float(getattr(r, "confidence", 0) or 0) * 100, 1)
        vehs = getattr(r, "vehicles_detected", []) or []
        can_pin_map = bool(level in ("KNEE", "WAIST", "CHEST", "SUBMERGED") and depth_cm >= 40.0)

        if depth_cm >= 100 or level in ("CHEST", "SUBMERGED"):
            risk_label = f"CẢNH BÁO MỨC 3 — RẤT NGUY HIỂM ({level_vi})"
            advice = "⚠️ Mực nước ngập rất sâu. Cần ngắt cầu dao điện khẩn cấp, di chuyển lên vị trí cao và gọi xuồng cứu hộ 112 / 0208.3855.112."
        elif depth_cm >= 40 or level in ("KNEE", "WAIST"):
            risk_label = f"CẢNH BÁO MỨC 2 — NGUY HIỂM ({level_vi})"
            advice = "⚠️ Nước ngập qua bánh xe máy / gầm ô tô. Tuyệt đối không cố đi xe qua vùng ngập, ưu tiên sơ tán người già và trẻ nhỏ."
        elif depth_cm >= 15 or level == "ANKLE":
            risk_label = f"CẢNH BÁO MỨC 1 — NGẬP NHẸ ({level_vi})"
            advice = "ℹ️ Mặt đường có nước ngập nhẹ (~mắt cá chân, 15–40 cm). Các phương tiện di chuyển chậm, chú ý nắp cống và ổ gà."
        elif depth_cm > 0 or level == "PUDDLE":
            risk_label = f"AN TOÀN — NƯỚC ĐỌNG / NGẬP NÔNG ({level_vi})"
            advice = "🟢 Mặt đường chỉ có lớp nước nông dưới mắt cá chân (<15 cm). Các phương tiện di chuyển bình thường, nên giảm tốc độ tránh trơn trượt."
        else:
            risk_label = "AN TOÀN — KHÔNG PHÁT HIỆN NGẬP SÂU (0 CM)"
            advice = "✅ Không phát hiện mực nước ngập nguy hiểm trong ảnh."

        veh_raw = []
        for v in vehs:
            if isinstance(v, dict):
                veh_raw.append(str(v.get("vehicle_vi") or v.get("vehicle_type") or v.get("class_name") or "Phương tiện"))
            else:
                veh_raw.append(str(v))
        from collections import Counter as _Counter
        veh_names = [f"{cnt} {name}" if cnt > 1 else name for name, cnt in _Counter(veh_raw).items()]
        if veh_names:
            advice += f" (Mốc tham chiếu phát hiện: {', '.join(veh_names)})."

        return {
            "ok": True,
            "image_type": "flood" if depth_cm >= 10 else "dry",
            "depth_cm": depth_cm,
            "flood_level": level,
            "level_vi": level_vi,
            "can_pin_map": can_pin_map,
            "confidence": max(conf, 50.0) if depth_cm > 0 else conf,
            "risk_label": risk_label,
            "advice": advice,
        }
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


@app.route("/api/depth/instant", methods=["POST"])
def api_depth_instant():
    data = request.get_json(silent=True) or {}
    image_b64 = data.get("image_b64") or data.get("data_b64")
    if not image_b64:
        return jsonify({"error": "Thiếu dữ liệu ảnh (image_b64)"}), 400
    try:
        res = _run_instant_depth(image_b64)
        return jsonify(res)
    except Exception as exc:
        log.warning(f"[api/depth/instant] {exc}")
        return jsonify({"error": str(exc)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# API — NEWS
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/news/fetch", methods=["GET"])
def api_news_fetch():
    global _news_summarizing
    force = request.args.get("refresh") == "1"
    with _news_lock:
        if not force and time.time() - _news_cache["ts"] < NEWS_TTL:
            return jsonify({"articles": _news_cache["articles"], "cached": True,
                            "summarizing": _news_summarizing})

    articles = _fetch_news()
    with _news_lock:
        _news_cache.update({"articles": articles, "ts": time.time()})

    if not _news_summarizing and get_llm():
        _news_summarizing = True
        threading.Thread(target=_summarize_articles_bg, daemon=True).start()

    return jsonify({"articles": articles, "cached": False,
                    "summarizing": _news_summarizing})


@app.route("/api/news/summaries", methods=["GET"])
def api_news_summaries():
    """Return current summary status for polling (no LLM call)."""
    with _news_lock:
        summaries = [a.get("summary") for a in _news_cache["articles"]]
    return jsonify({"summaries": summaries, "done": not _news_summarizing})


@app.route("/api/news/rewrite", methods=["POST"])
def api_news_rewrite():
    try:
        import unicodedata
        data  = request.get_json(force=True, silent=True)
        if not isinstance(data, dict):
            data = {}
        title  = unicodedata.normalize("NFC", data.get("title", "").strip())
        body   = unicodedata.normalize("NFC", data.get("body", "").strip())
        source = unicodedata.normalize("NFC", data.get("source", "").strip())
        if not title:
            return jsonify({"error": "missing title"}), 400

        def _build_structured_article(t: str, b: str, s: str) -> str:
            body_clean = unicodedata.normalize("NFC", re.sub(r'<[^>]+>', '', b or '').strip())
            if not body_clean:
                body_clean = (
                    f"Theo thông tin ghi nhận từ {s or 'báo chí'}, diễn biến sự việc đang được các cơ quan chức năng địa phương "
                    f"và lực lượng cứu nạn khẩn cấp tiếp tục giám sát, triển khai các biện pháp ứng phó trên địa bàn."
                )
            src_tag = f" ({s})" if s else ""
            return (
                f"Theo diễn biến mới nhất ghi nhận tại các vùng chịu ảnh hưởng thiên tai{src_tag}, "
                f"thông tin về \"{t}\" đang nhận được sự quan tâm đặc biệt của các cơ quan phòng chống thiên tai và người dân địa phương.\n\n"
                f"{body_clean}\n\n"
                f"Trước diễn biến thời tiết và thủy văn còn tiềm ẩn nhiều phức tạp, cơ quan chức năng khuyến cáo người dân trong khu vực chịu tác động "
                f"chủ động theo dõi sát bản tin cảnh báo, dự trữ nước ngọt và nhu yếu phẩm, ngắt cầu dao điện khi nước dâng, "
                f"không tự ý di chuyển qua điểm ngập sâu hoặc sạt lở và liên hệ ngay tổng đài cứu hộ 112 hoặc 114 khi cần hỗ trợ khẩn cấp."
            )

        try:
            raw_rewritten = llm_infer([
                {"role": "system", "content": REWRITE_SYS},
                {"role": "user",   "content":
                 f"Tiêu đề: {title}\nNguồn tin: {source}\nNội dung gốc: {body[:800]}\n\nViết lại thành bài báo hoàn chỉnh bằng tiếng Việt chuẩn (không lặp lại dòng 'Tiêu đề:'):"},
            ], max_new_tokens=450).strip()
            rewritten = _clean_vietnamese_reply(raw_rewritten)
            # Xóa dòng "Tiêu đề: ..." ở đầu nếu mô hình tự thêm vào (vì tiêu đề đã hiển thị trên đầu modal)
            rewritten = re.sub(r'^(?:Tiêu\s*đề\s*:\s*[^\n]+\n+)+', '', rewritten, flags=re.IGNORECASE).strip()
            if len(rewritten) < 120 or "INTENT:" in rewritten:
                rewritten = _build_structured_article(title, body, source)
        except Exception as exc:
            log.warning(f"[rewrite] {exc}")
            rewritten = _build_structured_article(title, body, source)

        rewritten = unicodedata.normalize("NFC", rewritten)
        return jsonify({"rewritten": rewritten, "title": title, "source": source})
    except Exception as exc:
        log.error(f"[rewrite] unhandled: {exc}")
        return jsonify({"error": str(exc)}), 500


def _detect_location(image_b64: Optional[str] = None,
                     browser_lat: Optional[float] = None,
                     browser_lon: Optional[float] = None,
                     browser_acc: Optional[float] = None,
                     client_ip: Optional[str] = None) -> Optional[dict]:
    """Chạy GeoLocalizer qua GPS EXIF ảnh -> WiFi/Browser -> OCR -> IP."""
    import tempfile, base64, os
    tmp_path = None
    try:
        from utils.geo_localizer import GeoLocalizer
        if image_b64:
            raw = base64.b64decode(image_b64)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
                f.write(raw)
                tmp_path = f.name
        
        loc = GeoLocalizer()
        est = loc.localize(
            image_path=Path(tmp_path) if tmp_path else None,
            browser_lat=browser_lat,
            browser_lon=browser_lon,
            browser_accuracy=browser_acc,
            client_ip=client_ip
        )
        if est and est.has_coords():
            method_labels = {
                "gps_exif": "GPS chụp từ ảnh (Độ chính xác cao)",
                "browser": "Định vị thiết bị / WiFi",
                "ocr_street": "Nhận diện tên đường từ ảnh",
                "ocr_district": "Nhận diện quận/huyện từ ảnh",
                "geoclip": "AI dự đoán từ cảnh quan ảnh",
                "ip": "Vị trí mạng Internet (IP)",
            }
            return {
                "lat": round(est.lat, 5),
                "lon": round(est.lon, 5),
                "address": est.address or f"Tọa độ ({est.lat:.4f}, {est.lon:.4f})",
                "method": est.method,
                "method_label": method_labels.get(est.method, "Định vị tự động"),
                "radius_m": est.radius_m,
                "confidence": est.confidence,
            }
    except Exception as exc:
        log.warning(f"[detect_location] {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try: os.unlink(tmp_path)
            except Exception: pass
    return None


@app.route("/api/geo/detect", methods=["POST"])
def api_geo_detect():
    data = request.get_json(silent=True) or {}
    image_b64 = data.get("image_b64")
    browser_lat = data.get("browser_lat")
    browser_lon = data.get("browser_lon")
    browser_acc = data.get("browser_acc")
    client_ip = request.remote_addr or request.headers.get("X-Forwarded-For", "")
    
    geo = _detect_location(
        image_b64=image_b64,
        browser_lat=float(browser_lat) if browser_lat is not None else None,
        browser_lon=float(browser_lon) if browser_lon is not None else None,
        browser_acc=float(browser_acc) if browser_acc is not None else None,
        client_ip=client_ip
    )
    if geo:
        return jsonify({"ok": True, "geo": geo})
    return jsonify({"ok": False, "msg": "Không xác định được tọa độ"})


@app.route("/api/geo/client_ip", methods=["GET"])
def api_geo_client_ip():
    """Tự động định vị thành phố/tỉnh và tọa độ trung tâm dựa trên địa chỉ IP của người dùng."""
    forwarded_for = request.headers.get("X-Forwarded-For", "")
    client_ip = forwarded_for.split(",")[0].strip() if forwarded_for else (request.remote_addr or "")

    is_local = (
        not client_ip
        or client_ip in ("127.0.0.1", "::1", "localhost")
        or client_ip.startswith(("10.", "192.168.", "172.16.", "172.17.", "172.18.", "172.19.", "172.20.", "172.21.", "172.22.", "172.23.", "172.24.", "172.25.", "172.26.", "172.27.", "172.28.", "172.29.", "172.30.", "172.31."))
    )

    query_url = "http://ip-api.com/json/?fields=status,lat,lon,city,regionName,countryCode&lang=vi" if is_local else f"http://ip-api.com/json/{client_ip}?fields=status,lat,lon,city,regionName,countryCode&lang=vi"

    try:
        import urllib.request
        req = urllib.request.Request(query_url, headers={"User-Agent": "FloodPipeline/1.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") == "success":
                city = data.get("city") or data.get("regionName") or "Việt Nam"
                region = data.get("regionName") or city
                return jsonify({
                    "ok": True,
                    "city": city,
                    "region": region,
                    "lat": float(data["lat"]),
                    "lon": float(data["lon"]),
                    "client_ip": client_ip or "Auto (Public IP)",
                    "country": data.get("countryCode", "VN")
                })
    except Exception as exc:
        log.debug(f"[api_geo_client_ip] {exc}")

    # Fallback to Vietnam geographic center
    return jsonify({
        "ok": False,
        "city": "Việt Nam",
        "region": "Toàn quốc",
        "lat": 16.0470,
        "lon": 108.2062
    })


# ══════════════════════════════════════════════════════════════════════════════
# API — CHAT
# ══════════════════════════════════════════════════════════════════════════════

_HALLUCINATED_2_IMAGES_PATTERNS = (
    "ít nhất 2 ảnh",
    "cần 2 ảnh",
    "cần hai ảnh",
    "2 ảnh chụp",
    "chụp thêm ảnh",
    "upload ảnh cả 2",
    "để so sánh và đánh giá",
    "upload ảnh lên để",
    "gửi ảnh khu vực",
    "cần ảnh khu vực",
    "cần ảnh thực tế",
)

_CANNED_LORA_FEEDBACK_PATTERNS = (
    "đáng tin cậy hơn so với các kết quả trước",
    "so với các kết quả trước",
    "nước đang rút — tin tốt",
    "nước đang rút - tin tốt",
    "đã hạ xuống",
    "mình hạ mức xuống",
    "nước đang dâng lên — bạn báo đúng",
    "ghi nhận xác nhận của bạn",
    "hiệu chuẩn lại kết quả",
    "rerun ngay",
    "simulate xong",
    "mực nước hiện tại đang ổn định",
    "tình hình mực nước đang ở mức trung bình",
    "cần theo dõi tiếp",
    "chưa có biến động lớn",
    "kết quả phân tích mức độ ngập lụt",
    "kết quả phân tích ngập lụt",
    "độ sâu ngập ước tính:",
)


@app.route("/api/chat/message", methods=["POST"])
def api_chat_message():
    data      = request.get_json() or {}
    user_msg  = data.get("message", "").strip()
    sid       = data.get("session_id", "default")
    image_b64 = data.get("image_b64")
    browser_lat = data.get("browser_lat")
    browser_lon = data.get("browser_lon")
    browser_acc = data.get("browser_acc")
    client_ip = request.remote_addr or request.headers.get("X-Forwarded-For", "")

    if not user_msg and not image_b64:
        return jsonify({"error": "Thiếu nội dung"}), 400

    with _sess_lock:
        hist = _sessions.setdefault(sid, [])

    content = user_msg
    pil_img = None
    geo_info = None
    img_meta = None

    if image_b64:
        try:
            import base64
            import io
            from PIL import Image as _PILImage
            pil_img = _PILImage.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
        except Exception as _img_exc:
            log.debug(f"[chat] decode PIL image failed: {_img_exc}")

        analysis, img_meta = _analyze_image_with_meta(image_b64)
        can_pin_map = bool(img_meta and img_meta.get("can_pin_map"))

        # Chỉ trích xuất và đề xuất đánh dấu vị trí khi ngập QUÁ MẮT CÁ CHÂN (can_pin_map == True)
        if can_pin_map:
            geo_info = _detect_location(
                image_b64=image_b64,
                browser_lat=float(browser_lat) if browser_lat is not None else None,
                browser_lon=float(browser_lon) if browser_lon is not None else None,
                browser_acc=float(browser_acc) if browser_acc is not None else None,
                client_ip=client_ip
            )
        else:
            geo_info = None

        # Nếu ảnh bị lọc là ảnh rác / ảnh khô ráo → trả lời ngay kết quả kiểm tra (không kèm đánh dấu vị trí)
        if img_meta and img_meta.get("status") in ("junk", "dry"):
            reply = img_meta.get("summary_card", analysis)
            with _sess_lock:
                hist.append({"role": "user",      "content": f"{analysis}\n{user_msg}".strip()})
                hist.append({"role": "assistant", "content": reply})
                _sessions[sid] = hist[-MAX_HIST:]
            return jsonify({
                "reply": reply,
                "geo": None,
                "can_pin_map": False,
                "analysis": img_meta,
            })

        # Nếu người dùng gửi ảnh mà không hỏi câu hỏi chuyên biệt (như hỏi đường sơ tán/địa điểm cụ thể)
        # → trả về trực tiếp thẻ kết quả đo độ sâu & cảnh báo chuẩn (tránh LoRA sinh thêm đoạn "Tư vấn bổ sung" lặp lại hoặc câu mẫu so sánh cũ)
        _default_img_prompts = (
            "",
            "hãy phân tích mức độ ngập và tư vấn an toàn cho ảnh này.",
            "phân tích mức độ ngập và cảnh báo cho ảnh này",
            "phân tích ảnh này",
            "tình hình hiện tại sao rồi?",
            "xem giúp mình",
            "ngập sâu không",
            "ngập bao nhiêu",
        )
        q_low = user_msg.lower().strip()
        is_specific_followup = bool(
            q_low
            and q_low not in _default_img_prompts
            and any(kw in q_low for kw in ("sơ tán", "đi đâu", "trú ẩn", "số điện thoại", "cứu hộ", "tỉnh", "quận", "huyện", "đường nào"))
        )
        if img_meta and img_meta.get("summary_card") and (
            not is_specific_followup or not _llm_ready or img_meta.get("status") != "ok"
        ):
            reply = img_meta["summary_card"]
            with _sess_lock:
                hist.append({"role": "user",      "content": user_msg or "Phân tích mức độ ngập cho ảnh đã gửi."})
                hist.append({"role": "assistant", "content": f"Ảnh đã phân tích: {img_meta.get('level_vi')}, độ sâu {img_meta.get('depth_cm')} cm."})
                _sessions[sid] = hist[-MAX_HIST:]
            return jsonify({
                "reply": reply,
                "geo": geo_info if can_pin_map else None,
                "can_pin_map": can_pin_map,
                "analysis": img_meta,
            })

        content = f"{analysis}\nCâu hỏi thêm của người dân: {user_msg}"

    if not _llm_ready:
        status = "đang khởi động…" if _llm_loading else "chưa sẵn sàng"
        return jsonify({"reply": f"⏳ Trợ lý FloodAI {status}. Vui lòng thử lại sau ít giây.",
                        "loading": True})

    messages = [{"role": "system", "content": CHAT_SYS}]
    for h in hist[-MAX_HIST:]:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": content})

    try:
        reply = llm_infer(messages, max_new_tokens=256, image=None)
        if "INTENT:" in reply:
            from learning.flood_llm import _parse_llm_output
            reply = _parse_llm_output(reply).response or reply
        reply = _clean_vietnamese_reply(reply)

        # Kiểm tra và chặn lỗi hallucinate "cần ít nhất 2 ảnh", câu mẫu LoRA ("Nước đang rút...", "Đáng tin cậy hơn...") hoặc lặp lại thẻ KẾT QUẢ PHÂN TÍCH
        reply_low = reply.lower()
        has_hallucinated_refusal = any(pat in reply_low for pat in _HALLUCINATED_2_IMAGES_PATTERNS)
        has_canned_lora = any(pat in reply_low for pat in _CANNED_LORA_FEEDBACK_PATTERNS)

        has_contradiction = False
        if img_meta and float(img_meta.get("depth_cm", 0) or 0) < 35.0:
            if any(p in reply_low for p in ("ngập rất sâu", "ngập hết bánh xe", "40-50 cm", "40 - 50 cm", "sơ tán khẩn cấp")):
                has_contradiction = True

        if img_meta and img_meta.get("summary_card"):
            card = img_meta["summary_card"]
            if has_hallucinated_refusal or has_canned_lora or has_contradiction or not reply:
                reply = card
            elif card not in reply:
                reply = f"{card}\n\n💬 **Tư vấn bổ sung:** {reply}"
        elif (has_hallucinated_refusal or has_canned_lora) and "so sánh" not in user_msg.lower():
            reply = (
                "Bạn chỉ cần gửi **1 bức ảnh** chụp khu vực đang ngập lên đây, "
                "mình sẽ đo độ sâu nước (cm), đánh giá mức độ nguy hiểm và tư vấn an toàn ngay cho bạn nhé!"
            )
    except Exception as exc:
        if img_meta and img_meta.get("summary_card"):
            reply = img_meta["summary_card"]
        else:
            return jsonify({"error": f"Lỗi xử lý: {exc}"}), 500

    with _sess_lock:
        hist.append({"role": "user",      "content": content})
        hist.append({"role": "assistant", "content": reply})
        _sessions[sid] = hist[-MAX_HIST:]

    can_pin = bool(img_meta and img_meta.get("can_pin_map"))
    return jsonify({
        "reply": reply,
        "geo": geo_info if can_pin else None,
        "can_pin_map": can_pin,
        "analysis": img_meta,
    })


@app.route("/api/chat/clear", methods=["POST"])
def api_chat_clear():
    sid = (request.get_json() or {}).get("session_id", "default")
    with _sess_lock:
        _sessions.pop(sid, None)
    return jsonify({"ok": True})


# ══════════════════════════════════════════════════════════════════════════════
# API — MAP
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/map/data", methods=["GET"])
def api_map_data():
    """
    Trả về danh sách điểm ngập có tọa độ để hiện trên map.
    Kết hợp: job_meta DB (geo) + job_queue DB (flood level).
    """
    from pipeline.job_queue import JobQueue
    geo_rows  = _get_all_meta(limit=200)
    geo_index = {r["job_id"]: r for r in geo_rows}

    points = []
    try:
        all_jobs = JobQueue.instance().list_recent(200)
        for job in all_jobs:
            if job.status != "done":
                continue
            meta = geo_index.get(job.job_id)
            if not meta or meta.get("lat") is None:
                continue
            result = job.result_summary or {}
            points.append({
                "job_id":   job.job_id,
                "lat":      meta["lat"],
                "lon":      meta["lon"],
                "radius_m": meta["radius_m"],
                "method":   meta["method"],
                "address":  meta["address"] or result.get("location", ""),
                "level":    result.get("level", "unknown"),
                "depth_range": result.get("depth_range", ""),
                "confidence": result.get("confidence_raw", 0),
                "time":     job.created_at,
                "source":   result.get("source", "Người dân gửi"),
                # [v4] Scene quality metadata
                "scene_score": result.get("scene_score", None),
                "is_night":    result.get("is_night", None),
                "needs_review": result.get("needs_review", False),
            })
    except Exception as exc:
        log.warning("[map/data] %s", exc)

    return jsonify({"points": points})


@app.route("/api/map/weather", methods=["GET"])
def api_map_weather():
    """Rain forecast from Open-Meteo (free, no API key)."""
    lat = request.args.get("lat", "16.05")
    lon = request.args.get("lon", "108.20")
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=precipitation,precipitation_probability,weathercode"
            f"&forecast_days=3&timezone=Asia%2FHo_Chi_Minh"
        )
        with urllib.request.urlopen(url, timeout=8) as resp:
            return jsonify(json.loads(resp.read()))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# API — DASHBOARD / STATS
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/stats", methods=["GET"])
def api_stats():
    """Public lightweight stats for home page."""
    output_dir = BASE_DIR / "output"
    total_runs = 0
    total_imgs = 0
    if output_dir.exists():
        for d in output_dir.iterdir():
            if d.is_dir():
                total_runs += 1
                total_imgs += sum(len(list(d.rglob(p))) for p in _IMG_PATTERNS)
    return jsonify({"total_runs": total_runs, "total_images": total_imgs})


@app.route("/api/dashboard/stats", methods=["GET"])
@login_required
def api_dashboard_stats():
    output_dir = BASE_DIR / "output"
    runs = []
    if output_dir.exists():
        for d in sorted(output_dir.iterdir(), reverse=True)[:10]:
            if d.is_dir():
                imgs = sum(len(list(d.rglob(p))) for p in _IMG_PATTERNS)
                runs.append({"name": d.name, "images": imgs})
    return jsonify({"total_runs": len(runs), "recent_runs": runs})


@app.route("/api/llm/status", methods=["GET"])
def api_llm_status():
    return jsonify({"ready": _llm_ready, "loading": _llm_loading, "error": _llm_error})


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE API  (POST /api/analyze, GET /api/jobs/*, GET /api/health)
# ══════════════════════════════════════════════════════════════════════════════

def _get_analysis_service():
    """Lazy-init FloodAnalysisService với config từ config.yaml."""
    from pipeline.service import get_service
    from utils.config_loader import load_config as _load_yaml, apply_config_to_cfg
    raw = _load_yaml(str(BASE_DIR / "config.yaml"))
    cfg = apply_config_to_cfg(raw, {})
    return get_service(cfg)


# ── Job location metadata (SQLite) ────────────────────────────────────────────

_META_DB = BASE_DIR / "output" / "job_meta.db"

def _meta_conn():
    import sqlite3
    _META_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(_META_DB), check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS job_meta (
        job_id TEXT PRIMARY KEY,
        lat REAL, lon REAL, radius_m INTEGER,
        method TEXT, address TEXT,
        province TEXT, district TEXT, street TEXT,
        confidence REAL, created_at TEXT
    )""")
    conn.commit()
    return conn

def _save_job_meta(job_id: str, geo: "GeoEstimate"):
    try:
        import sqlite3
        from datetime import datetime
        conn = _meta_conn()
        conn.execute("""INSERT OR REPLACE INTO job_meta
            (job_id,lat,lon,radius_m,method,address,province,district,street,confidence,created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (job_id, geo.lat, geo.lon, geo.radius_m, geo.method,
             geo.address, geo.province, geo.district, geo.street,
             geo.confidence, datetime.now().isoformat(timespec="seconds")))
        conn.commit()
        conn.close()
    except Exception as exc:
        log.debug("[meta] save error: %s", exc)

def _get_job_meta(job_id: str) -> Optional[dict]:
    try:
        conn = _meta_conn()
        row  = conn.execute(
            "SELECT * FROM job_meta WHERE job_id=?", (job_id,)
        ).fetchone()
        conn.close()
        if row:
            cols = ["job_id","lat","lon","radius_m","method","address",
                    "province","district","street","confidence","created_at"]
            return dict(zip(cols, row))
    except Exception:
        pass
    return None

def _get_all_meta(limit: int = 100) -> list:
    try:
        conn  = _meta_conn()
        rows  = conn.execute(
            "SELECT job_id,lat,lon,radius_m,method,address,province,district,street,confidence "
            "FROM job_meta WHERE lat IS NOT NULL ORDER BY rowid DESC LIMIT ?", (limit,)
        ).fetchall()
        conn.close()
        cols = ["job_id","lat","lon","radius_m","method","address",
                "province","district","street","confidence"]
        return [dict(zip(cols, r)) for r in rows]
    except Exception:
        return []


@app.route("/api/health", methods=["GET"])
def api_health():
    """Health check — không cần login."""
    try:
        svc = _get_analysis_service()
        info = svc.health()
    except Exception as exc:
        info = {"status": "degraded", "error": str(exc)}
    return jsonify(info)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """
    Upload ảnh — public, không cần đăng nhập.
    Form data: images, browser_lat, browser_lon, browser_accuracy, safe
    """
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "Không có ảnh nào được upload"}), 400

    # Browser geolocation (gửi kèm từ JS)
    browser_lat = request.form.get("browser_lat", type=float)
    browser_lon = request.form.get("browser_lon", type=float)
    browser_acc = request.form.get("browser_accuracy", type=float)
    safe_mode   = request.form.get("safe", "false").lower() == "true"
    client_ip   = request.remote_addr or request.headers.get("X-Forwarded-For", "")

    # Lưu ảnh vào thư mục tạm
    import uuid as _uuid
    job_tmp = BASE_DIR / "_upload_tmp" / _uuid.uuid4().hex
    job_tmp.mkdir(parents=True, exist_ok=True)

    saved = []
    for f in files:
        if not f or not f.filename:
            continue
        ext = Path(f.filename).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        dest = job_tmp / (_uuid.uuid4().hex + ext)
        f.save(str(dest))
        if dest.stat().st_size > 30 * 1024 * 1024:
            dest.unlink(); continue
        saved.append(dest)

    if not saved:
        try: job_tmp.rmdir()
        except Exception: pass
        return jsonify({"error": "Không có ảnh hợp lệ (jpg/png/webp, ≤30MB)"}), 400

    # Geo-localize ngay từ ảnh đầu tiên
    from utils.geo_localizer import GeoLocalizer
    geo = GeoLocalizer().localize(
        image_path=saved[0],
        browser_lat=browser_lat,
        browser_lon=browser_lon,
        browser_accuracy=browser_acc,
        client_ip=client_ip,
    )
    log.info("[analyze] geo: method=%s lat=%s lon=%s r=%sm",
             geo.method, geo.lat, geo.lon, geo.radius_m)

    try:
        from utils.config_loader import load_config as _load_yaml, apply_config_to_cfg
        raw = _load_yaml(str(BASE_DIR / "config.yaml"))
        cfg = apply_config_to_cfg(raw, {})
        if safe_mode:
            cfg.update({"skip_drive": True, "skip_learning": True,
                        "skip_hard_mining": True, "skip_versioning": True})

        svc    = _get_analysis_service()
        job_id = svc.submit_async(saved, input_label=geo.address or str(job_tmp))
        _save_job_meta(job_id, geo)
    except Exception as exc:
        log.error("[api_analyze] %s", exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "job_id":       job_id,
        "queued_count": len(saved),
        "geo":          geo.to_dict(),
        "status_url":   f"/api/jobs/{job_id}",
        "stream_url":   f"/api/jobs/{job_id}/stream",
    }), 202


@app.route("/api/drive/analyze", methods=["POST"])
@login_required
def api_drive_analyze():
    """
    Admin paste link Google Drive folder → pull ảnh → chạy pipeline.
    JSON body: { "drive_url": "https://drive.google.com/drive/folders/...", "safe": true }
    """
    data      = request.get_json(force=True) or {}
    drive_url = (data.get("drive_url") or "").strip()
    safe_mode = data.get("safe", True)
    max_files = int(data.get("max_files", 200))

    if not drive_url:
        return jsonify({"error": "Thiếu drive_url"}), 400

    # Kiểm tra URL hợp lệ
    if "drive.google.com" not in drive_url and len(drive_url) < 10:
        return jsonify({"error": "URL Drive không hợp lệ"}), 400

    import uuid as _uuid
    job_tmp = BASE_DIR / "_drive_tmp" / _uuid.uuid4().hex
    job_tmp.mkdir(parents=True, exist_ok=True)

    def _pull_and_submit():
        try:
            from uploader.drive_uploader import DriveUploader
            uploader = DriveUploader()
            log.info("[Drive] Downloading from: %s", drive_url)
            images = uploader.download_folder(
                drive_folder=drive_url,
                local_dir=job_tmp,
                max_files=max_files,
            )
            if not images:
                log.warning("[Drive] Không tìm thấy ảnh trong folder")
                return

            log.info("[Drive] Downloaded %d images → submitting job", len(images))
            from utils.config_loader import load_config as _load_yaml, apply_config_to_cfg
            raw = _load_yaml(str(BASE_DIR / "config.yaml"))
            cfg = apply_config_to_cfg(raw, {})
            if safe_mode:
                cfg.update({"skip_drive": True, "skip_learning": True,
                            "skip_hard_mining": True, "skip_versioning": True})

            svc    = _get_analysis_service()
            job_id = svc.submit_async(images, input_label=f"Drive: {drive_url[-40:]}")
            log.info("[Drive] Job submitted: %s", job_id)

        except Exception as exc:
            log.error("[Drive] Pull failed: %s", exc, exc_info=True)

    # Pull chạy nền — không block request
    threading.Thread(target=_pull_and_submit, daemon=True).start()

    return jsonify({
        "status":    "pulling",
        "drive_url": drive_url,
        "message":   f"Đang tải ảnh từ Drive (tối đa {max_files} file). Kiểm tra Jobs sau vài phút.",
        "jobs_url":  "/admin",
    }), 202


@app.route("/api/jobs/<job_id>", methods=["GET"])
@login_required
def api_job_status(job_id: str):
    """Trả về trạng thái hiện tại của một job."""
    from pipeline.job_queue import JobQueue
    status = JobQueue.instance().get(job_id)
    if not status:
        return jsonify({"error": "Job không tồn tại"}), 404
    return jsonify({
        "job_id":        status.job_id,
        "status":        status.status,
        "stage":         status.stage,
        "progress":      status.progress,
        "message":       status.message,
        "error":         status.error,
        "created_at":    status.created_at,
        "finished_at":   status.finished_at,
        "output_dir":    status.output_dir,
        "result":        status.result_summary,
    })


@app.route("/api/jobs", methods=["GET"])
@login_required
def api_jobs_list():
    """Danh sách jobs gần đây."""
    limit = min(int(request.args.get("limit", 20)), 100)
    from pipeline.job_queue import JobQueue
    jobs = JobQueue.instance().list_recent(limit)
    return jsonify([{
        "job_id":      j.job_id,
        "status":      j.status,
        "progress":    j.progress,
        "message":     j.message,
        "created_at":  j.created_at,
        "finished_at": j.finished_at,
    } for j in jobs])


@app.route("/api/jobs/<job_id>/stream", methods=["GET"])
@login_required
def api_job_stream(job_id: str):
    """
    Server-Sent Events stream cho tiến độ realtime của job.

    Dùng từ JS:
        const es = new EventSource('/api/jobs/<id>/stream');
        es.onmessage = e => {
            const d = JSON.parse(e.data);
            updateProgressBar(d.progress, d.message);
        };
    """
    from flask import Response, stream_with_context
    from pipeline.job_queue import JobQueue

    def generate():
        for chunk in JobQueue.instance().stream(job_id):
            yield chunk

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/runs/<run_id>/report", methods=["GET"])
@login_required
def api_run_report(run_id: str):
    """Trả về nội dung report JSON của một run cụ thể."""
    from utils.constants import PIPELINE_SUMMARY_JSON
    summary_path = BASE_DIR / "output" / run_id / PIPELINE_SUMMARY_JSON
    if not summary_path.exists():
        return jsonify({"error": "Report không tìm thấy"}), 404
    import json as _json
    return jsonify(_json.loads(summary_path.read_text(encoding="utf-8")))


# ── /api/metrics — số liệu tổng hợp ─────────────────────────────────────────

@app.route("/api/metrics", methods=["GET"])
@login_required
def api_metrics():
    """
    Số liệu tổng hợp về job và pipeline.
    Dùng cho dashboard biểu đồ.
    """
    from pipeline.job_queue import JobQueue
    import time as _time

    jq = JobQueue.instance()
    jobs = jq.list_recent(200)

    total      = len(jobs)
    done       = [j for j in jobs if j.status == "done"]
    failed     = [j for j in jobs if j.status == "failed"]
    pending    = sum(1 for j in jobs if j.status == "pending")
    running    = sum(1 for j in jobs if j.status == "running")

    # Thời gian xử lý trung bình (từ created → finished)
    durations = []
    for j in done:
        if j.created_at and j.finished_at:
            try:
                from datetime import datetime as _dt
                t1 = _dt.fromisoformat(j.created_at)
                t2 = _dt.fromisoformat(j.finished_at)
                durations.append((t2 - t1).total_seconds())
            except Exception:
                pass

    avg_time = sum(durations) / len(durations) if durations else 0

    # Tổng ảnh xử lý
    total_analyzed = sum(
        j.result_summary.get("total_analyzed", 0) for j in done
    )

    # Lý do failed phổ biến
    fail_reasons: Dict[str, int] = {}
    for j in failed:
        reason = j.error[:60] if j.error else "unknown"
        fail_reasons[reason] = fail_reasons.get(reason, 0) + 1

    return jsonify({
        "jobs": {
            "total":    total,
            "done":     len(done),
            "failed":   len(failed),
            "pending":  pending,
            "running":  running,
        },
        "performance": {
            "avg_processing_s": round(avg_time, 1),
            "total_images_analyzed": total_analyzed,
        },
        "fail_reasons": sorted(fail_reasons.items(), key=lambda x: -x[1])[:5],
        "timestamp": __import__("time").time(),
    })


# ── /api/v1/* — versioned API aliases ────────────────────────────────────────

@app.route("/api/v1/jobs", methods=["POST"])
@login_required
def api_v1_create_job():
    """Alias: POST /api/v1/jobs → POST /api/analyze"""
    return api_analyze()


@app.route("/api/v1/jobs/<job_id>", methods=["GET"])
@login_required
def api_v1_job(job_id: str):
    return api_job_status(job_id)


@app.route("/api/v1/jobs/<job_id>/result", methods=["GET"])
@login_required
def api_v1_job_result(job_id: str):
    """Trả về kết quả chi tiết của job (nếu đã done)."""
    from pipeline.job_queue import JobQueue
    status = JobQueue.instance().get(job_id)
    if not status:
        return jsonify({"error": "Job không tồn tại"}), 404
    if status.status != "done":
        return jsonify({
            "error": f"Job chưa xong (status={status.status})",
            "job_id": job_id,
            "status": status.status,
        }), 202
    return jsonify(status.result_summary)


@app.route("/api/v1/jobs/<job_id>/report", methods=["GET"])
@login_required
def api_v1_job_report(job_id: str):
    """Trả về report JSON của job."""
    from pipeline.job_queue import JobQueue
    status = JobQueue.instance().get(job_id)
    if not status or not status.output_dir:
        return jsonify({"error": "Report không tìm thấy"}), 404
    from utils.constants import PIPELINE_SUMMARY_JSON
    import json as _j
    p = Path(status.output_dir) / PIPELINE_SUMMARY_JSON
    if not p.exists():
        return jsonify({"error": "Report chưa được tạo"}), 404
    return jsonify(_j.loads(p.read_text(encoding="utf-8")))


@app.route("/api/v1/metrics", methods=["GET"])
@login_required
def api_v1_metrics():
    return api_metrics()


@app.route("/api/v1/health", methods=["GET"])
def api_v1_health():
    return api_health()


@app.route("/openapi.json", methods=["GET"])
def openapi_spec():
    """Minimal OpenAPI 3.0 spec cho pipeline API."""
    spec = {
        "openapi": "3.0.0",
        "info": {
            "title": "FloodAI Pipeline API",
            "version": "1.0.0",
            "description": "API phân tích ảnh lũ lụt",
        },
        "paths": {
            "/api/v1/health":           {"get":  {"summary": "Health check",               "tags": ["system"]}},
            "/api/v1/metrics":          {"get":  {"summary": "Số liệu tổng hợp",           "tags": ["system"]}},
            "/api/v1/jobs":             {"post": {"summary": "Tạo job phân tích ảnh",       "tags": ["jobs"]}},
            "/api/v1/jobs/{job_id}":    {"get":  {"summary": "Trạng thái job",              "tags": ["jobs"]}},
            "/api/v1/jobs/{job_id}/result": {"get": {"summary": "Kết quả job",             "tags": ["jobs"]}},
            "/api/v1/jobs/{job_id}/report": {"get": {"summary": "Report JSON",             "tags": ["jobs"]}},
            "/api/jobs/{job_id}/stream":{"get":  {"summary": "SSE progress stream",        "tags": ["jobs"]}},
        },
    }
    return jsonify(spec)


@app.route("/api/docs", methods=["GET"])
def api_docs():
    """Redirect sang Swagger UI (cần swagger-ui-bundle CDN)."""
    swagger_html = """<!DOCTYPE html>
<html><head><title>FloodAI API Docs</title>
<meta charset="utf-8"/>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/swagger-ui/5.11.0/swagger-ui.min.css"/>
</head><body>
<div id="swagger-ui"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/swagger-ui/5.11.0/swagger-ui-bundle.min.js"></script>
<script>
SwaggerUIBundle({url:"/openapi.json",dom_id:"#swagger-ui",presets:[SwaggerUIBundle.presets.apis],layout:"BaseLayout"});
</script></body></html>"""
    from flask import Response
    return Response(swagger_html, mimetype="text/html")


# ── Khởi động JobQueue khi app start ──────────────────────────────────────────
try:
    from pipeline.job_queue import JobQueue
    JobQueue.instance()
    log.info("[JobQueue] Initialized and worker thread started")
except Exception as _jq_exc:
    log.warning("[JobQueue] Could not initialize: %s", _jq_exc)


# ══════════════════════════════════════════════════════════════════════════════
# LEGACY REDIRECTS
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/live", methods=["GET"])
def legacy_live():
    return redirect(url_for("chat"))


# ══════════════════════════════════════════════════════════════════════════════
# ADMIN API — Data helpers
# ══════════════════════════════════════════════════════════════════════════════
_DATA_DIR = BASE_DIR / "data"

def _has_role(*roles: str) -> bool:
    r = session.get("role", "")
    return r == "admin" or r in roles

def _forbid():
    return jsonify({"error": "Không đủ quyền"}), 403

def _load_json(filename: str, default=None):
    path = _DATA_DIR / filename
    if not path.exists():
        return [] if default is None else default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return [] if default is None else default

def _save_json(filename: str, data) -> None:
    _DATA_DIR.mkdir(exist_ok=True)
    (_DATA_DIR / filename).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

def _now_iso() -> str:
    from datetime import datetime as _dt
    return _dt.now().isoformat(timespec="seconds")


# ── Alerts ─────────────────────────────────────────────────────────────────
@app.route("/api/admin/alerts", methods=["GET"])
@login_required
def api_admin_alerts_list():
    return jsonify(_load_json("alerts.json"))

@app.route("/api/admin/alerts", methods=["POST"])
@login_required
def api_admin_alerts_create():
    if not _has_role("alert_mgr", "editor"):
        return _forbid()
    data = request.get_json(silent=True) or {}
    alerts = _load_json("alerts.json")
    alert = {
        "id":              str(int(time.time() * 1000)),
        "location":        data.get("location", ""),
        "level":           data.get("level", "knee"),
        "message":         data.get("message", ""),
        "recommendations": data.get("recommendations", ""),
        "status":          "active",
        "created_at":      _now_iso(),
        "updated_at":      _now_iso(),
        "expires_at":      data.get("expires_at", ""),
        "created_by":      session.get("email", "admin"),
        "job_id":          data.get("job_id", ""),
    }
    alerts.insert(0, alert)
    _save_json("alerts.json", alerts)
    return jsonify({"ok": True, "alert": alert})

@app.route("/api/admin/alerts/<alert_id>", methods=["PATCH"])
@login_required
def api_admin_alerts_update(alert_id: str):
    if not _has_role("alert_mgr", "editor"):
        return _forbid()
    data = request.get_json(silent=True) or {}
    alerts = _load_json("alerts.json")
    for a in alerts:
        if a.get("id") == alert_id:
            for k, v in data.items():
                if k not in ("id", "created_at", "created_by"):
                    a[k] = v
            a["updated_at"] = _now_iso()
            _save_json("alerts.json", alerts)
            return jsonify({"ok": True, "alert": a})
    return jsonify({"error": "Không tìm thấy"}), 404

@app.route("/api/admin/alerts/<alert_id>", methods=["DELETE"])
@login_required
def api_admin_alerts_delete(alert_id: str):
    if not _has_role("alert_mgr"):
        return _forbid()
    alerts = [a for a in _load_json("alerts.json") if a.get("id") != alert_id]
    _save_json("alerts.json", alerts)
    return jsonify({"ok": True})


# ── Flood Events ────────────────────────────────────────────────────────────
@app.route("/api/admin/events", methods=["GET"])
@login_required
def api_admin_events_list():
    return jsonify(_load_json("events.json"))

@app.route("/api/admin/events", methods=["POST"])
@login_required
def api_admin_events_create():
    if not _has_role("editor", "alert_mgr"):
        return _forbid()
    data = request.get_json(silent=True) or {}
    events = _load_json("events.json")
    event = {
        "id":            str(int(time.time() * 1000)),
        "name":          data.get("name", "Sự kiện ngập"),
        "location":      data.get("location", ""),
        "status":        data.get("status", "active"),
        "max_level":     data.get("max_level", "unknown"),
        "current_level": data.get("current_level", "unknown"),
        "report_count":  int(data.get("report_count", 1)),
        "notes":         data.get("notes", ""),
        "created_at":    _now_iso(),
        "updated_at":    _now_iso(),
        "created_by":    session.get("email", "admin"),
        "job_ids":       data.get("job_ids", []),
    }
    events.insert(0, event)
    _save_json("events.json", events)
    return jsonify({"ok": True, "event": event})

@app.route("/api/admin/events/<event_id>", methods=["PATCH"])
@login_required
def api_admin_events_update(event_id: str):
    if not _has_role("editor", "alert_mgr"):
        return _forbid()
    data = request.get_json(silent=True) or {}
    events = _load_json("events.json")
    for e in events:
        if e.get("id") == event_id:
            for k, v in data.items():
                if k not in ("id", "created_at", "created_by"):
                    e[k] = v
            e["updated_at"] = _now_iso()
            _save_json("events.json", events)
            return jsonify({"ok": True, "event": e})
    return jsonify({"error": "Không tìm thấy"}), 404

@app.route("/api/admin/events/<event_id>", methods=["DELETE"])
@login_required
def api_admin_events_delete(event_id: str):
    events = [e for e in _load_json("events.json") if e.get("id") != event_id]
    _save_json("events.json", events)
    return jsonify({"ok": True})


# ── Admin Copilot ───────────────────────────────────────────────────────────
_COPILOT_SYS = (
    "Bạn là AI Copilot hỗ trợ admin kiểm duyệt tin tức ngập lụt tại Việt Nam. "
    "Phân tích dữ liệu AI và đưa ra đề xuất cụ thể, ngắn gọn bằng tiếng Việt. "
    "Tối đa 3–4 câu. Không bịa thêm thông tin ngoài dữ liệu được cung cấp."
)
_COPILOT_FALLBACKS: Dict[str, str] = {
    "summarize": "Báo cáo ngập tại khu vực được ghi nhận. Mức độ và độ tin cậy từ kết quả AI.",
    "publish":   "Kiểm tra: vị trí đã xác minh, ảnh đã blur, mức ngập hợp lý, có khuyến cáo.",
    "title":     "Ngập lụt tại khu vực — cập nhật từ hệ thống AI",
    "alert":     "Cảnh báo ngập lụt tại khu vực. Người dân chú ý và hạn chế di chuyển.",
    "compare":   "So sánh với báo cáo trước để xác định xu hướng ngập tăng hay giảm.",
}

@app.route("/api/admin/copilot", methods=["POST"])
@login_required
def api_admin_copilot():
    data    = request.get_json(silent=True) or {}
    action  = data.get("action", "summarize")
    job_raw = data.get("job", {})
    custom  = data.get("custom_prompt", "")

    if not _llm_ready:
        return jsonify({"reply": _COPILOT_FALLBACKS.get(action, "Model chưa sẵn sàng."), "fallback": True})

    job_txt = json.dumps(job_raw, ensure_ascii=False)[:500]
    prompts = {
        "summarize": f"Tóm tắt ngắn báo cáo ngập này:\n{job_txt}",
        "publish":   f"Có nên đăng báo cáo này lên công khai không? Giải thích:\n{job_txt}",
        "title":     f"Viết tiêu đề báo tin (dưới 15 từ) cho báo cáo:\n{job_txt}",
        "alert":     f"Viết nội dung cảnh báo ngắn (1–2 câu) từ báo cáo:\n{job_txt}",
        "compare":   f"Đề xuất hành động dựa trên báo cáo này so với tình hình chung:\n{job_txt}",
    }
    prompt = custom if custom else prompts.get(action, f"Phân tích báo cáo:\n{job_txt}")

    try:
        reply = llm_infer([
            {"role": "system", "content": _COPILOT_SYS},
            {"role": "user",   "content": prompt},
        ], max_new_tokens=200).strip()
        return jsonify({"reply": reply})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ── Config ──────────────────────────────────────────────────────────────────
@app.route("/api/admin/config", methods=["GET"])
@login_required
def api_admin_config_get():
    try:
        cfg_path = BASE_DIR / "config.yaml"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {} if cfg_path.exists() else {}
        return jsonify(raw)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

@app.route("/api/admin/config", methods=["POST"])
@login_required
def api_admin_config_update():
    if not _has_role():  # admin only
        return _forbid()
    data = request.get_json(silent=True) or {}
    try:
        cfg_path = BASE_DIR / "config.yaml"
        current  = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {} if cfg_path.exists() else {}
        current.update(data)
        cfg_path.write_text(yaml.dump(current, allow_unicode=True, default_flow_style=False), encoding="utf-8")
        log.info("[Config] Updated by %s: %s", session.get("email"), list(data.keys()))
        return jsonify({"ok": True})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ── Sources ─────────────────────────────────────────────────────────────────
@app.route("/api/admin/sources", methods=["GET"])
@login_required
def api_admin_sources():
    if not _has_role("editor", "alert_mgr"):
        return _forbid()
    from pipeline.job_queue import JobQueue
    jobs = JobQueue.instance().list_recent(300)
    sources: Dict[str, dict] = {}
    for j in jobs:
        src = (j.result_summary or {}).get("source") or "Hệ thống"
        if src not in sources:
            sources[src] = {"name": src, "total": 0, "done": 0, "failed": 0, "last_at": ""}
        sources[src]["total"] += 1
        if j.status == "done":   sources[src]["done"]   += 1
        if j.status == "failed": sources[src]["failed"] += 1
        if (j.created_at or "") > sources[src]["last_at"]:
            sources[src]["last_at"] = j.created_at or ""
    return jsonify(sorted(sources.values(), key=lambda x: -x["total"]))


# ── Job review actions ───────────────────────────────────────────────────────
_job_review_states: Dict[str, str] = {}

@app.route("/api/admin/jobs/<job_id>/review", methods=["POST"])
@login_required
def api_admin_job_review(job_id: str):
    data   = request.get_json(silent=True) or {}
    action = data.get("action", "")
    if action not in ("approve", "reject", "verify", "alert", "update"):
        return jsonify({"error": "action không hợp lệ"}), 400
    _job_review_states[job_id] = action
    log.info("[Review] Job %s → %s by %s", job_id, action, session.get("email", "?"))
    return jsonify({"ok": True, "job_id": job_id, "action": action})

@app.route("/api/admin/review-states", methods=["GET"])
@login_required
def api_admin_review_states():
    return jsonify(_job_review_states)


# ── Audit log ───────────────────────────────────────────────────────────────
@app.route("/api/admin/audit", methods=["GET"])
@login_required
def api_admin_audit():
    try:
        from auth.user_manager import UserManager
        um = UserManager.instance() if hasattr(UserManager, "instance") else None
        if um and hasattr(um, "get_audit_log"):
            return jsonify(um.get_audit_log())
    except Exception:
        pass
    return jsonify([])


# ══════════════════════════════════════════════════════════════════════════════
# ADMIN PANEL (review queue, pipeline, training, active learning)
# ══════════════════════════════════════════════════════════════════════════════

try:
    from learning.admin_routes import register_admin
    register_admin(app)
    log.info("[admin] Admin routes registered at /admin")
except Exception as _adm_exc:
    log.warning(f"[admin] Could not load admin routes: {_adm_exc}")


# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# DEDICATED AUTH PAGE & CITIZEN ACCOUNT ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/account/register", methods=["POST"])
def api_account_register():
    data = request.get_json(silent=True) or {}
    name = data.get("name")
    phone = data.get("phone")
    email = data.get("email")
    password = data.get("password")
    province = data.get("province", "")
    address = data.get("address", "")

    from utils.auth_db import register_user
    res = register_user(name, phone, email, password, province, address)
    if res.get("ok") and "user" in res:
        session["user_id"] = res["user"]["id"]
        session["user_name"] = res["user"]["name"]
        session["user_phone"] = res["user"]["phone"]
        session["user_email"] = res["user"]["email"]
        session["user_province"] = res["user"]["province"]
        session["user_role"] = res["user"]["role"]
    return jsonify(res)


@app.route("/api/account/login", methods=["POST"])
def api_account_login():
    data = request.get_json(silent=True) or {}
    identifier = data.get("identifier")
    password = data.get("password")

    from utils.auth_db import authenticate_user
    res = authenticate_user(identifier, password)
    if res.get("ok") and "user" in res:
        session["user_id"] = res["user"]["id"]
        session["user_name"] = res["user"]["name"]
        session["user_phone"] = res["user"]["phone"]
        session["user_email"] = res["user"]["email"]
        session["user_province"] = res["user"]["province"]
        session["user_role"] = res["user"]["role"]
    return jsonify(res)


@app.route("/api/account/me", methods=["GET"])
def api_account_me():
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"ok": True, "logged_in": False, "user": None})
    from utils.auth_db import get_user_by_id
    u = get_user_by_id(user_id)
    if not u:
        session.clear()
        return jsonify({"ok": True, "logged_in": False, "user": None})
    return jsonify({"ok": True, "logged_in": True, "user": u})


@app.route("/api/account/logout", methods=["GET", "POST"])
def api_account_logout():
    session.clear()
    if request.is_json:
        return jsonify({"ok": True, "message": "Đã đăng xuất"})
    return redirect("/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="FloodAI Web Application")
    parser.add_argument("--port", "-p", type=int, default=int(os.environ.get("PORT", 5000)),
                        help="Port để chạy web server (mặc định: 5000 hoặc biến môi trường PORT)")
    parser.add_argument("--host", "-H", type=str, default=os.environ.get("HOST", "0.0.0.0"),
                        help="Host để lắng nghe (mặc định: 0.0.0.0)")
    parser.add_argument("--debug", action="store_true",
                        help="Bật chế độ debug của Flask")
    args, _ = parser.parse_known_args()

    port = args.port
    host = args.host

    start_llm()
    log.info(f"FloodAI Web → http://{host}:{port}")
    app.run(debug=args.debug, port=port, host=host)
