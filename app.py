"""

Ứng dụng Web Demo Hệ thống FoodHealthQA (v9 - Complete Data Hub Integration)

Giao diện trực quan hỏi đáp tư vấn an toàn thực phẩm từ nhãn bao bì thực phẩm

Kế thừa kiến trúc:

- Tầng 1: Perception (Hỗ trợ văn bản tham chiếu & PaddleOCR kèm Phục hồi Chính tả)

- Tầng 2: Normalization (FoodOntoRAG 4-Agent Entity Linking kết hợp FoodOn CURIE)

- Tầng 3: Hybrid Retrieval & Data Hub (TT 24, Codex, JECFA, Food Hazard, FNDDS, Open Food Facts)

- Tầng 4: Grounded Generation & Guardrail (Cảnh báo Chống chỉ định Y khoa & Dị nguyên theo NHANES)

- Data Hub: Hỗ trợ nạp và hiển thị trọn vẹn 16 bảng dữ liệu tra cứu nghiên cứu thực tế (như trong name-data.png)

"""



import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()



# Cấu hình vô hiệu hóa OneDNN / MKLDNN và PIR trên Windows CPU ngay từ đầu

os.environ["FLAGS_use_mkldnn"] = "0"

os.environ["FLAGS_enable_pir_api"] = "0"

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Giao diện chat ưu tiên chạy VietOCR trên GPU (nếu có CUDA); các script đánh giá vẫn mặc định CPU.
os.environ.setdefault("VIETOCR_DEVICE", "cuda")



# paddle/PaddleOCR/VietOCR KHÔNG import ở đây (mất ~12 giây): modules/ocr_extractor nạp chúng khi cần,
# và luồng nền start_background_loads() khởi tạo sẵn ngay khi server bật.



import streamlit as st

import importlib
import json
import re
import html
import html as _html
import base64
import io

import pandas as pd

from PIL import Image

import time



from modules.ocr_extractor import (

    get_label_studio_product_list,

    is_paddleocr_available,

    parse_ingredients_from_ocr,

)

from modules.file_resolver import find_data_file, read_table_flexibly

from modules.csv_data_defaults import ensure_default_csv_data

from modules.pipeline import (

    load_knowledge_base,

    load_personas,

    load_food_hazards,

    load_fndds_nutrition,

    load_openfoodfacts_vietnam,

    load_nhanes_biomarkers,

    run_perception_pipeline,

    get_nhanes_population_stats,

    generate_llm_only_answer,

    enrich_persona_with_nhanes,

    build_persona_from_benchmark_record,

    extract_safety_label,

    run_grounded_pipeline,

    guardrail_status_to_safety_label,

)

import modules.pipeline as m_pipeline

run_grounded_pipeline = m_pipeline.run_grounded_pipeline
generate_llm_only_answer = m_pipeline.generate_llm_only_answer
extract_safety_label = m_pipeline.extract_safety_label
guardrail_status_to_safety_label = m_pipeline.guardrail_status_to_safety_label
build_persona_from_benchmark_record = m_pipeline.build_persona_from_benchmark_record
enrich_persona_with_nhanes = m_pipeline.enrich_persona_with_nhanes

import modules.foodon as m_foodon
from modules.ocr_extractor import load_label_studio_data as _load_ls_data
import modules.persona_builder as m_persona_builder
import modules.evidence as m_evidence

find_foodon_exact_label = m_foodon.find_foodon_exact_label

load_foodon_entities = m_foodon.load_foodon_entities

search_foodon_entities = m_foodon.search_foodon_entities



import modules.benchmark as mb

import modules.benchmark_manifest as m_manifest
try:
    importlib.reload(m_manifest)
except Exception:
    pass

from modules.benchmark_manifest import (
    load_benchmark_manifest,
    is_evaluation_eligible,
    is_gold_eligible,
)

from modules.benchmark_manifest import get_default_eval_benchmark_path

if not hasattr(mb, "resolve_friendly_domain"):

    try:

        importlib.reload(mb)

    except Exception:

        pass



if hasattr(mb, "resolve_friendly_domain"):

    resolve_friendly_domain = mb.resolve_friendly_domain

    get_domain_badge = mb.get_domain_badge

else:

    def resolve_friendly_domain(item):

        domain = str(item.get("domain") or "").strip().lower()

        domain_vi = str(item.get("domain_vi") or "").strip()

        question = str(item.get("question") or "").lower()



        if domain == "insufficient_data" or domain_vi == "Thiếu dữ liệu":

            if any(w in question for w in [

                "dị nguyên", "dị ứng", "nhiễm chéo", "pal", "trứng", "sữa", "đậu phộng",

                "hạt cây", "gluten", "lúa mì", "tôm", "cua", "cá", "mè", "đậu nành", "hải sản"

            ]):

                return "Cảnh báo Dị ứng & Nhiễm chéo"

            if any(w in question for w in [

                "phụ gia", "ins", "chất bảo quản", "tạo màu", "tạo ngọt", "adi",

                "tích lũy", "hàm lượng", "ăn hàng ngày"

            ]):

                return "Phụ gia & Quy chuẩn TT24"

            if any(w in question for w in [

                "mang thai", "thai kỳ", "tiểu đường", "tim mạch", "trẻ em",

                "suy thận", "bệnh", "dinh dưỡng", "natri", "đường", "calo"

            ]):

                return "Dinh dưỡng & Bệnh lý lâm sàng"

            if any(w in question for w in ["không có mã ins", "chỉ ghi tên", "thành phần", "nhãn"]):

                return "Kiểm định thông tin nhãn"

            return "Kiểm định an toàn (Abstention)"



        if domain == "additive_regulation" or "phụ gia" in domain_vi.lower():

            return "Phụ gia & Quy chuẩn TT24"

        if domain == "allergen_detection" or "dị nguyên" in domain_vi.lower():

            return "Cảnh báo Dị ứng & Nhiễm chéo"

        if domain == "vulnerable_groups" or "tổn thương" in domain_vi.lower():

            return "Dinh dưỡng & Bệnh lý lâm sàng"



        return domain_vi or "Tư vấn an toàn"



    def get_domain_badge(item):

        friendly = resolve_friendly_domain(item)

        if "Dị ứng" in friendly:

            return "⚠️ Dị ứng"

        if "Phụ gia" in friendly:

            return "🧪 Phụ gia"

        if "Lâm sàng" in friendly or "Bệnh lý" in friendly or "Dinh dưỡng" in friendly:

            return "🩺 Lâm sàng"

        if "nhãn" in friendly.lower():

            return "🔍 Nhãn thiếu INS"

        return "📋 Tư vấn"











# Cấu hình trang Streamlit

st.set_page_config(

    page_title="FoodHealthQA Demo (Full Data Suite)",

    page_icon="🥗",

    layout="wide",

    initial_sidebar_state="expanded"

)



# ── GIAO DIỆN: theme hiện đại (gradient, thẻ mờ, hiệu ứng chuyển động) ──
APP_CSS = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap");
:root{
  --fh-brand:#0d9488; --fh-brand-d:#0f766e; --fh-emerald:#059669; --fh-sky:#0284c7; --fh-indigo:#4f46e5; --fh-amber:#d97706;
  --fh-ink:#0f172a; --fh-text:#1e293b; --fh-muted:#475569; --fh-line:#e2e8f0; --fh-soft:#f8fafc; --fh-card:#ffffff;
  --fh-shadow:0 1px 3px rgba(0,0,0,.05),0 1px 2px -1px rgba(0,0,0,.03);
  --fh-shadow-lg:0 10px 25px -5px rgba(15,23,42,.10),0 8px 10px -6px rgba(15,23,42,.05);
}
@keyframes fhFadeUp{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@keyframes fhPulse{0%{box-shadow:0 0 0 0 rgba(217,119,6,.5)}70%{box-shadow:0 0 0 7px rgba(217,119,6,0)}100%{box-shadow:0 0 0 0 rgba(217,119,6,0)}}

html,body,.stApp{font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.stApp{background:#f1f5f9;color:var(--fh-text)}
header[data-testid="stHeader"]{background:transparent}
.main .block-container{max-width:100%!important;padding:1.1rem 1.5rem 2.5rem 1.5rem!important;animation:fhFadeUp .35s ease both}
::-webkit-scrollbar{width:6px;height:6px}::-webkit-scrollbar-thumb{background:#cbd5e1;border-radius:9999px}::-webkit-scrollbar-track{background:#f1f5f9}

/* ── Sidebar ── */
section[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--fh-line);top:0!important}
/* Thanh tiêu đề không chiếm chỗ nhưng KHÔNG bị ẩn: nút mở lại thanh bên (stExpandSidebarButton) nằm trong đó.
   Trước đây ẩn hẳn → khi thanh bên bị thu gọn (cửa sổ hẹp) thì không mở lại được, mất luôn bộ chọn chế độ. */
header[data-testid="stHeader"]{height:0!important;min-height:0!important;background:transparent!important;overflow:visible!important}
div[data-testid="stLogoSpacer"]{display:none!important}
div[data-testid="stSidebarHeader"]{height:0!important;min-height:0!important;margin:0!important;padding:0!important;overflow:visible!important}
div[data-testid="stSidebarCollapseButton"]{display:block!important;position:absolute!important;top:6px;right:6px;z-index:5}
[data-testid="stExpandSidebarButton"]{position:fixed!important;top:12px;left:12px;z-index:999991;background:#fff!important;
  border:1px solid #e2e8f0!important;border-radius:10px!important;box-shadow:0 2px 8px rgba(15,23,42,.12)!important}
section[data-testid="stSidebar"] > div:first-child{padding-top:0!important;margin-top:0!important}
div[data-testid="stSidebarContent"]{padding-top:0.75rem!important;padding-bottom:1rem!important;padding-left:1rem!important;padding-right:1rem!important}
div[data-testid="stSidebarUserContent"]{padding-top:0!important;margin-top:0!important}
section[data-testid="stSidebar"] .block-container,
div[data-testid="stSidebarUserContent"] > div:first-child,
div[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] > div:first-child,
div[data-testid="stSidebarUserContent"] [data-testid="stElementContainer"]:first-child{padding-top:0!important;margin-top:0!important}
section[data-testid="stSidebar"] hr{margin:.9rem 0;border-color:#f1f5f9}
/* mép trên của logo thẳng với mép trên khung đầu trang bên phải (khối chính có padding-top 16px) */
.fh-brand{display:flex;align-items:center;gap:12px;padding:0!important;margin-top:16px!important;margin-bottom:10px!important}
.fh-logo{width:44px;height:44px;border-radius:12px;flex:none;display:grid;place-items:center;color:#fff;
  background:linear-gradient(45deg,#10b981,#14b8a6,#06b6d4);box-shadow:0 4px 10px rgba(16,185,129,.25)}
.fh-logo svg{width:24px;height:24px}
.fh-brand b{display:block;font-size:1.1rem;font-weight:700;letter-spacing:-.01em;color:var(--fh-ink)}
.fh-brand b span{color:var(--fh-brand)}
.fh-brand small{display:block;margin-top:2px;font-size:.72rem;color:#94a3b8;font-weight:500;line-height:1.2}
[class*="st-key-hist_del_"] button{color:#ef4444!important;border-radius:8px!important;padding:4px 6px!important;min-height:0!important}
[class*="st-key-hist_del_"] button:hover{background:#fee2e2!important;color:#b91c1c!important}
[class*="st-key-hist_del_"] button span[data-testid="stIconMaterial"]{font-size:1.25rem!important}
.fh-label{margin:2px 4px 8px;font-size:.68rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#94a3b8}
.fh-stat{display:flex;align-items:center;gap:10px;padding:9px 12px;margin:7px 0;border-radius:12px;background:var(--fh-soft);
  border:1px solid rgba(226,232,240,.8);font-size:.78rem;font-weight:500;color:#334155}
.fh-stat .v{margin-left:auto;font-weight:700;font-family:ui-monospace,Consolas,monospace;font-size:.76rem;color:var(--fh-ink)}
.fh-stat .v.tag{background:#fff;border:1px solid var(--fh-line);border-radius:6px;padding:1px 8px;font-family:inherit;font-weight:600;color:var(--fh-muted)}
.fh-stat .v.idx{background:#eef2ff;color:var(--fh-indigo);border-radius:4px;padding:1px 7px}
.fh-stat .v.tl{background:#f0fdfa;color:var(--fh-brand-d);border-radius:4px;padding:1px 7px}
.fh-dot{width:8px;height:8px;border-radius:50%;background:#10b981;display:inline-block}
.fh-dot.off{background:#f59e0b;animation:fhPulse 2s infinite}
.fh-note{margin:12px 0;padding:11px 12px;border-radius:12px;font-size:.72rem;line-height:1.55;color:rgba(120,53,15,.85);
  background:rgba(255,251,235,.8);border:1px solid rgba(253,230,138,.8)}
.fh-note b{display:block;margin-bottom:3px;font-size:.74rem;color:#78350f}

section[data-testid="stSidebar"] div[role="radiogroup"]{gap:6px}
section[data-testid="stSidebar"] div[role="radiogroup"] > label{padding:10px 12px;border-radius:12px;border:1px solid transparent;transition:all .15s ease;cursor:pointer}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover{background:rgba(241,245,249,.9)}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked){background:rgba(240,253,250,.9);border-color:#ccfbf1;box-shadow:var(--fh-shadow)}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p{color:#134e4a!important;font-weight:600}

/* ── Hero ── */
.fh-hero{position:relative;overflow:hidden;border-radius:16px;padding:26px 30px;margin:0 0 14px 0;color:#fff;
  background:linear-gradient(135deg,#09476b 0%,#0d6e73 50%,#087f8c 100%);box-shadow:var(--fh-shadow-lg)}
.fh-hero .in{position:relative;z-index:1;max-width:900px}
.fh-badge{display:inline-block;padding:4px 11px;margin-bottom:10px;border-radius:999px;font-size:.72rem;font-weight:600;color:#ccfbf1;
  background:rgba(255,255,255,.15);border:1px solid rgba(255,255,255,.2);backdrop-filter:blur(6px)}
.fh-hero h1{margin:0!important;padding:0!important;font-size:1.6rem!important;font-weight:800!important;letter-spacing:-.02em;line-height:1.2;color:#fff!important}
.fh-hero p{margin:10px 0 0;font-size:.9rem;line-height:1.6;color:rgba(240,253,250,.92)!important}
.fh-chips{display:flex;flex-wrap:wrap;gap:10px;margin-top:16px}
.fh-chip{padding:6px 12px;border-radius:8px;font-size:.76rem;font-weight:500;color:#fff;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.15)}
.fh-deco{position:absolute;right:-16px;bottom:-26px;width:190px;height:190px;border-radius:50%;display:grid;place-items:center;font-size:72px;
  background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.2);box-shadow:0 20px 40px rgba(0,0,0,.18)}
@media (max-width:900px){.fh-deco{display:none}}

/* ── Banner khuyến cáo ── */
.fh-warn{display:flex;gap:12px;align-items:flex-start;padding:14px 16px;margin:0 0 14px 0;border-radius:16px;
  background:#fffbeb;border:1px solid rgba(253,230,138,.9);box-shadow:var(--fh-shadow);font-size:.78rem;line-height:1.6;color:#334155}
.fh-warn .ic{flex:none;width:32px;height:32px;border-radius:8px;display:grid;place-items:center;background:#fef3c7;border:1px solid #fcd34d}
.fh-warn b.t{color:#78350f}.fh-warn b.k{color:#be123c;text-transform:uppercase}

/* ── Pipeline stepper ── */
.fh-flow{background:#fff;border:1px solid var(--fh-line);border-radius:12px;padding:14px 16px;margin:0 0 16px 0;box-shadow:var(--fh-shadow)}
.fh-flow .h{margin-bottom:9px;font-size:.68rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:var(--fh-muted)}
.fh-flow .row{display:flex;flex-wrap:wrap;align-items:center;gap:8px;font-family:ui-monospace,Consolas,monospace;font-size:.72rem}
.fh-step{padding:4px 10px;border-radius:6px;font-weight:500;border:1px solid var(--fh-line);background:#f1f5f9;color:#334155}
.fh-step.skip{background:#f0f9ff;color:#0369a1;border-color:#bae6fd}
.fh-step.ok{background:#ecfdf5;color:#065f46;border-color:#a7f3d0}
.fh-step.bad{background:#fff1f2;color:#9f1239;border-color:#fecdd3}
.fh-step.final{background:var(--fh-brand);color:#fff;border-color:var(--fh-brand)}
.fh-arrow{color:#94a3b8;font-size:.8rem}

/* ── Thẻ / chỉ số ── */
div[data-testid="stMetric"]{background:#fff;border:1px solid var(--fh-line);border-radius:12px;padding:14px 16px;box-shadow:var(--fh-shadow);transition:box-shadow .2s,transform .2s}
div[data-testid="stMetric"]:hover{box-shadow:var(--fh-shadow-lg);transform:translateY(-2px)}
div[data-testid="stMetricLabel"]{overflow:visible!important;text-overflow:clip!important}
div[data-testid="stMetricLabel"] p{font-size:.74rem!important;font-weight:600;color:var(--fh-muted);white-space:normal!important;overflow:visible!important;text-overflow:clip!important}
div[data-testid="stMetricValue"]{font-family:ui-monospace,Consolas,monospace;font-weight:800;color:var(--fh-ink)}
div[data-testid="stMetricDelta"],div[data-testid="stMetricDelta"] *{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;height:auto!important}

h1,h2,h3,h4,h5{color:var(--fh-ink);letter-spacing:-.01em}
h3{font-size:1.02rem!important;font-weight:700!important;padding-bottom:.55rem;border-bottom:1px solid #f1f5f9;margin-bottom:.6rem}
h4{font-size:.95rem!important;font-weight:700!important}

/* ── Tabs dạng gạch chân ── */
div[data-baseweb="tab-list"]{gap:22px;border-bottom:1px solid rgba(226,232,240,.8)}
button[data-baseweb="tab"]{padding:10px 2px!important;background:transparent!important;font-weight:600;color:var(--fh-muted)}
button[data-baseweb="tab"]:hover{color:var(--fh-ink)}
button[data-baseweb="tab"][aria-selected="true"],button[data-baseweb="tab"][aria-selected="true"] p{color:var(--fh-brand)!important}
div[data-baseweb="tab-highlight"]{background-color:var(--fh-brand)!important;height:2px!important}
div[data-baseweb="tab-border"]{background-color:transparent!important}

/* ── Nút ── */
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600;border:1px solid var(--fh-line);background:#fff;color:var(--fh-text);transition:all .15s ease}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--fh-brand);color:var(--fh-brand-d);box-shadow:var(--fh-shadow)}
.stButton>button[kind="primary"]{padding:.7rem 1rem;border:none;color:#fff;font-weight:700;
  background:linear-gradient(90deg,#0d9488,#14b8a6 50%,#059669);box-shadow:0 4px 12px rgba(13,148,136,.25)}
.stButton>button[kind="primary"]:hover{color:#fff;background:linear-gradient(90deg,#0f766e,#047857);box-shadow:0 8px 18px rgba(13,148,136,.3)}
.stButton>button[kind="primary"] p{color:#fff!important}

/* ── Ô nhập liệu ── */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-testid="stNumberInput"] div[data-baseweb="input"] {
  background: var(--fh-soft)!important;
  border-radius: 12px!important;
  border: 1px solid var(--fh-line)!important;
  font-size: .88rem!important;
}
div[data-testid="stNumberInput"] input {
  font-size: .88rem!important;
  color: var(--fh-text)!important;
}
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:focus-within,
div[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within {
  border-color: var(--fh-brand)!important;
  box-shadow: 0 0 0 2px rgba(13,148,136,.2)!important;
}
div[data-testid="stSelectbox"],div[data-baseweb="select"]{width:100%!important}
div[data-baseweb="popover"] ul[role="listbox"] li{font-size:.9rem!important;white-space:normal!important;word-break:break-word!important;line-height:1.45!important;padding:8px 12px!important}
div[data-testid="stTextArea"] textarea{background:var(--fh-soft)!important;border:1px solid var(--fh-line)!important;border-radius:12px!important;
  font-size:.9rem!important;line-height:1.55!important;color:var(--fh-text)!important;-webkit-text-fill-color:var(--fh-text)!important;opacity:1!important}
div[data-testid="stTextArea"] textarea:focus{border-color:var(--fh-brand)!important;box-shadow:0 0 0 2px rgba(13,148,136,.2)!important}
div[data-testid="stTextArea"] textarea:disabled,div[data-testid="stTextArea"] textarea[disabled]{cursor:default!important;-webkit-user-select:text!important;user-select:text!important}
div[data-testid="stTextArea"] label[data-testid="stWidgetLabel"],div[data-testid="stTextArea"] label[data-testid="stWidgetLabel"] *{
  color:var(--fh-text)!important;-webkit-text-fill-color:var(--fh-text)!important;opacity:1!important;font-weight:600}
div[data-testid="stFileUploader"] section{border-radius:14px;border:1.5px dashed #94a3b8;background:var(--fh-soft)}
div[data-testid="stFileUploader"] section:hover{border-color:var(--fh-brand);background:#f0fdfa}

/* ── Expander, alert, bảng, ảnh ── */
div[data-testid="stExpander"] details{border-radius:12px!important;border:1px solid var(--fh-line)!important;background:#fff;box-shadow:var(--fh-shadow)}
div[data-testid="stExpander"] summary{font-weight:700;font-size:.85rem}
div[data-testid="stExpander"] summary:hover{background:var(--fh-soft)}
div[data-testid="stExpander"] div[data-testid="stExpanderDetails"]{padding-top:.4rem!important;padding-bottom:.6rem!important}
div[data-testid="stAlert"]{border-radius:12px}
div[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden;border:1px solid var(--fh-line)}
div[data-testid="stImage"] img{border-radius:12px;border:1px solid var(--fh-line)}
div[data-testid="stProgress"] div[role="progressbar"] > div{background:var(--fh-brand)!important}
.stCaption,[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#334155!important;font-size:.82rem!important;font-weight:500;line-height:1.5!important}

/* ═════ Bám sát mẫu code.html: kiểu chữ, ẩn thanh công cụ, thẻ cột ═════ */
html,body,.stApp,.stApp *:not(code):not(pre):not(.material-symbols-rounded):not([data-testid="stIconMaterial"]):not(.fh-step):not(.v){font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
[data-testid="stToolbar"]{background:transparent!important;height:0!important;min-height:0!important;overflow:visible!important}
[data-testid="stToolbarActions"],[data-testid="stMainMenu"],[data-testid="stAppDeployButton"],[data-testid="stDecoration"],
[data-testid="stStatusWidget"],#MainMenu,footer{display:none!important}
/* Khi bấm nút, Streamlit chạy lại script và làm mờ (xám) các phần tử cũ → giữ nguyên độ rõ, thay bằng một thanh
   chạy mảnh ở mép trên màn hình (chỉ hiện khi còn phần tử đang chờ vẽ lại, tức là app đang xử lý). */
[data-testid="stElementContainer"][data-stale="true"]{opacity:1!important;filter:none!important;transition:none!important}
.stApp:has([data-stale="true"])::before{content:"";position:fixed;top:0;left:0;height:3px;width:35%;z-index:1000000;
  background:linear-gradient(90deg,transparent,#16a34a,transparent);animation:fh-loading 1.1s ease-in-out infinite}
@keyframes fh-loading{0%{transform:translateX(-100%)}100%{transform:translateX(300%)}}
/* Đang xử lý → chặn bấm chuột (tránh bấm 2 lần làm ngắt lượt chạy đang dở); con trỏ đổi sang dạng "đang chờ". */
.stApp:has([data-stale="true"]){cursor:progress}
.stApp:has([data-stale="true"]) [data-testid="stMain"],.stApp:has([data-stale="true"]) [data-testid="stSidebar"],
.stApp:has([data-stale="true"]) [data-testid="stBottom"]{pointer-events:none!important;user-select:none}
.main .block-container,[data-testid="stMainBlockContainer"]{padding-top:1rem!important;padding-left:1.5rem!important;padding-right:1.5rem!important;max-width:100%!important}
section[data-testid="stSidebar"]{width:320px!important;min-width:320px!important}
section[data-testid="stSidebar"] > div{width:320px!important}
section[data-testid="stSidebar"] .block-container{padding-top:0!important;margin-top:0!important}

/* Cỡ chữ nhỏ gọn như mẫu (12–13px) */
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stMarkdownContainer"] li{font-size:.82rem;line-height:1.65;color:var(--fh-text)}
.stApp label p,.stApp [data-testid="stWidgetLabel"] p{font-size:.78rem!important;font-weight:600;color:#334155}
.stApp [data-testid="stRadio"] label p{font-size:.78rem!important}
.stApp [data-testid="stAlert"] p{font-size:.8rem}
.stApp [data-testid="stSelectbox"] div[data-baseweb="select"] *{font-size:.8rem!important}
.stApp .stButton>button p{font-size:.88rem}
.stApp h4,.stApp h5{font-size:.85rem!important;font-weight:700!important;text-transform:none}
.stApp [data-testid="stMarkdownContainer"] h4{font-size:.86rem!important}
.stApp [data-testid="stMarkdownContainer"] code{font-size:.74rem;background:#f1f5f9;color:#0f766e;border-radius:4px;padding:1px 5px}

/* Mục điều hướng sidebar */
div[data-testid="stRadioGroup"] > div[data-selected="true"]{background:rgba(240,253,250,.85);border:1px solid rgba(204,251,241,.9);border-radius:12px;box-shadow:var(--fh-shadow)}
div[data-testid="stRadioGroup"] > div{border:1px solid transparent;border-radius:12px;padding:4px 6px;margin-bottom:4px}
div[data-testid="stRadioGroup"] > div[data-selected="true"] p{color:#134e4a!important;font-weight:600!important}

/* Hai cột chính = hai thẻ trắng như mẫu */
div[data-testid="stColumn"]:has(> div > div > div > .fh-card-marker),
div[data-testid="stColumn"]:has(.fh-card-marker){background:#fff;border:1px solid rgba(226,232,240,.9);border-radius:16px;box-shadow:var(--fh-shadow);padding:18px 20px 20px 20px}
.fh-card-marker{display:none}
.fh-card-h{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;padding-bottom:12px;margin:0 0 14px 0;border-bottom:1px solid #f1f5f9}
.fh-card-h.sep{margin-top:22px;padding-top:18px;border-top:1px solid #f1f5f9}
.fh-card-h h3{display:flex;align-items:center;gap:8px;margin:0!important;padding:0!important;border:0!important;font-size:.88rem!important;font-weight:700!important;color:var(--fh-ink)}
.fh-chip2{font-size:.68rem;font-weight:600;padding:2px 9px;border-radius:5px;color:#0f766e;background:#f0fdfa;border:1px solid #99f6e4}
.fh-chip2.gray{color:var(--fh-muted);background:#f1f5f9;border-color:transparent;border-radius:999px;padding:4px 12px;font-weight:500;font-size:.72rem}
.fh-modebar{display:flex;align-items:center;justify-content:space-between;gap:10px;margin:0 -20px 14px -20px;padding:10px 20px;
  background:rgba(240,249,255,.85);border-top:1px solid #e0f2fe;border-bottom:1px solid #e0f2fe;font-size:.76rem;font-weight:600;color:#0c4a6e;line-height:1.5}
.fh-modebar .ok{flex:none;font-family:ui-monospace,Consolas,monospace;font-size:.68rem;font-weight:500;color:#0369a1;background:#fff;border:1px solid #bae6fd;border-radius:5px;padding:1px 8px}

/* Hộp persona gọn như mẫu */
div[data-testid="stAlert"]:has(div[data-testid="stAlertContentSuccess"]){background:rgba(236,253,245,.6);border:1px solid rgba(167,243,208,.9);border-radius:12px;color:#064e3b}
div[data-testid="stAlert"]:has(div[data-testid="stAlertContentSuccess"]) p{font-size:.78rem;line-height:1.6;color:#064e3b}
div[data-testid="stAlert"]:has(div[data-testid="stAlertContentInfo"]){background:#f0f9ff;border:1px solid #bae6fd;color:#0c4a6e}
div[data-testid="stAlert"]:has(div[data-testid="stAlertContentWarning"]){background:#fffbeb;border:1px solid #fde68a}
div[data-testid="stAlert"]:has(div[data-testid="stAlertContentError"]){background:#fff1f2;border:1px solid #fecdd3}
div[data-testid="stAlert"]{box-shadow:none}
hr{border-color:#f1f5f9!important}
.fh-chips2{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 12px 0}
/* Bảng dữ liệu (show_table + bảng "Tri thức đã tra cứu"): khung bo góc bao trọn bảng, tiêu đề nền xám nhạt căn giữa,
   kẻ ô mảnh. !important để ghi đè kiểu bảng mặc định của markdown Streamlit (viền đậm từng ô, bảng bị cắt mép phải). */
.fh-table-wrap{overflow-x:auto;border:1px solid #e2e8f0;border-radius:12px;background:#fff;margin:4px 0 14px}
.fh-trace{width:100%;border-collapse:collapse;font-size:.78rem;margin:0!important;border:none!important}
.fh-trace th{text-align:center!important;vertical-align:middle!important;padding:9px 12px!important;color:#64748b;
  font-weight:700;background:#f8fafc!important;border:none!important;border-bottom:1px solid #e2e8f0!important;
  border-right:1px solid #eef2f6!important;text-transform:uppercase;font-size:.66rem;letter-spacing:.04em}
.fh-trace td{padding:9px 12px!important;border:none!important;border-bottom:1px solid #f1f5f9!important;
  border-right:1px solid #f1f5f9!important;vertical-align:top;color:#334155;line-height:1.45;background:#fff}
.fh-trace th:last-child,.fh-trace td:last-child{border-right:none!important}
.fh-trace tbody tr:last-child td{border-bottom:none!important}
.fh-trace tbody tr:nth-child(even) td{background:#fbfcfd}
.fh-trace tbody tr:hover td{background:#f1f5f9}
.fh-trace small{color:#94a3b8}

/* ── Thẻ cột trái (Thông tin đầu vào / Thiết lập phân tích) theo mẫu ── */
.st-key-fh_card_input,.st-key-fh_card_setup{background:#fff;border:1px solid rgba(226,232,240,.9);border-radius:16px;box-shadow:var(--fh-shadow);padding:20px 22px 22px 22px}
.fh-card-h.nob{border-bottom:0;padding-bottom:0;margin-bottom:0}
.fh-hr{border-top:1px solid #f1f5f9;margin:10px 0 14px 0}
.fh-imgbox{border:1px solid #e2e8f0;background:rgba(241,245,249,.7);border-radius:12px;padding:8px;margin-top:6px}
.fh-imgin{position:relative;display:flex;justify-content:center;background:#020617;border-radius:8px;overflow:hidden;max-height:380px}
.fh-imgin img{max-height:380px;max-width:100%;width:auto;object-fit:contain;display:block}
.fh-imgbar{position:absolute;left:8px;right:8px;bottom:8px;display:flex;justify-content:space-between;gap:10px;padding:6px 12px;border-radius:8px;
  background:rgba(15,23,42,.85);border:1px solid rgba(255,255,255,.1);color:#fff;font-family:ui-monospace,Consolas,monospace;font-size:.68rem}
.fh-imgbar .tg{color:#5eead4;font-weight:600;white-space:nowrap}
.fh-imgcap{margin-top:8px;text-align:center;font-size:.72rem;font-weight:500;color:#64748b}
.fh-imgcap b{color:#1e293b;font-weight:600}
.fh-lab{display:flex;justify-content:space-between;align-items:center;margin:2px 0 6px 0;font-size:.78rem;font-weight:600;color:#334155}
.fh-lab-row{height:24px;margin:0!important;line-height:24px}
.st-key-fh_card_setup [data-testid="stHorizontalBlock"] [data-testid="stMarkdownContainer"]{margin:0!important;padding:0!important}
.st-key-fh_card_setup [data-testid="stHorizontalBlock"] [data-testid="stElementContainer"]{margin:0!important}
.fh-lab .r{font-size:.68rem;font-weight:500;color:#94a3b8}
.fh-persona{padding:14px 16px;margin:12px 0;border-radius:12px;background:rgba(236,253,245,.55);border:1px solid rgba(167,243,208,.9)}
.fh-persona .top{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.fh-persona .ttl{display:flex;align-items:center;gap:8px;font-size:.78rem;font-weight:700;color:#022c22}
.fh-persona .ic{width:24px;height:24px;border-radius:6px;display:grid;place-items:center;background:#d1fae5;font-size:.8rem}
.fh-persona .nm{font-size:.7rem;font-weight:700;color:#047857;background:#fff;border:1px solid #a7f3d0;border-radius:5px;padding:2px 9px}
.fh-persona p{margin:8px 0 0 32px!important;font-size:.76rem!important;line-height:1.6;font-style:italic;color:rgba(6,78,59,.9)!important}
/* Ô chọn (selectbox): nền slate-50, bo tròn; ô câu hỏi benchmark là dải hổ phách như mẫu */
[data-testid="stSelectbox"] div[role="group"]{background:var(--fh-soft)!important;border:1px solid var(--fh-line)!important;border-radius:12px!important}
[data-testid="stSelectbox"] div[role="group"]:focus-within{border-color:var(--fh-brand)!important;box-shadow:0 0 0 2px rgba(13,148,136,.2)!important}
[data-testid="stSelectbox"] input{font-size:.8rem!important}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

_SHIELD_SVG = (
    '<svg fill="none" stroke="currentColor" viewBox="0 0 24 24"><path d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 '
    '11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" '
    'stroke-linecap="round" stroke-linejoin="round" stroke-width="2"/></svg>'
)


def render_hero(title, subtitle, emoji, chips=(), badge=""):
    chips_html = "".join(f'<span class="fh-chip">{c}</span>' for c in chips)
    badge_html = f'<span class="fh-badge">{badge}</span><br>' if badge else ""
    st.markdown(
        f'<div class="fh-hero"><div class="in">{badge_html}<h1>{title}</h1><p>{subtitle}</p>'
        f'<div class="fh-chips">{chips_html}</div></div><div class="fh-deco">{emoji}</div></div>',
        unsafe_allow_html=True,
    )


def card_header_html(title, chip="", chip_class="", sep=False, marker=False, border=True):
    chip_html = f'<span class="fh-chip2 {chip_class}">{chip}</span>' if chip else ""
    mk = '<span class="fh-card-marker"></span>' if marker else ""
    cls = "fh-card-h" + (" sep" if sep else "") + ("" if border else " nob")
    return f'{mk}<div class="{cls}"><h3>{title}</h3>{chip_html}</div>'


def render_card_header(title, chip="", chip_class="", sep=False, marker=False, border=True):
    st.markdown(card_header_html(title, chip, chip_class, sep, marker, border), unsafe_allow_html=True)


def render_label_image(img, code, caption_html, tag="Ảnh nhãn mẫu"):
    """Khung ảnh nhãn: nền tối, thanh thông tin phía dưới, chú thích bên dưới (giống mẫu thiết kế)."""
    try:
        rgb = img.convert("RGB")
        w, h = rgb.size
        thumb = rgb.copy()
        thumb.thumbnail((1400, 1400))
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        st.image(img, caption=_html.unescape(caption_html), width="stretch")
        return
    st.markdown(
        f'<div class="fh-imgbox"><div class="fh-imgin"><img src="data:image/jpeg;base64,{b64}" alt="Ảnh nhãn sản phẩm"/>'
        f'<div class="fh-imgbar"><span>Mã: {_html.escape(str(code))} • Định dạng: {w}x{h}</span><span class="tg">● {tag}</span></div></div>'
        f'<div class="fh-imgcap">{caption_html}</div></div>',
        unsafe_allow_html=True,
    )


def render_prompt_label(text="💬 Câu hỏi tư vấn an toàn thực phẩm:", right="Prompt Grounding"):
    st.markdown(f'<div class="fh-lab"><span>{text}</span><span class="r">{right}</span></div>', unsafe_allow_html=True)


def _allergen_trace_detail(alerts):
    """Cột "Chi tiết" cho dòng tra dị nguyên: tên nhóm + đúng đoạn nhãn khớp, thay vì chép nguyên cụm chữ OCR dài."""
    seen, parts = set(), []
    for a in alerts:
        key = a.get("allergen_key")
        if not key or a.get("regulation") != "US_FDA_FALCPA" or key in seen:
            continue
        seen.add(key)
        raw = str(a.get("additive", "")).split(":", 1)[-1].strip()
        parts.append(f"{_allergen_vi(key)} — nhãn ghi “{_allergen_excerpt(raw, key, width=35)}”")
    return ("Nhãn có thành phần gây dị ứng: " + "; ".join(parts)) if parts else ""


def render_qa_trace(qa, alerts=None):
    """Hiển thị QA động: ý định nhận diện, thực thể được hỏi, nguồn đã tra và kết quả tra cứu."""
    if not qa:
        return
    _allergen_detail = _allergen_trace_detail(alerts or [])
    ents = qa.get("entities", {})
    chips = [f'<span class="fh-chip2">{_html.escape(i)}</span>' for i in qa.get("intents", [])]
    for key, label in (("additives", "Phụ gia"), ("allergens", "Dị nguyên"), ("nutrients", "Dinh dưỡng"), ("populations", "Đối tượng")):
        for v in ents.get(key, []):
            v = _allergen_vi(v) if key == "allergens" else str(v)
            chips.append(f'<span class="fh-chip2 gray">{label}: {_html.escape(v)}</span>')
    rows = []
    for t in qa.get("trace", []):
        ok = t["status"] == "found"
        badge = ('<span class="fh-step ok">Tìm thấy</span>' if ok else '<span class="fh-step bad">Không tìm thấy</span>')
        origin = "câu hỏi" if t.get("origin") == "question" else "nhãn"
        _q = str(t["query"])
        _q = ", ".join(_allergen_vi(x) if x in ALLERGEN_GROUP_VI else x
                       for x in _q.split(", "))  # mã nhóm dị nguyên (fish, milk…) → tiếng Việt
        _detail = str(t["detail"])
        if _allergen_detail and _detail.startswith("Cảnh báo dị nguyên"):
            _detail = _allergen_detail
        rows.append(
            f'<tr><td>{badge}</td><td>{_html.escape(t["source"])}</td><td>{_html.escape(_q)}'
            f'<br><small>({origin})</small></td><td>{_html.escape(_detail)}</td></tr>'
        )
    table = (
        '<div class="fh-table-wrap"><table class="fh-trace"><thead><tr><th>Kết quả</th><th>Nguồn tri thức</th>'
        '<th>Truy vấn</th><th>Chi tiết</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    ) if rows else '<p>Không có nguồn tri thức nào được truy vấn cho câu hỏi này.</p>'
    with st.expander(
        f"🔎 Tri thức đã tra cứu theo câu hỏi — {qa.get('sources_found', 0)} tìm thấy · {qa.get('sources_missing', 0)} không tìm thấy",
        expanded=bool(qa.get("knowledge_gaps")),
    ):
        st.markdown(f'<div class="fh-chips2">{"".join(chips)}</div>{table}', unsafe_allow_html=True)
        for g in qa.get("knowledge_gaps", []):
            st.warning(g["reason"])


def show_table(data, min_widths=None):
    """Bảng HTML cùng kiểu với bảng "Tri thức đã tra cứu" (class fh-trace: tiêu đề chữ hoa, xám, đậm).

    Thay cho st.dataframe: bảng dataframe vẽ trên canvas nên CSS không đổi được màu/độ đậm/chữ hoa của tiêu đề, làm
    tiêu đề các bảng không đồng nhất. data: DataFrame hoặc list[dict]; min_widths: {tên cột: độ rộng CSS} cho cột
    chữ dài (vd "Lý do khớp"). Bảng rộng cuộn ngang trong khung, không tràn trang.
    """
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(list(data or []))
    if df.empty:
        return
    min_widths = min_widths or {}

    def _cell(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        return _html.escape(str(v)).replace("\n", "<br>")

    head = "".join(
        f'<th style="min-width:{min_widths[c]}">{_html.escape(str(c))}</th>' if c in min_widths
        else f"<th>{_html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False, name=None))
    st.markdown(f'<div class="fh-table-wrap"><table class="fh-trace"><thead><tr>{head}</tr></thead>'
                f"<tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


def render_pipeline_flow(title, steps):
    """steps: list[(text, kind)] với kind ∈ {'', 'skip', 'ok', 'bad', 'final'}."""
    parts = []
    for i, (text, kind) in enumerate(steps):
        if i:
            parts.append('<span class="fh-arrow">›</span>')
        parts.append(f'<span class="fh-step {kind}">{text}</span>')
    st.markdown(
        f'<div class="fh-flow"><div class="h">⚡ {title}</div><div class="row">{"".join(parts)}</div></div>',
        unsafe_allow_html=True,
    )


# Thiết lập đường dẫn thư mục chuẩn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")

ASSETS_DIR = os.path.join(BASE_DIR, "assets")



# Tự động đảm bảo các tệp dữ liệu cốt lõi luôn hiện diện

ensure_default_csv_data(DATA_DIR)



@st.cache_resource(show_spinner=False)

def load_all_system_data(data_dir):

    kb = load_knowledge_base(data_dir)

    personas = load_personas(data_dir)

    hazards = load_food_hazards(data_dir)

    off = load_openfoodfacts_vietnam(data_dir)

    foodon = load_foodon_entities(data_dir)

    return kb, personas, hazards, off, foodon


@st.cache_resource(show_spinner=False)
def start_background_loads(data_dir):
    """Chạy nền (một lần cho cả server) các bước nặng chỉ cần khi phân tích ảnh:
    khởi tạo OCR (~12 s import + nạp model), đọc NHANES (~5 s) và USDA FNDDS (~1,5 s).
    Giao diện hiện ngay; lúc người dùng gửi ảnh/câu hỏi đầu tiên thì thường đã nạp xong."""
    from concurrent.futures import ThreadPoolExecutor
    from modules.ocr_extractor import warm_up_ocr
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fh-preload")
    return {
        "ocr": pool.submit(warm_up_ocr),
        "nhanes": pool.submit(load_nhanes_biomarkers, data_dir),
        "fndds": pool.submit(load_fndds_nutrition, data_dir),
    }


def background_result(name):
    """Lấy kết quả nạp nền (chờ nếu chưa xong). Lỗi nạp nền → nạp lại trực tiếp như cách cũ."""
    try:
        return _BG_LOADS[name].result()
    except Exception:
        if name == "nhanes":
            return load_nhanes_biomarkers(DATA_DIR)
        if name == "fndds":
            return load_fndds_nutrition(DATA_DIR)
        return None



# Nạp dữ liệu đa nguồn thông minh từ DATA_DIR (được cache trong RAM, không load lại khi tương tác UI)

kb_additives, personas_list, hazards_list, off_products, foodon_entities = load_all_system_data(DATA_DIR)
_BG_LOADS = start_background_loads(DATA_DIR)



# Bảo đảm đối tượng foodon_entities trong cache Streamlit RAM luôn có giao thức sequence/iterable

if hasattr(foodon_entities, "entities"):

    _cached_cls = type(foodon_entities)

    if not hasattr(_cached_cls, "__iter__"):

        _cached_cls.__iter__ = lambda self: iter(self.entities)

    if not hasattr(_cached_cls, "__getitem__"):

        _cached_cls.__getitem__ = lambda self, idx: (

            self.entities[idx] if isinstance(idx, (int, slice))

            else (self.by_curie.get(str(idx).strip().upper()) or self.by_normalized_label.get(str(idx).strip().lower()))

        )

    if not hasattr(_cached_cls, "get"):

        _cached_cls.get = lambda self, k, d=None: (

            self.by_curie.get(str(k).strip().upper(), d) if hasattr(self, "by_curie") else d

        )


















# ── Sidebar: chế độ làm việc, và (mục Báo cáo nghiên cứu) trạng thái hệ thống ──
WORKSPACE_DEMO = "💬 Hỏi đáp nhãn thực phẩm"
WORKSPACE_REPORT = "🔬 Báo cáo nghiên cứu"

with st.sidebar:

    st.markdown(
        f'<div class="fh-brand"><div class="fh-logo">{_SHIELD_SVG}</div><div><b>Food Health <span>QA</span></b>'
        '<small>Hỏi đáp Dinh dưỡng &amp; An toàn Phụ gia</small></div></div>',
        unsafe_allow_html=True,
    )

    # Chế độ làm việc: Hỏi đáp (khung chat + lịch sử) hoặc Báo cáo nghiên cứu (kèm trạng thái hệ thống)
    app_mode = st.radio(
        "Chế độ:", [WORKSPACE_DEMO, WORKSPACE_REPORT],
        key="app_mode", label_visibility="collapsed",
        help="Hỏi đáp: trò chuyện với hệ thống trên ảnh nhãn. Báo cáo nghiên cứu: kết quả đánh giá 3 cấu hình A/B/C.",
    )
    # Số câu/ảnh của bộ đánh giá và lưu ý "chưa được chuyên gia thẩm định" đã nằm ở đoạn mở đầu trang Báo cáo
    # nghiên cứu (research_report._hero) → không lặp ở thanh bên; trạng thái PaddleOCR/VietOCR cũng bỏ khỏi thanh bên.




def _fold_vn(text):
    import unicodedata
    text = unicodedata.normalize("NFD", str(text or "").lower().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn")


def _fold_text(text):
    return re.sub(r"[\s()\-_.]", "", _fold_vn(text))


def focus_terms(qa, evaluation):
    """Phụ gia/dị nguyên mà câu hỏi nhắc tới (nếu không có thì lấy các mục đang bị cảnh báo)."""
    from modules.constraint_model import ALLERGEN_KEYWORDS
    ents = (qa or {}).get("entities", {})
    codes = [str(c) for c in ents.get("additives", []) if c]
    allergens = [str(a) for a in ents.get("allergens", []) if a]
    from_question = bool(codes or allergens)
    if not from_question:
        for alert in (evaluation or {}).get("alerts", []):
            codes.append(str(alert.get("additive", "")))
    keys = {re.sub(r"^(ins|e)", "", _fold_text(c)) for c in codes if c}
    keys.discard("")
    allergen_words = set()
    for a in allergens:
        allergen_words.add(_fold_vn(a))
        allergen_words.update(_fold_vn(k) for k in ALLERGEN_KEYWORDS.get(a, []))
    return {"codes": keys, "allergen_words": allergen_words, "from_question": from_question,
            "labels": codes + allergens}


def _matches_focus(text, focus):
    flat = _fold_text(text)
    if any(k and k in flat for k in focus["codes"]):
        return True
    folded = _fold_vn(text)
    return any(w and w in folded for w in focus["allergen_words"])


def _passage_ins(p):
    raw = p.get("ins_codes") or []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = re.findall(r"\w+", raw)
    return {re.sub(r"^(ins|e)", "", _fold_text(c)) for c in raw if c}


def _split_passages_by_question(passages, qa):
    """Tách đoạn trích thành (liên quan trực tiếp đến câu hỏi, còn lại) — chỉ để SẮP XẾP hiển thị, không bỏ đoạn nào.

    Xét theo CHỦ ĐỀ của đoạn, không theo chữ trùng bất kỳ (đoạn INS 500 có "cá phi lê" trong danh mục thực phẩm không
    phải đoạn về dị nguyên cá; "cá" cũng không được khớp vào "các"):
      - đoạn có mã INS: liên quan khi mã đó là mã câu hỏi nhắc tới;
      - đoạn nhóm dị nguyên: liên quan khi TÊN NHÓM (phần trước "Từ khóa") chứa từ khóa của dị nguyên được hỏi;
      - đoạn khác: liên quan khi chứa mã được hỏi hoặc từ khóa dị nguyên được hỏi, khớp nguyên từ.
    Câu hỏi không nêu phụ gia/dị nguyên nào → không tách (trả về ([], passages))."""
    from modules.constraint_model import ALLERGEN_KEYWORDS
    ents = (qa or {}).get("entities", {})
    codes = {re.sub(r"^(ins|e)", "", _fold_text(c)) for c in ents.get("additives", []) if c} - {""}
    words = set()
    for a in ents.get("allergens", []):
        words.add(str(a).lower())
        words.update(str(k).lower() for k in ALLERGEN_KEYWORDS.get(a, []))
    words.discard("")
    if not (codes or words):
        return [], list(passages)

    def has_word(text):
        low = str(text or "").lower()
        return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", low) for w in words)

    def has_code(text):
        low = str(text or "").lower()
        return any(re.search(rf"(?<![\w.]){re.escape(c)}(?![\w.])", low) for c in codes)

    direct, other = [], []
    for p in passages:
        text = str(p.get("text", ""))
        ins = _passage_ins(p)
        if ins:
            hit = bool(ins & codes)
        elif p.get("kind") == "allergen_group":
            hit = has_word(text.split("Từ khóa", 1)[0])
        else:
            hit = has_word(text) or has_code(text)
        (direct if hit else other).append(p)
    return direct, other


def _passage_line(p, html=False):
    """Một dòng đoạn trích: mã vị trí nguồn + nội dung rút gọn (dấu cắt "[truncated]" của bản trích PDF → "…")."""
    txt = re.sub(r"\s*(?:\.{3}|…)?\s*\[truncated\]\s*", "… ", str(p.get("text", ""))).strip()
    txt = m_evidence._clip(txt, 200)
    loc = str(p.get("locator", ""))
    if html:
        return f"<code>{_html.escape(loc)}</code> — {_html.escape(txt)}"
    return f"**`{loc}`** — {txt}"


_DECIMAL_DOT = re.compile(r"(?<=\d)\.(?=\d(?!\d))")


def _vn_decimal(text):
    """Đổi dấu chấm thập phân một chữ số ("3.3 g") sang dấu phẩy khi HIỂN THỊ; "1.500" (hàng nghìn) giữ nguyên.
    Chỉ dùng cho chữ hiển thị — câu gốc (cũng đưa vào lời nhắc của LLM) không đổi."""
    return _DECIMAL_DOT.sub(",", str(text))


def _fmt_score(value):
    """Điểm 0–1 hai chữ số; None (không đo được / không áp dụng) → "Không áp dụng"."""
    return "Không áp dụng" if value is None else f"{float(value):.2f}".replace(".", ",")


def render_cited_answer(cited):
    """Câu trả lời với số [n] bấm được: trỏ tới thẻ nguồn bên dưới, rê chuột hiện tên tài liệu và mục."""
    by_n = {s["n"]: s for s in cited["sources"]}

    def link(match):
        n = int(match.group(1))
        src = by_n.get(n)
        if not src:
            return match.group(0)
        tip = _html.escape(f"{src['title']} — {src['scope']}".strip(" —"), quote=True)
        return f'<sup><a href="#fh-src-{n}" target="_self" title="{tip}">[{n}]</a></sup>'

    body = re.sub(r"(?im)^\s*SAFETY_LABEL\s*:.*$", "", cited["text"]).strip()  # dòng nhãn nội bộ, không hiển thị
    st.markdown(re.sub(r"\[(\d+)\]", link, body), unsafe_allow_html=True)


def _source_origin(url):
    """Tên miền của nguồn gốc, hiện dạng chữ thường (KHÔNG bấm được): dữ liệu mở là bản lưu trong KB của hệ thống."""
    m = re.match(r"https?://([^/]+)", url or "")
    return m.group(1) if m else ""


def _show_png(png, caption):
    """Nhúng ảnh trang PDF trực tiếp (data URI) thay vì st.image: tránh lỗi ảnh vỡ khi kho media của Streamlit
    đã xoá ảnh sau khi trang chạy lại (hiện ra biểu tượng ảnh hỏng)."""
    b64 = base64.b64encode(png).decode("ascii")
    st.markdown(f'<img src="data:image/png;base64,{b64}" style="width:100%;border:1px solid #e2e8f0;border-radius:6px">'
                f'<div style="font-size:.8rem;color:#64748b;margin:.2rem 0 .6rem">{_html.escape(caption)}</div>',
                unsafe_allow_html=True)


def _render_kb_source_view(s, kp):
    """Mở dữ liệu của nguồn từ KB của hệ thống: PDF theo trang (tô sáng dòng phụ gia), HTML/.doc dạng chữ, và đoạn KB đã truy xuất."""
    rel = s.get("local_file")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), rel) if rel else None
    if not (path and os.path.isfile(path)):
        st.info("Hệ thống chưa lưu bản gốc của nguồn này trong KB. Nội dung bên dưới là đoạn trong KB mà câu trả lời đã dùng.")
        st.write(s.get("quote") or s.get("scope") or "")
        return
    name = os.path.basename(path)
    if name.lower().endswith(".pdf"):
        n_pages = m_evidence.pdf_page_count(rel)
        code = page_no = None
        hits = ()
        if s.get("ins_codes"):
            code = (st.selectbox("Mã INS", s["ins_codes"], key=kp + "-code") if len(s["ins_codes"]) > 1 else s["ins_codes"][0])
            hits = m_evidence.locate_pages(rel, code, locator=s.get("locator", ""))
        if hits:
            labels = {p: f"Trang {p}" for p, _ in hits}
            page_no = (st.radio("Trang có mục này", list(labels), format_func=labels.get, horizontal=True, key=kp + "-page")
                       if len(hits) > 1 else hits[0][0])
            png = m_evidence.render_pdf_row(rel, page_no, code)
            note = "dòng được tô sáng; vị trí do hệ thống dò theo mã INS + tên phụ gia, không phải số trang kiểm chứng thủ công"
        else:
            if s.get("ins_codes"):
                st.caption("Không dò được dòng của mã này; bạn có thể xem từng trang bên dưới.")
            page_no = st.number_input("Trang", 1, max(n_pages, 1), 1, key=kp + "-pg")
            png = m_evidence.render_pdf_page(rel, int(page_no))
            note = "toàn trang"
        if png:
            _show_png(png, f"{name} — trang {page_no}/{n_pages} ({note})")
    else:
        body = m_evidence.local_text(rel)
        if body:
            st.text_area(name, body, height=380, disabled=True, key=kp + "-txt")
    with open(path, "rb") as fh:
        st.download_button(f"📁 Tải file {name}", data=fh.read(), file_name=name, key=kp + "-dl", on_click="ignore")


def render_source_list(sources, key="x"):
    """Thẻ nguồn + chọn một nguồn để mở dữ liệu ngay trong app (từ KB của hệ thống, không dẫn ra link ngoài).
    `key` ổn định theo từng tin nhắn để trạng thái chọn không bị đặt lại khi trang chạy lại."""
    cards = []
    for s in sources:
        origin = _source_origin(s["url"])
        origin_html = f' · <span style="opacity:.7">nguồn gốc: {_html.escape(origin)}</span>' if origin else ""
        scope = f'<div><b>Mục / điều khoản:</b> {_html.escape(s["scope"])}</div>' if s["scope"] else ""
        quote = (f'<blockquote style="margin:.4rem 0;padding:.4rem .8rem;border-left:3px solid #0d9488;'
                 f'font-size:.88rem;color:#1e293b;background:#f8fafc;border-radius:4px">{_html.escape(s["quote"])}</blockquote>') if s["quote"] else (
                 '<div style="font-size:0.82rem;color:#64748b;margin:.2rem 0"><i>(Nguồn đối chiếu theo mục / điều khoản nêu trên)</i></div>')
        verified = " · ✅ đã đối chiếu với văn bản gốc" if s["verified"] else ""
        cards.append(
            f'<div id="fh-src-{s["n"]}" style="border:1px solid rgba(128,128,128,.35);border-radius:8px;'
            f'padding:.6rem .8rem;margin:.4rem 0">'
            f'<div><b>[{s["n"]}]</b> {_html.escape(s["title"])}</div>{scope}{quote}'
            f'<div style="font-size:.85em;opacity:.85">🛡️ Mức tin cậy nguồn: {_html.escape(s["tier_label"])}{verified}'
            f' · <code>{_html.escape(s["locator"] or s["citation_id"])}</code>{origin_html}</div></div>'
        )
    st.markdown("".join(cards), unsafe_allow_html=True)
    kp = f"fh-src-{key}"
    labels = {s["n"]: f"[{s['n']}] {s['title'][:70]}" + ("" if s.get("local_file") else " (chỉ có đoạn trích)") for s in sources}
    chosen = st.selectbox("📂 Mở dữ liệu nguồn trong KB của hệ thống", list(labels), index=None,
                          format_func=labels.get, placeholder="Chọn một nguồn để xem…", key=kp + "-pick")
    if chosen is not None:
        _render_kb_source_view(next(s for s in sources if s["n"] == chosen), f"{kp}-{chosen}")


def render_recognition_summary(rows, key="x", compact=False):
    """Khung 'máy đọc được gì trên nhãn' cho MỌI phụ gia: chữ trên ảnh → chất được nhận diện → ADI → nguồn.
    Dựng bằng code từ kết quả liên kết (không do LLM viết), để người dùng/người kiểm duyệt đối chiếu ngay với ảnh."""
    if not rows:
        return
    linked = [r for r in rows if r["status"] == "linked"]
    unlinked = [r for r in rows if r["status"] != "linked"]
    title = f"🔎 Máy đọc được trên nhãn: {len(linked)} phụ gia được nhận diện" + (
        f", {len(unlinked)} cụm chưa nhận diện được" if unlinked else "")
    options = {}
    # on_change="rerun" + key: khung theo dõi trạng thái mở/đóng trong session_state để _reset_view_state đóng được
    # khi gửi tin nhắn mới (khung không theo dõi thì trình duyệt tự nhớ trạng thái mở, code không đóng được).
    # Khung nằm trong fragment của tin nhắn nên bấm mở/đóng chỉ vẽ lại tin nhắn đó. Khóa tách theo chế độ gọn/chi tiết:
    # ở chế độ chi tiết khung mặc định MỞ, không bị trạng thái "đóng" của chế độ gọn đè lên.
    with st.expander(title, expanded=not compact, key=f"fh_exp_rec_{key}_{'c' if compact else 'd'}", on_change="rerun"):
        st.caption("Chữ ở cột trái là chữ máy đọc từ ảnh. Hãy so với ảnh nhãn để biết máy có đọc nhầm không.")
        lines = []
        for i, r in enumerate(rows):
            raw = r["raw"].replace("`", "'")
            if r["status"] != "linked":
                lines.append(f"- Chữ trên ảnh `{raw}` → ⚠️ **chưa nhận diện được trong cơ sở tri thức** "
                             f"(có thể OCR đọc sai); hệ thống không đoán.")
                continue
            how = f" ({r['how']})" if r["how"] else ""
            adi = f" Theo dữ liệu: {r['adi_text']}." if r["adi_text"] else " Chưa có ADI trong cơ sở tri thức."
            src = ""
            if r["sources"]:
                src = " Nguồn: " + "; ".join(f"*{s['title']}*" for s in r["sources"]) + "."
            lines.append(f"- Chữ trên ảnh `{raw}` → nhận diện là **{r['ins_code']} — {r['name']}**{how}.{adi}{src}")
            for j, s in enumerate(r["sources"]):
                options[(i, j)] = f"{r['ins_code']} · {s['role']} — {s['title'][:60]}" + ("" if s.get("local_file") else " (chỉ có đoạn trích)")
        st.markdown("\n".join(lines))
        if options:
            kp = f"fh-recog-{key}"
            chosen = st.selectbox("📂 Mở nguồn để đối chiếu", list(options), index=None, format_func=options.get,
                                  placeholder="Chọn một dòng để xem dữ liệu nguồn trong KB…", key=kp + "-pick")
            if chosen is not None:
                _render_kb_source_view(rows[chosen[0]]["sources"][chosen[1]], f"{kp}-{chosen[0]}-{chosen[1]}")


# ── Kiểm tra nhận định bằng GIÁM KHẢO LLM — đúng phương pháp faithfulness của báo cáo ──
# Dùng nguyên hàm judge_one của scripts_research/judge_faithfulness.py (cùng prompt PROMPT_VERSION, cùng bước kiểm tra
# câu trích nguyên văn có thật trong bằng chứng) và cùng giám khảo cố định như lần chấm của báo cáo. Chỉ chạy khi người
# dùng bấm nút (mỗi lần là một lượt gọi Gemini). Kết quả chỉ hiển thị, KHÔNG ghi vào data/analysis/ → không đổi số liệu.
# (Trước đây giao diện dùng đối chiếu TRÙNG TỪ KHÓA — modules/nli_verifier — không hiểu nghĩa câu; đã bỏ khỏi giao diện.)
FAITH_JUDGE_MODEL = "gemini-3.6-flash"


@st.cache_resource(show_spinner=False)
def _judge_module():
    import importlib.util
    path = Path(__file__).resolve().parent / "scripts_research" / "judge_faithfulness.py"
    spec = importlib.util.spec_from_file_location("fh_judge_faithfulness", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAITH_JUDGE_TIMEOUT_S = 90   # giới hạn cho MỘT lượt gọi giám khảo trên giao diện; quá thì báo lỗi, người dùng tự bấm chạy lại


class _JudgeCallError(RuntimeError):
    """Lỗi gọi giám khảo, thông điệp đã viết sẵn cho người dùng."""


def _judge_call_gemini(prompt, temperature=0.0, max_output_tokens=4096, api_key=None):
    """Gọi đúng FAITH_JUDGE_MODEL, mỗi khóa MỘT lần, có giới hạn thời gian, KHÔNG chờ thử lại.

    Hàm gọi chung (pipeline._call_gemini_with_fallback) chờ 10+30+60+120 s khi Gemini quá tải và thử nhiều khóa — hợp
    với chạy đánh giá hàng loạt, không hợp với một nút bấm. Hàm này chỉ dùng cho giám khảo trên giao diện, không đổi
    biến môi trường hay mô hình người dùng đang chọn, và không đụng tới hàm gọi chung của pipeline."""
    from google import genai
    from google.genai import types as gtypes
    from modules import llm_keys
    keys = llm_keys.load_keys()
    if not keys:
        raise _JudgeCallError("chưa cấu hình khóa Gemini (GEMINI_API_KEYS trong .env).")
    reasons = []
    for key in keys:
        try:
            client = genai.Client(api_key=key, http_options=gtypes.HttpOptions(timeout=FAITH_JUDGE_TIMEOUT_S * 1000))
            resp = client.models.generate_content(
                model=FAITH_JUDGE_MODEL, contents=prompt,
                config={"temperature": temperature, "max_output_tokens": max_output_tokens})
            text = (resp.text or "").strip()
            if text:
                return text
            raise _JudgeCallError("giám khảo trả về nội dung rỗng.")
        except _JudgeCallError:
            raise
        except Exception as exc:  # noqa: BLE001
            kind = llm_keys.classify_error(exc)
            low = str(exc).lower()
            if kind in ("daily", "auth"):        # khóa này hết hạn mức ngày / hỏng → thử khóa kế
                reasons.append(kind)
                continue
            if kind == "rate":
                raise _JudgeCallError("Gemini đang giới hạn số lượt gọi theo phút — đợi khoảng 1 phút rồi bấm chạy lại.")
            if "503" in low or "unavailable" in low or "overloaded" in low or "high demand" in low:
                raise _JudgeCallError(f"Gemini đang quá tải ({FAITH_JUDGE_MODEL}) — thử lại sau ít phút.")
            if "timeout" in low or "timed out" in low or "deadline" in low:
                raise _JudgeCallError(f"Gemini không phản hồi sau {FAITH_JUDGE_TIMEOUT_S} giây — thử lại sau.")
            if "404" in low or "not found" in low:
                raise _JudgeCallError(f"không tìm thấy model {FAITH_JUDGE_MODEL} với khóa hiện có.")
            if any(s in low for s in ("connect", "network", "getaddrinfo", "ssl", "connection")):
                raise _JudgeCallError("không kết nối được tới Gemini (kiểm tra mạng) — thử lại sau.")
            raise _JudgeCallError(f"Gemini báo lỗi: {str(exc)[:200]}")
    if reasons and all(r == "daily" for r in reasons):
        raise _JudgeCallError("mọi khóa Gemini đã hết hạn mức trong ngày — thử lại vào ngày mai.")
    raise _JudgeCallError("không khóa Gemini nào dùng được (hết hạn mức hoặc khóa không hợp lệ).")


def _run_faith_judge(res):
    """Chấm câu trả lời của một lượt bằng giám khảo cố định. Trả về dict kết quả (lưu vào res["faith_judge"]).

    Dùng nguyên judge_one (prompt + kiểm tra câu trích), chỉ thay chỗ gọi LLM của bản module đã nạp riêng cho giao
    diện (judge.pl) bằng _judge_call_gemini — không đổi gì ở module pipeline dùng chung."""
    import types as _types
    judge = _judge_module()
    if not str(res.get("llm_context") or "").strip():
        # lượt lưu trước khi giao diện giữ ngữ cảnh LLM đã đọc: không chấm trên bằng chứng thiếu (sẽ sai lệch)
        return {"error": "lượt này được lưu trước khi hệ thống giữ lại ngữ cảnh mà mô hình đã đọc, nên không chấm "
                         "được — hãy hỏi lại câu này rồi bấm kiểm tra.",
                "judge_model_fixed": FAITH_JUDGE_MODEL}
    prediction = {
        "id": "chat", "config": "C",
        "answer": res.get("llm_answer") or "",
        "llm_context": res.get("llm_context"),             # đúng phần thông tin LLM đã đọc (như cách chấm của báo cáo)
    }
    judge.pl = _types.SimpleNamespace(_call_llm=_judge_call_gemini, get_last_llm_model=lambda: FAITH_JUDGE_MODEL)
    try:
        out = judge.judge_one(prediction, {})
    except _JudgeCallError as exc:
        out = {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 — lỗi bất ngờ: báo lỗi, không làm hỏng câu trả lời
        out = {"error": f"lỗi khi chấm ({type(exc).__name__}: {str(exc)[:200]})"}
    if out.get("error") == "judge_output_unparseable":
        out = {"error": "giám khảo trả lời sai định dạng (không đọc được kết quả) — bấm chạy lại."}
    elif out.get("error") == "llm_call_failed":
        out = {"error": "không gọi được Gemini — bấm chạy lại."}
    elif out.get("error") == "missing_context":
        out = {"error": "thiếu ngữ cảnh mà mô hình đã đọc — hãy hỏi lại câu này rồi bấm kiểm tra."}
    out["judge_model_fixed"] = FAITH_JUDGE_MODEL
    out["prompt_version"] = getattr(judge, "PROMPT_VERSION", "")
    return out


def _model_display(name):
    """'gemini-3.6-flash' → 'Gemini 3.6 Flash' (tên đọc được, không để mã kỹ thuật)."""
    name = str(name or "").strip()
    return " ".join(w if any(ch.isdigit() for ch in w) else w.capitalize() for w in name.split("-")) or "mô hình giám khảo"


_JUDGE_LABEL_VI = {
    "SUPPORTED": "✅ Có căn cứ trong bằng chứng",
    "CONTRADICTED": "❌ Trái với bằng chứng",
    "NOT_ENOUGH_INFO": "⚪ Bằng chứng không đề cập",
}


def render_faith_judge(res, key):
    """Mục ở tab Kỹ thuật: nút chấm + bảng kết quả của giám khảo."""
    st.markdown("##### 🛡️ Kiểm tra nhận định bằng giám khảo LLM")
    if not res.get("llm_answer"):
        st.caption("Lượt này không có câu trả lời của mô hình ngôn ngữ nên không có nhận định để kiểm tra.")
        return
    st.caption(
        f"Mô hình {FAITH_JUDGE_MODEL} chấm từng câu trong câu trả lời: câu đó có dựa đúng vào chữ trên nhãn và các nguồn "
        "đã dùng không. Mỗi kết luận phải kèm một đoạn trích nguyên văn từ nguồn, và hệ thống kiểm tra đoạn trích có thật. "
        "Cùng cách chấm với báo cáo; kết quả chỉ để tham khảo.")
    result = res.get("faith_judge")
    if result is None:
        if st.button("Kiểm tra nhận định bằng giám khảo LLM", key=f"faith_judge_{key}"):
            with st.spinner(f"Giám khảo {FAITH_JUDGE_MODEL} đang chấm…"):
                res["faith_judge"] = _run_faith_judge(res)
            _persist_history()
            st.rerun()
        return
    if result.get("error"):
        st.warning(f"⚠️ Chưa chấm được — {result['error']} Câu trả lời ở trên không bị ảnh hưởng; bấm **Chạy lại** "
                   "khi muốn thử lần nữa.")
        if st.button("🔁 Chạy lại", key=f"faith_judge_retry_{key}"):
            res.pop("faith_judge", None)
            st.rerun()
        return
    claims = result.get("claims") or []
    if not claims:
        st.caption("Câu trả lời không có nhận định nào để chấm.")
        return
    n_sup = sum(c["label"] == "SUPPORTED" for c in claims)
    n_con = sum(c["label"] == "CONTRADICTED" for c in claims)
    st.markdown(f"**{n_sup}/{len(claims)} câu có căn cứ trong bằng chứng**"
                + (f" · ⚠️ **{n_con} câu trái với bằng chứng**" if n_con else "")
                + f" · do {_model_display(result.get('judge_model') or result.get('judge_model_fixed'))} chấm, "
                  "cùng cách chấm đã dùng trong báo cáo")
    show_table([{
        "Câu trong câu trả lời": c["text"],
        "Kết quả": _JUDGE_LABEL_VI.get(c["label"], c["label"]),
        "Đoạn bằng chứng giám khảo chép": c.get("quote") or "—",
        "Ghi chú": ("giám khảo ghi " + _JUDGE_LABEL_VI.get(c.get("judge_label"), str(c.get("judge_label")))
                    + " nhưng đoạn chép không có trong bằng chứng → hạ xuống 'không đề cập'")
                   if c.get("judge_label") and c.get("judge_label") != c["label"] else "",
    } for c in claims], min_widths={"Câu trong câu trả lời": "240px", "Đoạn bằng chứng giám khảo chép": "200px"})


def build_normalization_rows(linked_results):
    rows = []
    for r in linked_results:
        e = r.get("matched_entity")
        if not e:
            continue
        curie = e.get("foodon_curie")
        if not curie or curie == "FOODON:00000000":
            curie = (find_foodon_exact_label(r["raw_mention"], foodon_entities) or {}).get("curie", "—")
        rows.append({
            "Chữ trên nhãn": r["raw_mention"],
            "Thực thể chuẩn": e.get("canonical_name", ""),
            "INS / E": e.get("ins_code", "") or "—",
            "FoodOn": curie or "—",
            "Mức khớp (theo luật)": _fmt_score(r.get("confidence_tau")),
        })
    return rows


def regulatory_table_rows(regs):
    rows = []
    for reg in regs:
        adi = reg.get("adi", {})
        vn = reg.get("vn_regulation")
        status = adi.get("compliance_status")
        if adi.get("max_daily_intake_mg"):
            limit = f"{adi['max_daily_intake_mg']:.0f} mg/ngày"
        else:
            limit = {
                "GMP": "GMP (không có ADI dạng số)",
                "NO_NUMERIC_ADI": "Không có ngưỡng ADI dạng số",
                "NOT_NUMERICALLY_APPLICABLE": "ADI nhóm",
                "NOT_ESTABLISHED": "Chưa thiết lập",
            }.get(status, "Chưa xác minh")
        rows.append({
            "Phụ gia": reg["additive"],
            "ADI": adi.get("detail", "N/A"),
            "Ngưỡng tối đa": limit,
            "Nguồn ADI": adi.get("source", ""),
            "TT 24/2019/TT-BYT": (_code_vi(vn["status"], {"SOURCE_REVIEW_REQUIRED": "Chưa đối chiếu văn bản"})
                                  if vn else "Chưa xác minh"),
        })
    return rows


# ═════════════════════════════════════════════════════════════════════════
# GIAO DIỆN HỎI ĐÁP DẠNG CHAT (kiểu Gemini)
# Người dùng nhập tự do: ảnh nhãn (nút +), câu hỏi, hồ sơ sức khỏe — trong cùng một ô.
# Khi đủ ảnh + câu hỏi → chạy đúng pipeline cũ (OCR → chuẩn hóa → truy xuất → guardrail → trả lời).
# ═════════════════════════════════════════════════════════════════════════
import modules.chat_intake as m_chat

CHAT_CSS = """
<style>
[data-testid="stMainBlockContainer"],.main .block-container{max-width:980px!important;margin:0 auto!important;padding-bottom:7rem!important}
[data-testid="stBottomBlockContainer"]{max-width:980px!important;margin:0 auto!important;padding-bottom:1.2rem!important}
[data-testid="stBottom"],[data-testid="stBottom"] > div{background:transparent!important}
[data-testid="stChatInput"]{border-radius:32px!important;background:#fff!important;border:1px solid #e2e8f0!important;
  box-shadow:0 6px 24px rgba(15,23,42,.10)!important;padding:6px 8px 6px 12px!important}
[data-testid="stChatInput"]:focus-within{border-color:#c7d2fe!important;box-shadow:0 6px 28px rgba(79,70,229,.14)!important}
[data-testid="stChatInput"] textarea{font-size:.98rem!important;background:transparent!important}
[data-testid="stChatMessage"]{background:transparent!important;padding:.4rem 0!important;gap:.8rem}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){flex-direction:row-reverse}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]{
  background:#e9eef6;border-radius:20px 4px 20px 20px;padding:10px 16px;max-width:78%;margin-left:auto;flex:0 1 auto}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p{font-size:.92rem!important}
.fh-greet{margin:9vh 0 26px 0}
.fh-greet .hi{font-size:2.5rem;font-weight:800;letter-spacing:-.03em;line-height:1.15;
  background:linear-gradient(90deg,#0d9488,#4f46e5 55%,#db2777);-webkit-background-clip:text;background-clip:text;color:transparent}
.fh-greet .sub{font-size:2.1rem;font-weight:700;letter-spacing:-.03em;color:#c4c7c5;line-height:1.2;margin-top:4px}
.fh-tips{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0 8px}
.fh-tip{background:#fff;border:1px solid #e2e8f0;border-radius:16px;padding:14px 16px;font-size:.82rem;line-height:1.55;color:#334155;min-height:96px}
.fh-tip b{display:block;margin-bottom:4px;color:#0f172a;font-size:.84rem}
.fh-tip i{color:#475569}
.fh-ctx{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 0 0}
.fh-ctx span{font-size:.74rem;font-weight:500;color:#334155;background:#fff;border:1px solid #e2e8f0;border-radius:999px;padding:4px 12px}
.fh-ctx span.miss{color:#92400e;background:#fffbeb;border-color:#fde68a}
.fh-ctx span.ok{color:#065f46;background:#ecfdf5;border-color:#a7f3d0}
.st-key-fh_inputbar{position:relative}
.st-key-fh_inputbar [data-testid="stChatInput"] textarea{padding-right:150px!important}
.st-key-fh_inputbar .st-key-llm_provider_select{position:absolute!important;right:60px;bottom:16px;z-index:20;width:104px!important}
/* bỏ viền + nền xám của luật chung cho ô chọn (role="group"), để ô mô hình nằm phẳng trong thanh chat như Gemini */
.st-key-fh_inputbar .st-key-llm_provider_select div[role="group"],
.st-key-fh_inputbar .st-key-llm_provider_select div[role="group"]:focus-within{background:transparent!important;border:none!important;box-shadow:none!important}
.st-key-fh_inputbar .st-key-llm_provider_select div[data-baseweb="select"]{min-height:36px!important}
.st-key-fh_inputbar .st-key-llm_provider_select div[data-baseweb="select"] > div{background:transparent!important;border:none!important;box-shadow:none!important;
  min-height:34px!important;border-radius:999px!important;cursor:pointer}
.st-key-fh_inputbar .st-key-llm_provider_select div[data-baseweb="select"] > div:hover{background:#f1f5f9!important}
.st-key-fh_inputbar .st-key-llm_provider_select div[data-baseweb="select"] *{font-size:.86rem!important;font-weight:600;color:#1f2937!important;justify-content:flex-end}
.fh-hint{text-align:center;font-size:.72rem;color:#64748b;margin-top:6px}
.fh-hint b{color:#334155}
.fh-prod{display:flex;align-items:center;gap:12px;padding:10px 12px;margin:0 0 10px 0;border-radius:14px;background:#f8fafc;border:1px solid #e2e8f0}
.fh-prod img{width:56px;height:56px;object-fit:cover;border-radius:10px;border:1px solid #e2e8f0}
.fh-prod .t{font-size:.84rem;line-height:1.45;color:#334155}
.fh-prod .t b{color:#0f172a}
.fh-prod .t small{display:block;color:#64748b;font-size:.74rem}
/* tiêu đề mục: chữ nhỏ viết hoa + đường kẻ mảnh, dễ lướt mắt qua 3 mục */
.fh-sec{display:flex;align-items:center;gap:10px;margin:18px 0 8px;font-size:.72rem;font-weight:700;letter-spacing:.06em;color:#475569}
.fh-sec::after{content:"";flex:1;height:1px;background:#e2e8f0}
/* thẻ kết luận: một khối lớn, màu theo mức độ */
.fh-verdict{display:flex;gap:12px;align-items:flex-start;padding:14px 16px;border-radius:14px;border:1px solid;border-left-width:6px;margin:4px 0 10px}
.fh-verdict .ic{font-size:1.5rem;line-height:1.2}
.fh-verdict .tt{font-size:1.02rem;font-weight:700;line-height:1.3}
.fh-verdict .mm{font-size:.86rem;line-height:1.55;margin-top:3px}
.fh-verdict.success{background:#f0fdf4;border-color:#86efac;color:#14532d}
.fh-verdict.warning{background:#fffbeb;border-color:#fcd34d;color:#78350f}
.fh-verdict.error{background:#fef2f2;border-color:#fca5a5;color:#7f1d1d}
.fh-verdict.info{background:#f8fafc;border-color:#cbd5e1;color:#334155}
/* câu "Tóm lại" cuối câu trả lời: không nền/viền khung, chỉ một đường kẻ mảnh phía trên — chỉ khung kết luận đầu có màu */
.fh-bottomline{margin:14px 0 2px;padding:10px 2px 0;font-size:.92rem;line-height:1.6;border-top:1px solid #e2e8f0;color:#334155}
/* lưu ý ở cuối câu trả lời (ℹ️ thông tin thêm, không đổi kết luận): không nền, vạch xanh xám mảnh bên trái */
div[data-testid="stExpander"] details.fh-more-pass{border:none!important;border-top:1px solid #e2e8f0!important;
  border-radius:0!important;box-shadow:none!important;background:transparent!important;margin:10px 0 6px;padding:8px 0 0;
  font-size:.84rem;color:#64748b}
div[data-testid="stExpander"] details.fh-more-pass>summary{cursor:pointer;font-weight:600;font-size:.84rem;color:#475569;
  padding:2px 0;background:transparent!important;list-style-position:inside}
div[data-testid="stExpander"] details.fh-more-pass>summary:hover{color:#0f172a;background:transparent!important}
div[data-testid="stExpander"] details.fh-more-pass p{margin:6px 0;line-height:1.5}
.fh-notes{margin:14px 0 4px;padding:2px 0 2px 12px;border-left:3px solid #94a3b8;color:#334155;font-size:.84rem;line-height:1.6}
.fh-notes .h{font-weight:700;margin-bottom:4px}
/* lý do kết luận ngay dưới khung kết luận: mỗi dòng mở đầu bằng ⚠️, không chấm đầu dòng, dòng dài thụt sau biểu tượng */
.fh-reasons{margin:8px 0 4px;font-size:.92rem;line-height:1.6}
.fh-reasons>div{padding-left:1.7em;text-indent:-1.7em;margin:4px 0}
.fh-reasons>div.more{text-indent:0;color:#64748b;font-size:.86rem}
.fh-notes ul{margin:0;padding-left:1.1rem}
.fh-notes li{margin:3px 0}
</style>
"""
st.markdown(CHAT_CSS, unsafe_allow_html=True)


def _new_ctx():
    return {
        "image": None, "image_name": "", "sample_key": "custom", "product_name": "",
        "ocr_result": None, "mentions": [], "profile": m_chat.empty_profile(), "pending_question": "",
        "image_no": 0, "image_thumb": None, "display_name": "", "image_count": 0, "awaiting_image_choice": False,
        "annotated_images": {},   # số ảnh → ảnh có khung OCR (lưu MỘT lần cho mọi câu trả lời trên ảnh đó)
        "linked_cache": None,     # (số ảnh, kết quả liên kết phụ gia) — chỉ phụ thuộc chữ trên nhãn
        "last_focus": [],         # đối tượng câu hỏi gần nhất (để hiểu câu nối tiếp "chất đó…")
        "last_question": "",      # câu hỏi gần nhất — trả lời lại khi người dùng sửa thông tin nhãn
        "label_corrections": [],  # các câu sửa nhãn của người dùng cho ảnh hiện tại
    }


if "chat" not in st.session_state:
    st.session_state["chat"] = []
if "ctx" not in st.session_state:
    st.session_state["ctx"] = _new_ctx()
chat = st.session_state["chat"]
ctx = st.session_state["ctx"]


def _thumb_bytes(img, size=480):
    try:
        t = img.convert("RGB").copy()
        t.thumbnail((size, size))
        buf = io.BytesIO()
        t.save(buf, format="JPEG", quality=80)
        return buf.getvalue()
    except Exception:
        return None


def _annotated_bytes(img):
    """Ảnh có khung OCR → JPEG bytes (≤1200 px): nhẹ hơn ảnh PIL trong session và hiển thị được bằng data URI."""
    if img is None or isinstance(img, (bytes, bytearray)):
        return img
    return _thumb_bytes(img, 1200)


def _show_inline_image(img, caption=""):
    """Hiện ảnh (PIL hoặc bytes JPEG) bằng data URI, không qua kho media của Streamlit (nó xoá ảnh khi trang chạy lại
    → biểu tượng ảnh hỏng, alt "0")."""
    data = bytes(img) if isinstance(img, (bytes, bytearray)) else (_thumb_bytes(img, 1600) if img is not None else None)
    if not data:
        st.caption("Ảnh có khung OCR không còn trong phiên này.")
        return
    cap = (f'<div style="font-size:.8rem;color:#64748b;margin:.2rem 0 .6rem;text-align:center">{_html.escape(caption)}</div>'
           if caption else "")
    # giới hạn khung hình: ảnh nhãn dọc trước đây giãn hết bề ngang → rất cao; giờ tối đa 600 px chiều cao, căn giữa
    st.markdown(f'<img src="data:image/jpeg;base64,{base64.b64encode(data).decode("ascii")}" alt="Ảnh có khung OCR" '
                f'style="display:block;margin:0 auto;max-width:100%;max-height:600px;width:auto;height:auto;'
                f'object-fit:contain;border:1px solid #e2e8f0;border-radius:6px">{cap}', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════
# TAB "🔬 Báo cáo nghiên cứu": giao diện của commit f2694d50 (chọn ảnh mẫu/tải ảnh, hồ sơ, câu hỏi → kết quả 4 tab).
# Giữ nguyên mã giao diện và xử lý của commit đó; chỉ lấy NHANES/FNDDS từ bản nạp nền. Không có thanh nhập chat.
# ═════════════════════════════════════════════════════════════════════════




if app_mode == WORKSPACE_REPORT:
    # Báo cáo nghiên cứu = KẾT QUẢ ĐÁNH GIÁ BỘ QA (đọc từ các file kết quả của scripts_research), không phải công cụ phân tích từng câu
    # Xóa ngay ô chat của trang Hỏi đáp (vùng st.bottom). Nếu để nó tồn tại tới hết lượt chạy, Streamlit giữ khung
    # chính bám đáy → trang báo cáo cuộn xuống và trông như "hiện từ dưới lên", rồi nhảy về đầu khi chạy xong.
    with st.bottom:
        st.empty()
    import modules.research_report as m_report
    importlib.reload(m_report)  # server Streamlit đang chạy có thể giữ bản cũ của mô-đun trong bộ nhớ
    m_report.render_research_report(DATA_DIR)
    st.stop()

import modules.chat_history as m_history  # noqa: E402

_VIEW_STATE_PREFIXES = ("detail_", "fh_exp_")


def _reset_view_state():
    """Đưa mọi câu trả lời về dạng GỌN: bỏ trạng thái 'Xem chi tiết' (detail_<i>) và trạng thái mở của các khung
    thu gọn có theo dõi trạng thái (fh_exp_*, vd "Máy đọc được trên nhãn", "Mở nguồn"). Xóa khóa → lần vẽ sau các
    khung trở về mặc định (đóng). Gọi khi đổi/tạo cuộc trò chuyện và khi gửi tin nhắn mới."""
    for k in [k for k in st.session_state if str(k).startswith(_VIEW_STATE_PREFIXES)]:
        del st.session_state[k]


def _toggle_detail(i):
    st.session_state[f"detail_{i}"] = not st.session_state.get(f"detail_{i}", False)


def _start_new_chat():
    st.session_state["chat"] = []
    st.session_state["ctx"] = _new_ctx()
    st.session_state["conv_id"] = None
    _reset_view_state()


def _open_conversation(conv_id):
    loaded = m_history.load_conversation(conv_id)
    if loaded is None:
        st.session_state["history_error"] = "Không mở được cuộc trò chuyện này (file bị lỗi hoặc đã xóa)."
        return
    saved_chat, saved_ctx = loaded
    st.session_state["chat"] = saved_chat
    st.session_state["ctx"] = {**_new_ctx(), **saved_ctx}   # ảnh gốc không lưu; hỏi tiếp dùng chữ OCR đã lưu
    st.session_state["conv_id"] = conv_id
    st.session_state.pop("history_error", None)
    _reset_view_state()


def _persist_history():
    """Lưu cuộc trò chuyện hiện tại vào data/chat_history/ (lỗi ghi file không được làm vỡ cuộc trò chuyện)."""
    msgs = st.session_state.get("chat") or []
    if not msgs:
        return
    try:
        cid = st.session_state.get("conv_id") or m_history.new_id()
        m_history.save_conversation(cid, msgs, st.session_state.get("ctx"))
        st.session_state["conv_id"] = cid
    except Exception as exc:  # noqa: BLE001
        st.session_state["history_error"] = f"Chưa lưu được lịch sử: {exc}"


def _delete_conversation(conv_id):
    m_history.delete_conversation(conv_id)
    if conv_id == st.session_state.get("conv_id"):
        _start_new_chat()


# Nút dùng on_click: callback chạy TRƯỚC lần chạy lại do bấm nút, nên chỉ cần 1 lần chạy lại toàn trang
# (trước đây bấm nút → chạy lại → xử lý → st.rerun() → chạy lại lần 2).
with st.sidebar:
    st.button("✨ Trò chuyện mới", width="stretch", on_click=_start_new_chat)
    _history = m_history.list_conversations(limit=30)
    if _history:
        st.markdown('<div class="fh-label">🕘 Lịch sử hỏi đáp</div>', unsafe_allow_html=True)
        _current = st.session_state.get("conv_id")
        for _item in _history:
            _c1, _c2 = st.columns([6, 1], vertical_alignment="center", gap="small")
            _when = (_item["updated"] or "")[:16].replace("T", " ")
            _c1.button(("▸ " if _item["id"] == _current else "") + _item["title"], key=f"hist_open_{_item['id']}",
                       width="stretch", help=f"{_when} · {_item['n_messages']} tin nhắn",
                       type="primary" if _item["id"] == _current else "secondary",
                       on_click=_open_conversation, args=(_item["id"],))
            _c2.button("", icon=":material/delete:", key=f"hist_del_{_item['id']}", type="tertiary",
                       help="Xóa cuộc trò chuyện này khỏi lịch sử",
                       on_click=_delete_conversation, args=(_item["id"],))
    if st.session_state.get("history_error"):
        st.caption("⚠️ " + st.session_state["history_error"])


# ── Xử lý một lượt hội thoại ──
def _load_image_into_ctx(img, name, sample_key, product_name, blocks, source=None):
    """Chạy OCR ngay khi nhận ảnh (một lần), kiểm tra ảnh có phải nhãn thành phần không."""
    with st.spinner(f"Đang đọc nhãn trong ảnh {name} (OCR)..."):
        ocr = run_perception_pipeline(source if source is not None else img, sample_key=sample_key, force_real_ocr=True)
    if ocr.get("is_ocr_unavailable") or not str(ocr.get("full_text", "")).strip():
        blocks.append(("error",
                       f"Không đọc được chữ trên ảnh **{name}** (OCR không khả dụng hoặc ảnh không có chữ). "
                       "Hãy chụp lại rõ nét, đủ sáng, thẳng góc với phần **Thành phần**."))
        return False
    mentions = parse_ingredients_from_ocr(ocr["full_text"], include_allergen_statements=True)
    if not mentions:
        blocks.append(("error",
                       f"Ảnh **{name}** đọc được chữ nhưng không tìm thấy danh sách **thành phần** — có thể đây không phải "
                       "nhãn thực phẩm hoặc chưa chụp đúng mặt có bảng thành phần. Vui lòng gửi ảnh khác."))
        return False
    if not product_name or product_name.lower().endswith(m_chat.PICKER_IMAGE_EXT):
        # tên dùng cho pipeline (đối chiếu sự cố/dinh dưỡng) giữ nguyên cách cũ: ghép 3 thành phần đầu
        guess = " ".join(m.get("raw_mention", "") for m in mentions[:3]).strip()
        product_name = guess[:80] or "Sản phẩm thực phẩm"
    ctx["image_count"] = int(ctx.get("image_count", 0)) + 1
    label_name = m_chat.guess_product_name(ocr["full_text"])
    ctx.update({
        "image": img, "image_name": name, "sample_key": sample_key, "product_name": product_name,
        "ocr_result": ocr, "mentions": mentions, "image_no": ctx["image_count"],
        "image_thumb": _thumb_bytes(img, 160), "awaiting_image_choice": False,
        # không đoán được tên từ nhãn → dùng tên file ảnh
        "display_name": label_name or m_chat.display_name_from_file(name),
        "name_from_label": bool(label_name),
        "linked_cache": None,
        "label_corrections": [],
    })
    ctx.setdefault("annotated_images", {})[ctx["image_no"]] = _annotated_bytes(ocr.get("annotated_image"))
    blocks.append(("success", f"Đã nhận **ảnh #{ctx['image_no']}** ({_html.escape(_short_file(name))})"
                              + (f" — sản phẩm: **{_html.escape(label_name)}**" if label_name
                                 else " — chưa đọc được tên sản phẩm trên nhãn, dùng **tên file** để gọi sản phẩm")
                              + f". Đọc được {len(mentions)} cụm thành phần (độ tin cậy OCR {_fmt_score(ocr.get('avg_confidence'))})."))
    return True


@st.cache_data(ttl=600, show_spinner=False)
def _ollama_model_details(model):
    """(số tham số, mức lượng tử hóa) của model Ollama, vd ("7.6B", "Q4_K_M"); tag "latest" không cho biết kích thước."""
    import json as _json
    import urllib.request
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=3) as resp:
            for m in _json.loads(resp.read()).get("models", []):
                if m.get("name") == model or m.get("model") == model:
                    d = m.get("details") or {}
                    return d.get("parameter_size") or "", d.get("quantization_level") or ""
    except Exception:  # noqa: BLE001 — không lấy được chi tiết thì chỉ ghi tên model
        pass
    return "", ""


def _llm_display_name(model):
    """Tên mô hình để hiển thị: "Gemini (gemini-3.5-flash-lite)" · "Qwen2.5 7.6B (qwen2.5:latest, Q4_K_M)"."""
    model = str(model or "").strip()
    if not model:
        return None
    if model.lower().startswith("gemini"):
        return f"Gemini ({model})"
    size, quant = _ollama_model_details(model)
    family = model.split(":")[0]
    family = family[:1].upper() + family[1:]          # qwen2.5 → Qwen2.5
    extra = ", ".join(x for x in (model, quant) if x)
    return f"{family}{' ' + size if size else ''} ({extra})"


def _run_analysis(question, reused=False):
    persona_raw = m_chat.profile_to_persona(ctx["profile"])
    persona = enrich_persona_with_nhanes(persona_raw, DATA_DIR, biomarkers_cache=background_result("nhanes"))
    ocr = ctx["ocr_result"]
    # Câu nối tiếp ("chất đó…", "nó…", "còn … thì sao") → ghép đối tượng của câu hỏi trước vào câu gửi pipeline
    pipeline_question, followup_terms = m_chat.resolve_followup(question, ctx.get("last_focus"))
    # Liên kết phụ gia chỉ phụ thuộc chữ trên nhãn → tính một lần cho mỗi ảnh, dùng lại cho các câu hỏi sau
    cache = ctx.get("linked_cache")
    cached_links = cache[1] if (cache and cache[0] == ctx.get("image_no")) else None
    m_pipeline._LAST_LLM_MODEL = None   # để không lấy nhầm tên model của lượt trước nếu lượt này không gọi được LLM
    with st.spinner("Đang chuẩn hóa thành phần, truy xuất quy chuẩn và sinh câu trả lời..."):
        grounded = run_grounded_pipeline(
            ctx["mentions"], ocr["avg_confidence"], ctx["product_name"], persona,
            pipeline_question, kb_additives, hazards_list, background_result("fndds"), off_products,
            linked_results=cached_links, label_text=ocr.get("full_text", ""),
        )
    llm_model = m_pipeline.get_last_llm_model()
    if cached_links is None:
        _persona_fields =("constraint_type", "constraint_rule", "constraint_detail",
                           "priority_tier", "priority_text", "is_refined_oil_exempt")
        ctx["linked_cache"] = (ctx.get("image_no"), [
            {k: v for k, v in it.items() if k not in _persona_fields} for it in grounded["linked_results"]])
    # câu nối tiếp hiểu theo đối tượng của câu vừa hỏi (khi câu đó chính là câu nối tiếp thì giữ đối tượng đã ghép)
    ctx["last_question"] = question     # người dùng sửa thông tin nhãn → trả lời lại câu này
    focus = followup_terms or m_chat.focus_from_turn(
        grounded.get("qa"), question, grounded.get("linked_results"), grounded.get("llm_answer") or "")
    if focus:
        ctx["last_focus"] = focus
    # bản OCR gọn (bỏ ảnh) — ảnh có khung OCR lưu một lần theo số ảnh trong ctx["annotated_images"]
    ocr_light = {k: v for k, v in ocr.items() if k != "annotated_image"}
    return {
        "raw_text": ocr["full_text"],
        "mentions": ctx["mentions"],
        "avg_ocr_conf": ocr["avg_confidence"],
        "followup_terms": followup_terms,
        "linked_results": grounded["linked_results"],
        "evaluation": grounded["evaluation"],
        "detected_hazards": grounded["detected_hazards"],
        "matched_fndds": grounded["matched_fndds"],
        "nutri_warnings": grounded["nutri_warnings"],
        "constraint_details": grounded["constraint_details"],
        "off_cross_ref": grounded["off_cross_ref"],
        "llm_answer": grounded["llm_answer"],
        # mô hình ĐÃ VIẾT câu trả lời này (tên model thật, kể cả khi Gemini rơi sang model dự phòng); người dùng có thể
        # đổi mô hình ở các lượt sau nên phải lưu theo từng câu trả lời
        "llm_name": _llm_display_name(llm_model) if grounded["llm_answer"] else None,
        "qa": grounded.get("qa"),
        "passages": grounded.get("retrieved_passages", []),
        # đúng phần thông tin LLM đã đọc — giám khảo faithfulness (v2_fullctx) bắt buộc phải có để chấm
        "llm_context": grounded.get("llm_context") or "",
        "ocr_result": ocr_light,
        "selected_persona": persona,
        "profile_text": m_chat.profile_summary(ctx["profile"]),
        # hồ sơ gốc để lúc hiển thị dựng lại chuỗi theo cách ghi hiện hành (chuỗi lưu sẵn sẽ cũ khi đổi cách ghi)
        "profile": {k: (list(v) if isinstance(v, list) else v) for k, v in ctx["profile"].items()},
        "profile_declared": bool(ctx["profile"].get("declared")),
        "user_query": question,
        "selected_prod_name": ctx["product_name"],
        "image_name": ctx["image_name"],
        "image_no": ctx.get("image_no", 0),
        "image_thumb": ctx.get("image_thumb"),
        "display_name": ctx.get("display_name", ""),
        "name_from_label": bool(ctx.get("name_from_label")),
        "reused_image": reused,
    }


_PROFILE_PROMPT = (
    "Để đánh giá đúng cho bạn, vui lòng cho biết **hồ sơ sức khỏe** của người sẽ dùng sản phẩm — "
    "tuổi, giới tính, bệnh nền, dị ứng, mang thai/cho con bú. Ví dụ: *“Tôi 40 tuổi, nữ, bị tăng huyết áp, dị ứng tôm”*.\n\n"
    "Nếu không có bệnh nền và không dị ứng, hãy trả lời **“không có”** (hoặc **“bỏ qua”**)."
)

_HELP_TEXT = (
    "Mình là **FoodHealthQA** — trợ lý sàng lọc **phụ gia, dị nguyên và dinh dưỡng** từ ảnh nhãn thực phẩm.\n\n"
    "Bạn chỉ cần gõ vào ô bên dưới (có thể gộp trong một tin nhắn hoặc gửi từng phần):\n"
    "1. **Ảnh nhãn** — bấm nút đính kèm trong ô nhập (" + m_chat.IMAGE_FORMAT_HINT + ").\n"
    "2. **Câu hỏi về sản phẩm** — vd *“Sản phẩm này có chứa dị nguyên nào không?”*\n"
    "3. **Hồ sơ sức khỏe** — vd *“Tôi 40 tuổi, bị tăng huyết áp, dị ứng tôm”*.\n\n"
    "Câu hỏi không kèm ảnh mới sẽ được hiểu là hỏi trên **ảnh gửi gần nhất**.\n\n"
    "Lệnh nhanh: *“xóa hồ sơ”*, *“xóa ảnh”*, *“dùng ảnh cũ”*, *“làm mới”*."
)


def _short_file(filename, max_len=40):
    """Tên file hiển thị (giữ đuôi); tên quá dài rút gọn ở giữa."""
    name = str(filename or "")
    return name if len(name) <= max_len else name[: max_len - 15] + "…" + name[-14:]


def _image_label():
    name = ctx.get("display_name")
    return f"ảnh #{ctx.get('image_no', 0)} — {name}" if name else f"ảnh #{ctx.get('image_no', 0)} ({_short_file(ctx.get('image_name', ''))})"


def handle_turn(text, files, use_old_image=False):
    text = (text or "").strip()
    user_msg = {"role": "user", "text": text, "thumbs": []}
    blocks = []          # (loại, nội dung markdown) cho tin nhắn trả lời
    result = None
    choice = False

    parsed = m_chat.parse_message(text, foodon_entities) if text else None
    kind = parsed["kind"] if parsed else "empty"
    if kind == "use_old_image":
        use_old_image = True

    if kind == "reset":
        _start_new_chat()
        return

    images = list(files or [])
    for f in images:
        try:
            user_msg["thumbs"].append(_thumb_bytes(Image.open(io.BytesIO(f.getvalue()))))
        except Exception:
            user_msg["thumbs"].append(None)
            user_msg["text"] = (user_msg["text"] + f"\n\n📎 {f.name}").strip()
    if use_old_image and not text:
        user_msg["text"] = "✅ Dùng ảnh cũ"
    chat.append(user_msg)

    profile_changed = False
    if kind == "clear_profile":
        ctx["profile"] = m_chat.empty_profile()
        blocks.append(("info", "Đã xóa hồ sơ sức khỏe. Trước câu hỏi tiếp theo, hệ thống sẽ đề nghị bạn khai báo lại hồ sơ."))
    elif kind == "skip_profile":
        ctx["profile"], _ = m_chat.merge_profile(m_chat.empty_profile(), {"healthy": True, "no_allergy": True})
        profile_changed = True
        blocks.append(("success", "Đã ghi nhận: **không có bệnh nền, không dị ứng**."))
    elif kind == "clear_image":
        keep = ("profile", "pending_question", "image_count", "annotated_images", "last_focus")
        ctx.update({k: v for k, v in _new_ctx().items() if k not in keep})
        blocks.append(("info", "Đã bỏ ảnh nhãn hiện tại. Hãy đính kèm ảnh mới để tiếp tục."))
    elif kind == "greeting":
        blocks.append(("markdown", "Xin chào 👋 " + _HELP_TEXT))
    elif kind == "thanks":
        blocks.append(("markdown", "Rất vui được giúp bạn! Bạn có thể hỏi tiếp về sản phẩm này hoặc gửi ảnh nhãn khác."))
    elif kind == "help":
        blocks.append(("markdown", _HELP_TEXT))

    # 1. Ảnh đính kèm: ảnh lỗi → báo lỗi; không tự ý trả lời bằng ảnh cũ
    new_image = False
    image_failed = False
    if images:
        if len(images) > 1:
            blocks.append(("warning", f"Bạn gửi {len(images)} ảnh — hệ thống chỉ phân tích **một nhãn mỗi lần**, đang dùng ảnh đầu tiên."))
        first = images[0]
        img, err = m_chat.validate_image(first.getvalue(), first.name)
        if err:
            blocks.append(("error", err))
        else:
            new_image = _load_image_into_ctx(img, first.name, "custom", "", blocks)
        image_failed = not new_image

    # 2. Văn bản: lỗi nhập liệu → báo lỗi, không áp dụng gì từ tin nhắn này
    question = ""
    if parsed and kind in ("message", "invalid"):
        for e in parsed["errors"]:
            blocks.append(("error", e))
        for w in parsed["warnings"]:
            blocks.append(("warning", w))
        if not parsed["errors"]:
            upd = parsed["profile"]["update"]
            if upd:
                before = m_chat.profile_summary(ctx["profile"]) if ctx["profile"].get("declared") else ""
                ctx["profile"], notes = m_chat.merge_profile(ctx["profile"], upd)
                after = m_chat.profile_summary(ctx["profile"])
                profile_changed = True
                for n in notes:
                    blocks.append(("warning", n))
                if notes or not before:
                    blocks.append(("success", "Hồ sơ đang áp dụng: " + after))
                elif before != after:
                    blocks.append(("success", f"Đã cập nhật hồ sơ: ~~{_html.escape(before)}~~ → **{_html.escape(after)}**"))
                else:
                    blocks.append(("info", "Hồ sơ không thay đổi: " + after))
            question = parsed["question"]

    # 2b. Người dùng sửa thông tin nhãn ngay trong chat ("không có E621", "mã là E330 chứ không phải E33",
    #     "thành phần đúng là: …") → áp lên thành phần đã đọc rồi trả lời lại câu hỏi gần nhất. Không hiện danh sách
    #     thành phần, không bắt xác nhận.
    correction = (parsed or {}).get("correction")
    if correction:
        if ctx["ocr_result"] is None:
            blocks.append(("info", "Chưa có ảnh nhãn nào để sửa thông tin. Vui lòng đính kèm ảnh nhãn sản phẩm."))
        else:
            new_mentions, done, missing = m_chat.apply_label_correction(
                ctx["mentions"], correction, parse_ingredients_from_ocr)
            if done:
                ctx["mentions"] = new_mentions
                ctx["linked_cache"] = None          # thành phần đổi → liên kết phụ gia tính lại
                ctx.setdefault("label_corrections", []).append(correction)
                blocks.append(("success", "Đã cập nhật theo thông tin bạn sửa: " + "; ".join(done) + "."))
                if not question:
                    question = ctx.get("last_question", "")
                    if question:
                        blocks.append(("info", f"Trả lời lại câu hỏi *“{_html.escape(question)}”* với thông tin đã sửa."))
                    else:
                        blocks.append(("info", "Bạn muốn hỏi gì về sản phẩm này?"))
            if missing:
                blocks.append(("info", "Không thấy " + ", ".join(f"**{_html.escape(x)}**" for x in missing)
                               + " trong phần thành phần đọc được từ ảnh, nên không có gì để sửa ở mục này."))

    # 3. Quyết định bước tiếp theo
    if use_old_image:
        ctx["awaiting_image_choice"] = False
        if ctx["ocr_result"] is None:
            blocks.append(("error", "Chưa có ảnh nào được gửi trước đó. Vui lòng đính kèm ảnh nhãn sản phẩm."))
        elif not question and not ctx["pending_question"]:
            blocks.append(("info", f"Tiếp tục dùng **{_html.escape(_image_label())}**. Bạn muốn hỏi gì về sản phẩm này?"))
    if not question and ctx["pending_question"] and (new_image or profile_changed or use_old_image):
        question = ctx["pending_question"]
        blocks.append(("info", f"Tiếp tục câu hỏi đang chờ: *“{_html.escape(question)}”*"))
    if question and not image_failed and not new_image and ctx.get("awaiting_image_choice"):
        ctx["awaiting_image_choice"] = False   # hỏi tiếp mà không gửi ảnh mới → hiểu là hỏi trên ảnh cũ
    has_old_image = ctx["ocr_result"] is not None
    has_image = has_old_image and not image_failed
    has_profile = bool(ctx["profile"].get("declared"))
    oos = m_chat.abstention.detect_out_of_scope(question) if question else []
    action = m_chat.next_action(has_image, question, oos, has_profile=has_profile)
    if action in ("need_image", "need_profile", "need_image_profile"):
        ctx["pending_question"] = question
    if action == "run":
        ctx["pending_question"] = ""
        result = _run_analysis(question, reused=not new_image)
    elif action == "out_of_scope_no_image":
        blocks.append(("warning", m_chat.out_of_scope_reply(question)))
    elif action in ("need_image", "need_image_profile") and image_failed and has_old_image:
        # ảnh mới lỗi nhưng đã có ảnh trước đó → hỏi người dùng muốn dùng ảnh cũ hay gửi ảnh khác
        ctx["awaiting_image_choice"] = True
        choice = True
        blocks.append(("info", f"Câu hỏi *“{_html.escape(question)}”* đã được giữ lại. Bạn muốn trả lời trên "
                               f"**{_html.escape(_image_label())}** đã gửi trước đó, hay gửi ảnh khác?"))
    elif action in ("need_image", "need_image_profile") and image_failed:
        blocks.append(("info", "Câu hỏi đã được giữ lại. Vui lòng gửi **ảnh nhãn khác** (" + m_chat.IMAGE_FORMAT_HINT + ")."
                       + (" Đồng thời cho biết **hồ sơ sức khỏe** của bạn." if action == "need_image_profile" else "")))
    elif action == "need_image":
        blocks.append(("info", "Đã nhận câu hỏi. Vui lòng **đính kèm ảnh nhãn sản phẩm** bằng nút đính kèm trong ô nhập ("
                               + m_chat.IMAGE_FORMAT_HINT + ") — hệ thống sẽ trả lời ngay khi có ảnh."))
    elif action in ("need_profile", "need_image_profile"):
        missing_img = "\n\nNgoài ra, hãy **đính kèm ảnh nhãn sản phẩm**." if action == "need_image_profile" else ""
        blocks.append(("info", _PROFILE_PROMPT + missing_img))
    elif (new_image or profile_changed) and not blocks_has_error(blocks):
        if not has_image:
            blocks.append(("info", "Đã ghi nhận. Hãy **đính kèm ảnh nhãn** và đặt câu hỏi về sản phẩm để bắt đầu phân tích."))
        else:
            blocks.append(("info", "Bạn muốn hỏi gì về sản phẩm? Ví dụ: *“Có chứa dị nguyên nào không?”*, "
                                   "*“Phụ gia nào cần lưu ý với tôi?”*, *“Có an toàn cho trẻ 5 tuổi không?”*"
                           + ("" if has_profile else "\n\n" + _PROFILE_PROMPT)))
    elif image_failed and not question and not ctx["pending_question"]:
        if has_old_image:
            blocks.append(("info", f"Ảnh trước đó (**{_html.escape(_image_label())}**) vẫn được giữ. "
                                   "Bạn có thể hỏi tiếp trên ảnh đó hoặc gửi ảnh khác."))
    elif not blocks:
        blocks.append(("info", "Hãy nhập câu hỏi hoặc đính kèm ảnh nhãn để bắt đầu."))

    chat.append({"role": "assistant", "blocks": blocks, "result": result, "choice": choice})


def blocks_has_error(blocks):
    return any(k == "error" for k, _ in blocks)


# ── Hiển thị kết quả phân tích (giữ nguyên nội dung của giao diện cũ) ──
# Ý nghĩa của từng nhãn khi chấm bộ QA (dùng ở phần chi tiết)
QA_LABEL_MEANING = {
    "SAFE": "không có luật nào khớp với phần chữ đọc được và hồ sơ — chưa phải xác nhận an toàn",
    "CAUTION": "có phụ gia cần hạn chế, số dinh dưỡng vượt ngưỡng, nhãn ghi \"có thể chứa\" hoặc nhãn không ghi điều được hỏi",
    "UNSAFE": "có dị nguyên trùng dị ứng đã khai trong thành phần",
    "CRITICAL_ALERT": "có chất được quy chuẩn ghi là chống chỉ định với bệnh đã khai",
    "ABSTAIN": "chưa đủ cơ sở để kết luận hoặc câu hỏi ngoài phạm vi",
}

# Tên tiếng Việt cho nhãn kết luận và trạng thái nội bộ của bộ luật; mã gốc vẫn ghi trong ngoặc để đối chiếu báo cáo.
QA_LABEL_VI = {
    "SAFE": "Không phát hiện cảnh báo",
    "CAUTION": "Thận trọng",
    "UNSAFE": "Không nên dùng",
    "CRITICAL_ALERT": "Cảnh báo nghiêm trọng",
    "ABSTAIN": "Từ chối kết luận",
}
RULE_STATUS_VI = {
    "SCREENED_NO_ALERT": "đã sàng lọc, không có cảnh báo",
    "NOT_DECLARED": "nhãn không ghi điều được hỏi",
    "WARNING": "dị nguyên trùng dị ứng đã khai",
    "CAUTION": "cần thận trọng",
    "CRITICAL_ALERT": "chống chỉ định với bệnh đã khai",
    "ABSTAIN": "chưa đủ cơ sở",
}


# Theo constraint_model: PERMITTED chỉ là "không khớp luật nào" (không phải giấy phép pháp lý); RESTRICTED là luật hạn
# chế theo bệnh nền đã khai (không phải giới hạn liều); PRECAUTIONARY_RISK là cảnh báo "có thể chứa".
CONSTRAINT_TYPE_VI = {
    "PERMITTED": "Không khớp luật hạn chế",
    "RESTRICTED": "Cần hạn chế với bệnh đã khai",
    "PRECAUTIONARY_RISK": "Có thể chứa (nhiễm chéo)",
    "ALLERGEN_RISK": "Trùng dị ứng đã khai",
    "CONTRAINDICATED": "Chống chỉ định với bệnh đã khai",
}


def _code_vi(code, names):
    """'Tên tiếng Việt (MÃ_GỐC)'; mã chưa có tên thì để nguyên."""
    code = str(code or "")
    return f"{names[code]} ({code})" if code in names else code


# Tên tiếng Việt của NHÓM dị nguyên (mã nhóm trong constraint_model.ALLERGEN_KEYWORDS). Chỉ để hiển thị. Không lấy từ
# khóa đầu tiên của nhóm vì sẽ hẹp hoặc sai nghĩa (gluten → "bột mì", nuts → "hạnh nhân", shellfish → "tôm",
# sulfites → "lưu huỳnh").
ALLERGEN_GROUP_VI = {
    "gluten": "ngũ cốc chứa gluten",
    "milk": "sữa",
    "egg": "trứng",
    "soy": "đậu nành",
    "peanut": "đậu phộng",
    "nuts": "hạt cây (hạnh nhân, óc chó, điều…)",
    "shellfish": "giáp xác (tôm, cua…)",
    "fish": "cá",
    "celery": "cần tây",
    "mustard": "mù tạt",
    "sesame": "mè (vừng)",
    "buckwheat": "kiều mạch",
    "oats": "yến mạch",
    "sulfites": "sulfit",
    "lupin": "đậu lupin",
    "molluscs": "nhuyễn thể (ốc, mực, hàu…)",
    "lactose": "lactose",
}


# Thẻ dị nguyên của Open Food Facts (allergens_tags, đã bỏ "en:") → mã nhóm ở trên; thẻ khác (gelatin, banana…) giữ nguyên.
_OFF_TAG_GROUP = {"gluten": "gluten", "milk": "milk", "soybeans": "soy", "crustaceans": "shellfish", "fish": "fish",
                  "sesame-seeds": "sesame", "eggs": "egg", "nuts": "nuts", "peanuts": "peanut",
                  "sulphur-dioxide-and-sulphites": "sulfites", "celery": "celery", "mustard": "mustard",
                  "molluscs": "molluscs", "lupin": "lupin"}
_OFF_NONE_TAGS = {"none", "vi:không", "vi:khong"}


def _off_allergen_vi(tag):
    return _allergen_vi(_OFF_TAG_GROUP[tag.lower()]) if tag.lower() in _OFF_TAG_GROUP else tag


def _allergen_vi(key):
    if key in ALLERGEN_GROUP_VI:
        return ALLERGEN_GROUP_VI[key]
    try:   # nhóm mới chưa có trong bảng: lấy từ khóa tiếng Việt đầu tiên
        from modules.constraint_model import ALLERGEN_KEYWORDS
        words = ALLERGEN_KEYWORDS.get(key) or []
        return next((w for w in words if re.search(r"[à-ỹđ]", w)), words[0] if words else key)
    except Exception:
        return key


def _allergen_excerpt(text, key, width=50):
    """Đoạn nhãn quanh chữ khớp dị nguyên (cụm OCR có thể dính nhiều thành phần, dài cả trăm ký tự)."""
    text = " ".join(str(text or "").split())
    try:
        from modules.constraint_model import ALLERGEN_KEYWORDS
        words = sorted(ALLERGEN_KEYWORDS.get(key) or [key], key=len, reverse=True)
    except Exception:
        words = [key]
    low = text.lower()
    pos = next((m.start() for w in words for m in [re.search(rf"(?<!\w){re.escape(str(w).lower())}(?!\w)", low)] if m), -1)
    if len(text) <= 2 * width or pos < 0:
        return text if len(text) <= 2 * width else text[: 2 * width].rsplit(" ", 1)[0] + "…"
    start = max(0, pos - width)
    end = min(len(text), pos + width)
    if start > 0:
        start = text.find(" ", start) + 1 or start
    if end < len(text):
        end = text.rfind(" ", pos, end) if text.rfind(" ", pos, end) > pos else end
    return ("…" if start > 0 else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def _label_excerpt(text, terms, width=30):
    """Đoạn chữ nhãn quanh chữ khớp đầu tiên trong `terms` (mã INS, tên, từ khóa dị nguyên), khớp nguyên từ,
    không phân biệt hoa thường. Cụm ngắn (≤ 2·width) giữ nguyên; không tìm thấy → phần đầu cụm."""
    text = " ".join(str(text or "").split())
    if len(text) <= 2 * width:
        return text
    low = text.lower()
    pos, hit = -1, ""
    for t in sorted({str(t).strip().lower() for t in terms if t and str(t).strip()}, key=len, reverse=True):
        m = re.search(rf"(?<!\w){re.escape(t)}(?!\w)", low)
        if m and (pos < 0 or m.start() < pos):
            pos, hit = m.start(), t
    if pos < 0:
        return text[: 2 * width].rsplit(" ", 1)[0] + "…"
    start = max(0, pos - width)
    end = min(len(text), pos + len(hit) + width)
    if start > 0:
        start = (text.find(" ", start) + 1) or start
        if start > pos:
            start = pos
    if end < len(text):
        cut = text.rfind(" ", pos + len(hit), end)
        end = cut if cut > pos else end
    return ("…" if start > 0 else "") + text[start:end].strip() + ("…" if end < len(text) else "")


def _current_profile_text(res):
    """Chuỗi hồ sơ theo cách ghi HIỆN HÀNH của chat_intake.profile_summary.

    Lượt mới lưu hồ sơ gốc (res["profile"]) → dựng lại. Lượt lưu trước đó chỉ có chuỗi cũ ("nhóm tuổi: trẻ dưới 6 tuổi;
    dị ứng: Cá; chưa nêu bệnh nền/dị ứng") → đổi về cách ghi mới (bỏ dấu hai chấm, "chưa nêu" chỉ nêu phần còn thiếu, để cuối)."""
    if isinstance(res.get("profile"), dict):
        return m_chat.profile_summary(res["profile"])
    parts = [x.strip() for x in str(res.get("profile_text") or "").split(";") if x.strip()]
    if not res.get("profile_declared") or not parts:
        return "; ".join(parts)
    out, child = [], False
    for x in parts:
        if x.startswith("nhóm tuổi: "):
            child = True
            continue
        if x.startswith("chưa nêu"):
            continue
        x = re.sub(r"^bệnh nền/đối tượng: ", "", x)
        x = re.sub(r"^dị ứng: ", "dị ứng ", x)
        out.append(x[:1].lower() + x[1:] if x[:2] and not x[:2].isupper() else x)
    if child:
        if out and re.search(r"tuổi$", out[0]):
            out[0] += " (trẻ dưới 6 tuổi)"
        else:
            out.insert(0, "trẻ dưới 6 tuổi")
    # chuỗi cũ: bệnh nền luôn có tiền tố "bệnh nền/đối tượng: " (hoặc "không bệnh nền"), dị ứng có "dị ứng: "
    has_cond = any(x.startswith("bệnh nền/đối tượng: ") or x == "không bệnh nền" for x in parts)
    has_allergy = any(x.startswith("dị ứng: ") or x == "không dị ứng" for x in parts)
    missing = ([] if has_cond else ["bệnh nền"]) + ([] if has_allergy else ["dị ứng"])
    if missing:
        out.append("chưa nêu " + " và ".join(missing))
    return "; ".join(out)


def _alert_line(a):
    """Một dòng lý do dưới khung kết luận. Cảnh báo dị nguyên: tên dị nguyên + đoạn nhãn khớp (không chép cả cụm OCR)."""
    key = a.get("allergen_key")
    if key:
        raw = str(a.get("additive", "")).split(":", 1)[-1].strip()
        name = _allergen_vi(key)
        quote = _allergen_excerpt(raw, key)
        if a.get("is_pal") or a.get("regulation") == "FAO_WHO_JEMRA_PART_3":
            why = "nguy cơ nhiễm chéo; người dị ứng nặng cần thận trọng (FAO/WHO JEMRA Part 3)."
        else:
            why = "trùng dị ứng bạn đã khai. Hệ thống chỉ đọc nhãn, không xác nhận lượng hay phản ứng của bạn."
        return f"⚠️ **Dị nguyên: {name}** — nhãn ghi “{quote}”: {why}"
    return f"⚠️ **{a.get('additive', '')}** — {m_evidence._clip(a.get('message', ''), 170)}"


# Mức độ tự tin OCR mà dưới đó UI nhắc người dùng so chữ với ảnh. CHỈ để hiển thị, không đổi kết luận.
# Căn cứ đo (scripts_research/ocr_confidence_correlation.py, 376 ảnh, data/calibration_v1_2): ảnh có điểm < 0,80
# (26 ảnh) sót trung bình 24% từ và 42% mã phụ gia, so với 8–12% từ và 26–28% mã ở nhóm 0,85–0,92.
OCR_LOW_CONFIDENCE = 0.80


def _join_vi(items, limit=3):
    items = list(dict.fromkeys(i for i in items if i))[:limit]
    return ", ".join(items[:-1]) + " và " + items[-1] if len(items) > 1 else (items[0] if items else "")


def _allergy_hits(alert, allergies):
    """Dị ứng đã khai nào khớp với cảnh báo — để gọi tên gọn ("sữa") thay vì cả cụm chữ OCR."""
    if alert.get("allergen_key"):
        return [alert["allergen_key"]]
    try:
        from modules.constraint_model import ALLERGEN_KEYWORDS, contains_label_term
    except Exception:
        return []
    text = f"{alert.get('additive', '')} {alert.get('message', '')}".casefold()
    return [a for a in allergies if any(contains_label_term(text, kw) for kw in ALLERGEN_KEYWORDS.get(a, [a]))]


_NEGATED_ALLERGEN = re.compile(r"\b(không|ko|chẳng)\s+(chứa|chưa|có|sử dụng|dùng)\b|\b(free|không có)\b", re.IGNORECASE)


def _label_allergen_reminder(mentions, allergies):
    """(câu nhắc, tên dị nguyên gọn): dị nguyên có trên nhãn mà hồ sơ CHƯA khai dị ứng (('', '') nếu không có).
    Tên gọn ("cá và mè") dùng thêm trong câu "Tóm lại" để không lệch với mục Lưu ý.

    Bộ luật chỉ cảnh báo dị nguyên trùng dị ứng đã khai → một nhãn có cá, mè vẫn ra "chưa có cảnh báo cho hồ sơ của bạn" khi
    người dùng chưa khai dị ứng. Chỉ để hiển thị, không đổi kết luận. Dò bằng cùng bộ từ khóa của bộ luật
    (constraint_model.ALLERGEN_KEYWORDS, phân biệt dấu); bỏ cụm có câu phủ định ("không chứa cá") vì bộ dò không hiểu
    phủ định. Dị nguyên "có thể chứa" (PAL) ghi riêng."""
    from modules.constraint_model import ALLERGEN_KEYWORDS, contains_label_term
    declared = {str(a).casefold() for a in allergies or []}
    present, maybe = [], []
    for m in mentions or []:
        text = str((m or {}).get("raw_mention") or "")
        if not text or _NEGATED_ALLERGEN.search(text):
            continue
        low = text.casefold()
        for key, words in ALLERGEN_KEYWORDS.items():
            if key in declared:
                continue
            word = next((w for w in words if contains_label_term(low, w)), None)
            if word:   # ghi đúng chữ in trên nhãn ("mè", "bột mì"), không phải tên nhóm
                (maybe if m.get("is_precautionary") else present).append(word)
    present = list(dict.fromkeys(present))
    maybe = [a for a in dict.fromkeys(maybe) if a not in present]
    if not present and not maybe:
        return "", ""
    parts = []
    if present:
        parts.append(f"Nhãn có {_join_vi(present, limit=6)}")
    if maybe:
        parts.append(f"nhãn ghi \"có thể chứa\" {_join_vi(maybe, limit=6)}")
    who = "chưa khai dị ứng" if not declared else "chưa khai dị ứng với các chất này"
    note = (" và ".join(parts) + f" — đây là dị nguyên phổ biến. Hồ sơ {who}; nếu người dùng sản phẩm dị ứng với "
            "chất nào ở trên, hãy khai báo để hệ thống kiểm tra lại.")
    return note, _join_vi(list(dict.fromkeys(present + maybe)), limit=6)


def verdict_view(evaluation, nutri_warnings=None, allergies=None, gap_reasons=None):
    """Kết luận của bộ luật viết sao cho ĐỌC VÀO LÀ HIỂU: (biểu tượng, tên nhãn, ý nghĩa cụ thể, kiểu khung).
    Chỉ đổi chữ hiển thị — trạng thái và nhãn chấm bộ QA giữ nguyên.
    gap_reasons: lý do cụ thể (evidence.insufficiency_reasons) — với kết luận "chưa đủ thông tin" thì nêu lý do thật
    thay cho câu chung chung; việc cần làm để ở câu "Tóm lại" để không lặp."""
    status = str(evaluation.get("status") or "").upper()
    alerts = evaluation.get("alerts") or []
    allergies = [str(a) for a in (allergies or [])]
    if status == "CRITICAL_ALERT":
        what = _join_vi([a.get("additive", "") for a in alerts])
        return ("🔴", "Chống chỉ định với bệnh của bạn",
                f"Nhãn có {what or 'một chất'}, được quy chuẩn ghi là chống chỉ định với bệnh bạn đã khai.", "error")
    if status == "WARNING":
        def _names(group):
            keys = [k for a in group for k in _allergy_hits(a, allergies)] or allergies
            return _join_vi([_allergen_vi(k) for k in keys]) or "dị nguyên"
        age = [a for a in alerts if a.get("label_age_rule")]
        alerts = [a for a in alerts if not a.get("label_age_rule")]
        pal = [a for a in alerts if a.get("regulation") == "FAO_WHO_JEMRA_PART_3" or "PAL" in str(a.get("message", ""))]
        direct = [a for a in alerts if a not in pal]
        if age:
            said = _join_vi([f"\"{a.get('label_excerpt', '')}\"" for a in age])
            also = f" Ngoài ra nhãn có {_names(direct)}, trùng với dị ứng bạn đã khai." if direct else ""
            return ("🟠", "Nhãn ghi không dùng cho độ tuổi của bé",
                    f"Nhãn ghi {said} — bé chưa đủ tuổi dùng theo hướng dẫn của nhà sản xuất.{also}", "error")
        if direct:
            return ("🟠", "Có dị nguyên bạn bị dị ứng",
                    f"Nhãn có {_names(direct)}, trùng với dị ứng bạn đã khai.", "error")
        return ("🟠", "Có thể nhiễm chéo dị nguyên",
                f"Nhãn ghi \"có thể chứa\" {_names(pal)} — trùng với dị ứng bạn đã khai "
                "(không có trong thành phần, nhưng có thể lẫn trong quá trình sản xuất).", "warning")
    if status == "CAUTION":
        infant = [a for a in alerts if a.get("infant_rule")]
        if infant and len(infant) == len(alerts):
            return ("🟡", "Có phụ gia không thuộc danh mục cho trẻ dưới 12 tháng",
                    f"Nhãn có {_join_vi([a.get('additive', '') for a in infant])}, không nằm trong danh mục phụ gia được "
                    "phép cho thực phẩm trẻ đến 12 tháng tuổi (TT 24/2019 Phụ lục 2A; Codex GSFA nhóm 13.1, 13.2).", "warning")
        if alerts:
            return ("🟡", "Nên hạn chế",
                    f"Có {_join_vi([a.get('additive', '') for a in alerts])} cần hạn chế với hồ sơ của bạn.", "warning")
        first = _vn_decimal(str((nutri_warnings or [""])[0]))
        first = first if len(first) <= 160 else first[:157] + "…"
        return ("🟡", "Vượt ngưỡng dinh dưỡng", first or "Số liệu dinh dưỡng trên nhãn vượt ngưỡng khuyến nghị cho hồ sơ của bạn.", "warning")
    if status == "ABSTAIN":
        # Từ chối 2 loại, mỗi loại kèm việc người dùng cần làm
        refer = "Đề nghị trao đổi với bác sĩ, dược sĩ hoặc chuyên gia dinh dưỡng phù hợp."
        needs = [g.get("need", "") for g in (evaluation.get("data_gaps") or []) if g.get("need")]
        ask = ("Đề nghị " + "; ".join(dict.fromkeys(needs)) + "." if needs else
               "Đề nghị chụp lại nhãn rõ hơn (đủ phần thành phần, cảnh báo dị nguyên, bảng dinh dưỡng) "
               "hoặc bổ sung thông tin còn thiếu.")
        types = evaluation.get("abstention_types") or []
        if evaluation.get("scope_issues") and "insufficient_data" in types:
            return ("⚪", "Thiếu thông tin và ngoài phạm vi của hệ thống",
                    f"Câu hỏi cần chuyên gia y tế, và nhãn cũng thiếu dữ liệu. {refer} {ask}", "info")
        if evaluation.get("scope_issues"):
            return ("⚪", "Ngoài phạm vi của hệ thống",
                    f"Hệ thống chỉ sàng lọc nhãn thực phẩm, không thay thế tư vấn y khoa. {refer}", "info")
        if gap_reasons:
            top = list(gap_reasons)[:2]
            more = (f" (còn {len(gap_reasons) - 2} lý do khác ở **Xem chi tiết phân tích**)" if len(gap_reasons) > 2 else "")
            return ("⚪", "Chưa đủ thông tin để kết luận",
                    "Lý do: " + " ".join(top) + more, "info")
        return ("⚪", "Chưa đủ thông tin để kết luận", f"Nhãn hoặc dữ liệu chưa đủ để trả lời câu hỏi này. {ask}", "info")
    gap = m_evidence.condition_gap_groups(evaluation)
    if gap:
        # bệnh nền được khai nhưng KB không có dữ liệu: KHÔNG hiện ô xanh "chưa có cảnh báo cho hồ sơ của bạn" (dễ bị hiểu là an toàn)
        return ("⚠️", "Chưa có thông tin về bệnh bạn đã khai",
                f"Hệ thống chưa có thông tin về việc các phụ gia trên nhãn có ảnh hưởng đến {_join_vi(gap)} hay không. "
                "Không có cảnh báo KHÔNG có nghĩa là bạn dùng được. Hãy hỏi bác sĩ hoặc chuyên gia dinh dưỡng.", "warning")
    return ("🟢", "Chưa có cảnh báo cho hồ sơ của bạn",
            "Trong phần chữ đọc được từ nhãn, không có thành phần nào liên quan đến dị ứng hay bệnh bạn đã khai. "
            "Đây là kết quả sàng lọc, chưa phải xác nhận an toàn.", "success")


def _word_edits(before, after, limit=200):
    """Các chỗ khác nhau theo từ giữa chữ OCR thô và chữ sau hậu xử lý: [(trước, sau)]."""
    import difflib
    a, b = str(before or "").split(), str(after or "").split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            out.append((" ".join(a[i1:i2]), " ".join(b[j1:j2])))
            if len(out) >= limit:
                break
    return out


def _md_to_html(text):
    """Chữ có **đậm** (markdown) → HTML an toàn, để đặt trong thẻ HTML tự dựng."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", _html.escape(str(text or "")))


def _section_title(icon, title):
    st.markdown(f'<div class="fh-sec"><span>{icon}</span><span>{_html.escape(title)}</span></div>', unsafe_allow_html=True)


def render_analysis(res, key, compact=False):
    """compact=True: chỉ hiện sản phẩm, kết luận và câu trả lời (dùng cho các câu trả lời cũ trong lịch sử)."""
    raw_text = res["raw_text"]
    mentions = res["mentions"]
    annotated_img = (ctx.get("annotated_images") or {}).get(res.get("image_no")) or res.get("annotated_img")
    linked_results = res["linked_results"]
    evaluation = res["evaluation"]
    detected_hazards = res["detected_hazards"]
    matched_fndds = res["matched_fndds"]
    nutri_warnings = res["nutri_warnings"]
    constraint_details = res["constraint_details"]
    off_cross_ref = res["off_cross_ref"]
    llm_answer = res["llm_answer"]
    qa_info = res.get("qa")
    ocr_result = res["ocr_result"]

    passages = res.get("passages") or []
    selected_persona = res.get("selected_persona") or {}
    # Dị ứng người dùng nêu ngay trong câu hỏi ("bé dị ứng cá…") — bộ luật đã cộng vào hồ sơ khi kết luận
    # (pipeline.evaluate_safety_and_guardrail); phần hiển thị phải dùng cùng danh sách để không ghi "chưa khai dị ứng".
    _profile_text = _current_profile_text(res)
    _q_allergies =[a for a in m_pipeline._question_allergies(res.get("user_query") or "")
                    if a not in (selected_persona.get("allergies") or [])]
    if _q_allergies:
        selected_persona = {**selected_persona,
                            "allergies": list(selected_persona.get("allergies") or []) + _q_allergies}
        _q_names = ", ".join(_allergen_vi(a) for a in _q_allergies)
        # ghi như hồ sơ đã khai (chat_intake.profile_summary: "1 tuổi; dị ứng cá; chưa nêu bệnh nền"), không chú thích
        # nguồn; phần đã nêu đứng trước phần "chưa nêu"
        _parts = [x for x in _profile_text.split("; ") if x] if res.get("profile_declared") else ["chưa nêu bệnh nền"]
        _i = next((i for i, x in enumerate(_parts) if x.startswith("dị ứng ")), None)
        if _i is not None:
            _parts[_i] += ", " + _q_names
        else:
            _parts = [x.replace("chưa nêu bệnh nền và dị ứng", "chưa nêu bệnh nền") for x in _parts
                      if x not in ("không dị ứng", "chưa nêu dị ứng")]
            _j = next((i for i, x in enumerate(_parts) if x.startswith("chưa nêu")), len(_parts))
            _parts.insert(_j, f"dị ứng {_q_names}")
        _profile_text = "; ".join(_parts)
    focus = focus_terms(qa_info, evaluation)
    regs = evaluation.get("regulatory") or []
    rel_regs = [r for r in regs if focus["codes"] and _matches_focus(r.get("additive", ""), focus)]
    rel_hazards = [
        h for h in (detected_hazards or [])
        if (focus["codes"] or focus["allergen_words"])
        and _matches_focus(f"{h.get('title', '')} {h.get('hazard', '')}", focus)
    ]
    linked_ins = [
        (it.get("matched_entity") or {}).get("ins_code", "")
        for it in linked_results if it.get("matched_entity")
    ]
    cited = m_evidence.build_cited_answer(llm_answer, passages, linked_ins) if llm_answer else None
    domain_code, domain_vi = m_evidence.classify_domain(qa_info, evaluation, selected_persona)
    gap_items = m_evidence.insufficiency_items(evaluation, ocr_result, linked_results, passages, qa_info)
    gap_reasons = [it["reason"] for it in gap_items]

    _thumb = res.get("image_thumb")
    _img_html = (f'<img src="data:image/jpeg;base64,{base64.b64encode(_thumb).decode("ascii")}" alt="Ảnh nhãn"/>'
                 if _thumb else "")
    _reuse = (' · ↩️ dùng ảnh đã gửi trước đó' if res.get("reused_image") else "")
    _profile = _profile_text
    # một dòng ngữ cảnh (không lặp lại câu hỏi người dùng vừa gõ)
    st.markdown(
        f'<div class="fh-prod">{_img_html}<div class="t">📦 <b>{_html.escape(res.get("display_name") or "sản phẩm trong ảnh này")}</b>'
        f'<small>👤 {_html.escape(_profile or "chưa khai báo hồ sơ")}{_reuse}</small></div></div>',
        unsafe_allow_html=True,
    )
    if res.get("followup_terms"):
        st.caption("🔗 Hiểu là hỏi tiếp về: **" + ", ".join(res["followup_terms"]) + "**")

    # ── PHẦN GỌN (luôn hiện), theo đúng 3 mục: [NHẬN DIỆN TỪ ẢNH] · [NỘI DUNG TRẢ LỜI] · [NGUỒN ĐỐI CHIẾU] ──
    # Các dòng lưu ý/cảnh báo phụ gom vào khung "Lưu ý" ở cuối khung trả lời (trước "Tóm lại"); kết luận chính ở đầu.
    _rec_rows = m_evidence.build_recognition_summary(linked_results)
    _section_title("🔎", "[NHẬN DIỆN TỪ ẢNH]")
    st.markdown(m_evidence.recognition_headline(
        mentions, _rec_rows, res.get("display_name") if res.get("name_from_label") else ""))
    render_recognition_summary(_rec_rows, key, compact)

    _section_title("💬", "[NỘI DUNG TRẢ LỜI]")
    _abstain = str(evaluation.get("status") or "").upper() == "ABSTAIN"
    _icon, _name, _meaning, _box = verdict_view(evaluation, nutri_warnings, (selected_persona or {}).get("allergies"),
                                                gap_reasons=gap_reasons if _abstain else None)
    _rule_label = evaluation.get("safety_label") or m_pipeline.guardrail_status_to_safety_label(evaluation.get("status"))
    _llm_label = m_pipeline.extract_safety_label(llm_answer, default="") if llm_answer else ""
    st.markdown(
        f'<div class="fh-verdict {_box}"><div class="ic">{_icon}</div><div>'
        f'<div class="tt">{_md_to_html(_name)}</div><div class="mm">{_md_to_html(_meaning)}</div></div></div>',
        unsafe_allow_html=True)
    alerts = evaluation.get("alerts") or []
    rel_alerts = [a for a in alerts if not focus["from_question"] or _matches_focus(a.get("additive", ""), focus)]
    if rel_alerts:  # lý do chính của kết luận: tối đa 3 cảnh báo, đủ danh sách ở tab "Lý do kết luận"
        _top = rel_alerts[:3]
        _more = len(rel_alerts) - len(_top)
        # Dòng bắt đầu bằng ⚠️ nên không thêm chấm đầu dòng; dòng dài xuống hàng thụt vào sau biểu tượng.
        st.markdown(
            '<div class="fh-reasons">'
            + "".join(f"<div>{_md_to_html(_alert_line(a))}</div>" for a in _top)
            + (f'<div class="more">… và {_more} cảnh báo khác (xem tab Lý do kết luận)</div>' if _more > 0 else "")
            + "</div>", unsafe_allow_html=True)
    _notes = []  # (nổi bật?, nội dung) — hiện ở khung Lưu ý trong khung trả lời, trước "Tóm lại"
    for _pn in sorted(evaluation.get("population_notes") or [], key=lambda n: n.get("code") != "CONDITION_NO_ADDITIVE_EVIDENCE"):
        _notes.append((_pn.get("code") == "CONDITION_NO_ADDITIVE_EVIDENCE", _pn["text"]))
    # Kết luận "chưa đủ thông tin" đã nêu lý do ở khung kết luận → không lặp ở Lưu ý. Lý do "không nhận diện được phụ
    # gia" đã có trong câu "Tóm lại" (evidence.build_bottom_line) → bỏ khỏi Lưu ý, chỉ giữ các lý do khác.
    # Mục đã nói ở chỗ khác thì không nhắc lại (cả ở Lưu ý lẫn tab "Lý do kết luận"):
    #  - "chưa đủ thông tin": lý do đã ở khung kết luận;  - "không nhận diện được phụ gia": đã ở câu "Tóm lại".
    _gap_rest = [it for it in gap_items if _abstain or it["kind"] != "no_additive"]
    if _gap_rest and not _abstain:
        more = f" (và {len(_gap_rest) - 1} lý do khác — xem chi tiết)" if len(_gap_rest) > 1 else ""
        _notes.append((False, f"Chưa đủ bằng chứng để kết luận chắc chắn: {_gap_rest[0]['reason']}{more}"))
    # Dị nguyên có trên nhãn mà hồ sơ chưa khai dị ứng: bộ luật chỉ cảnh báo dị nguyên TRÙNG dị ứng đã khai, nên
    # nhắc riêng (chỉ hiển thị, không đổi kết luận). Dò bằng cùng bộ từ khóa của bộ luật.
    _al_note, _al_names = _label_allergen_reminder(mentions, (selected_persona or {}).get("allergies") or [])
    if _al_note:
        _notes.insert(0, (False, _al_note))   # chữ thường: chỉ là nhắc, không phải cảnh báo của bộ luật
    with st.container(border=True):
        if cited:
            render_cited_answer(cited)
        elif evaluation.get("answer_refusal"):
            # câu trả lời của mô hình không bám nguồn → không hiển thị (xem pipeline.check_answer_sources)
            st.caption("Chưa có phần giải thích chi tiết cho câu hỏi này. Xem kết luận ở trên và mục Lưu ý bên dưới.")
            _notes.append((True, "Chưa hiển thị phần giải thích chi tiết vì "
                           f"{m_evidence.friendly_refusal_reason(evaluation['answer_refusal'])}. "
                           "Bạn hãy xem kết luận ở trên, hoặc hỏi cụ thể hơn về một phụ gia hay một loại dị ứng."))
        else:
            if not llm_answer:
                _notes.append((False, "Chưa gọi được mô hình ngôn ngữ — đang hiển thị kết luận từ luật và dữ liệu có sẵn."))
            st.write(evaluation.get("advice", evaluation.get("message", "")))
        # câu "Tóm lại" cuối khung: với ai · thấy gì · nên làm gì (dựng từ kết quả bộ luật, không do mô hình viết)
        # Lưu ý nằm TRONG khung câu trả lời (trước "Tóm lại"): trước đây đặt sau [NGUỒN ĐỐI CHIẾU], ở cuối tin nhắn,
        # nên khi hỏi câu tiếp, khung này nằm sát câu hỏi mới và dễ bị hiểu là lưu ý của câu sau.
        if _notes:
            st.markdown(
                # ℹ️ (không phải ⚠️): ⚠️ dành cho lý do kết luận ngay dưới khung kết luận, tránh hai chỗ cùng dấu cảnh báo
                '<div class="fh-notes"><div class="h">ℹ️ Lưu ý cho câu trả lời này</div><ul>'
                + "".join(f"<li>{'<b>' if strong else ''}{_html.escape(text)}{'</b>' if strong else ''}</li>"
                          for strong, text in _notes)
                + "</ul></div>", unsafe_allow_html=True)
        _allergies = [str(a) for a in (selected_persona or {}).get("allergies") or []]
        _bottom = m_evidence.build_bottom_line(
            evaluation, _rec_rows, _profile_text, bool(res.get("profile_declared")) or bool(_q_allergies),
            allergen_names=lambda group: _join_vi([
                _allergen_vi(k) for a in group for k in (_allergy_hits(a, _allergies) or [])]),
            # gợi ý của lý do chính, ưu tiên gợi ý CÓ việc để làm (bỏ "Không cần chụp lại…", "Điểm thấp do…")
            gap_advice=next((it["advice"] for it in gap_items if it["advice"]
                             and not it["advice"].startswith(("Không cần", "Điểm thấp", "Có thể do ảnh"))),
                            next((it["advice"] for it in gap_items if it["advice"]), "")) if _abstain else "",
            label_allergens=_al_names)
        # trung tính, không khung: màu mức độ chỉ ở khung kết luận đầu, tránh hai khung xanh kẹp mục "Lưu ý" (dễ hiểu là an toàn)
        st.markdown(f'<div class="fh-bottomline"><b>👉 Tóm lại:</b> {_md_to_html(_bottom)}</div>',
                    unsafe_allow_html=True)

    _section_title("📚", "[NGUỒN ĐỐI CHIẾU]")
    _refs = m_evidence.reference_lines(cited["sources"] if cited else [], _rec_rows)
    if _refs:
        st.markdown("\n".join(
            f"- {'[' + str(r['n']) + '] ' if r['n'] else ''}{r['title']}" + (f" — {r['where']}" if r["where"] else "")
            for r in _refs))
    else:
        st.caption("Không có nguồn tra cứu nào cho kết luận này (hệ thống chỉ dựa vào luật nội bộ); không có nguồn để đối chiếu.")
    if cited and cited["sources"]:
        # nhãn expander là markdown, không phải HTML → không mã hóa HTML (trước đây hiện "&#x27;")
        _short = " · ".join(f"[{s['n']}] {s['title'][:48] + ('…' if len(s['title']) > 48 else '')}"
                            for s in cited["sources"])
        with st.expander(f"📜 Mở nguồn: {_short}", expanded=False, key=f"fh_exp_src_{key}", on_change="rerun"):
            render_source_list(cited["sources"], key)

    if compact:
        return

    # ── PHẦN CHI TIẾT (bấm "Xem chi tiết phân tích") ──
    # Sắp theo câu hỏi người dùng: vì sao kết luận vậy → máy đọc nhãn có đúng không → dựa vào quy chuẩn/bằng chứng nào
    # → (cuối) thông số kỹ thuật cho người nghiên cứu. Tab trống thì không hiện.
    efsa_list = evaluation.get("efsa_warnings") or []
    other_regs = [r for r in regs if r not in rel_regs]
    other_hazards = [h for h in (detected_hazards or []) if h not in rel_hazards]
    has_kb = bool(qa_info or regs or efsa_list or passages)
    # 📋 cho tab (⚠️ đã dùng cho mục cảnh báo bên trong tab, tránh hai dấu cảnh báo chồng nhau)
    _tab_spec = [("why", "📋 Lý do kết luận"), ("label", "🏷️ Nhãn đã đọc")]
    if has_kb:
        _tab_spec.append(("kb", "📚 Quy chuẩn & bằng chứng"))
    _tab_spec.append(("tech", "🔬 Kỹ thuật"))
    _tabs = dict(zip([k for k, _ in _tab_spec], st.tabs([t for _, t in _tab_spec])))

    with _tabs["why"]:
        st.caption(f"❓ Câu hỏi: {res.get('user_query', '')}  ·  ảnh #{res.get('image_no', '?')} "
                   f"({_short_file(res.get('image_name', ''))})")
        _sp = evaluation.get("s_perception")
        if isinstance(_sp, (int, float)) and _sp < OCR_LOW_CONFIDENCE:
            st.info(f"Máy đọc chữ không tự tin ({_fmt_score(_sp)}), dễ sót chữ. Hãy đối chiếu ở tab **Nhãn đã đọc**.")
        _shown_any = False

        _inf = evaluation.get("infant_check")
        if _inf:
            _shown_any = True
            with st.expander(f"👶 Đối chiếu danh mục phụ gia cho trẻ dưới 12 tháng ({_inf.get('checked', 0)} phụ gia)",
                             expanded=bool(_inf.get("alerts"))):
                for a in _inf.get("alerts", []):
                    st.markdown(f"- ❌ **{a['additive']}** — không có trong danh mục TT 24/2019 và Codex cho nhóm 13.1, 13.2")
                for p in _inf.get("permitted", []):
                    locs = "; ".join(x["locator"] + f" (tối đa {x['max_level']})" for x in (p["vn"] or p["codex"])[:2])
                    st.markdown(f"- ✅ **{p['additive']}** — {locs}")
                for a in _inf.get("label_age", []):
                    st.markdown(f"- ⛔ Nhãn ghi **\"{a['label_excerpt']}\"** (từ {a['min_age_months']} tháng) — "
                                "Codex CXS 74-1981 mục 8.6.4: nhãn phải ghi tuổi bắt đầu dùng")
                if _inf.get("nutrients"):
                    st.markdown("- ℹ️ Nguồn khoáng/vitamin, không xét như phụ gia (QCVN 11-1:2012/BYT mục 1.3.4; "
                                "Codex CXS 72-1981 mục A3.4): "
                                + ", ".join(n["additive"] for n in _inf["nutrients"]))
                if not _inf.get("checked"):
                    st.caption("Nhãn không có phụ gia mang mã INS để đối chiếu.")

        if focus["labels"]:
            from modules.constraint_model import ALLERGEN_KEYWORDS as _AK
            st.caption("🎯 Đối tượng được hỏi: " + ", ".join(dict.fromkeys(
                _allergen_vi(x) if x in _AK else x for x in focus["labels"])))   # "fish" → "cá"

        if rel_alerts:
            _shown_any = True
            st.markdown("##### ⚠️ Cảnh báo theo hồ sơ và câu hỏi của bạn")
            for alert in rel_alerts:
                if alert.get("allergen_key"):   # dị nguyên: tên + đoạn nhãn khớp, không chép cả cụm OCR dài
                    # mức ưu tiên JEMRA 2021 viết thành câu có nghĩa (trước: "(Dị nguyên ưu tiên toàn cầu (FAO/WHO JEMRA 2021).)")
                    _nm = _allergen_vi(alert["allergen_key"])
                    _nm = _nm[:1].upper() + _nm[1:]
                    _tier = {
                        "GLOBAL_PRIORITY": f" {_nm} nằm trong danh sách dị nguyên ưu tiên toàn cầu của FAO/WHO (2021), "
                                           "xếp theo mức phổ biến và độ nặng của phản ứng dị ứng.",
                        "REGIONAL_PRIORITY": f" {_nm} được FAO/WHO (2021) xếp là dị nguyên ưu tiên theo khu vực/quốc gia, "
                                             "không thuộc danh sách toàn cầu.",
                    }.get(alert.get("priority_tier"), "")
                    st.warning(_alert_line(alert).removeprefix("⚠️ ") + _tier)
                else:
                    st.warning(f"**{alert['additive']}:** {alert['message']}")

        # Chỉ hiện số liệu dinh dưỡng của CHÍNH sản phẩm (bảng dinh dưỡng đọc từ nhãn / người dùng nêu). Số "ước tính"
        # (món tương tự trong USDA FNDDS / Bảng TPTP VN) do khớp từ khóa với tên sản phẩm, đo trên bộ 750 câu thì phần lớn
        # khớp sai (ChocoPie → "Milk, NFS", trà bí đao → "Steak", dầu mè → "Mozzarella … with oil") → không hiển thị, kể cả
        # các cảnh báo/bảng ngưỡng dựng từ số ước tính đó. Kết luận an toàn vốn không dùng số ước tính.
        _nutri_is_estimate = bool(matched_fndds) and matched_fndds.get("is_estimate", True)
        if not _nutri_is_estimate and (constraint_details or nutri_warnings or matched_fndds):
            _shown_any = True
            st.markdown("##### 🥗 Dinh dưỡng định lượng & bệnh lý")
            st.caption("Số liệu từ bảng dinh dưỡng trên nhãn của chính sản phẩm.")
            for nw in (nutri_warnings or []):
                st.warning(f"⚠️ {_vn_decimal(nw)}")
            if constraint_details:
                show_table([
                    {
                        "Bệnh lý": cd["condition"], "Chỉ số": cd["nutrient"],
                        "Giá trị": f"{cd['value']:.1f}".replace(".", ",") + f" {cd['unit']}",
                        "Ngưỡng trên": (f"{cd['upper_bound']:.1f}".replace(".", ",") + f" {cd['unit']}")
                                       if cd.get("upper_bound") else "—",
                        "Trong ngưỡng": "✓" if cd["I_g"] else "✗",
                    } for cd in constraint_details
                ])

        # Sự cố thu hồi của SẢN PHẨM KHÁC: đã chuyển sang tab "Kỹ thuật" (không phải lý do của kết luận, xem ở đó).

        if _gap_rest:
            # mỗi lý do kèm việc nên làm ĐÚNG với nguyên nhân đó (trước đây một câu gợi ý chung "chụp lại ảnh" cho mọi
            # trường hợp, kể cả khi ảnh rõ và lỗi nằm ở khâu tách/liên kết sau OCR)
            _shown_any = True
            st.warning(
                ("⚠️ **Vì sao chưa kết luận được** — từng lý do và việc nên làm:\n\n" if _abstain
                 else "⚠️ **Kết quả chưa chắc chắn** — từng lý do và việc nên làm:\n\n")
                + "\n".join(f"- {it['reason']}" + (f"  \n  ↳ *{it['advice']}*" if it["advice"] else "")
                            for it in _gap_rest))
        if not _shown_any:
            st.caption("Không có cảnh báo hay lưu ý nào khớp với hồ sơ và câu hỏi này.")

    with _tabs["label"]:
        # Điểm OCR: nói đúng nó là gì (VietOCR tự chấm), chỉ nhắc so với ảnh khi dưới OCR_LOW_CONFIDENCE (mức có căn cứ
        # đo). Ngưỡng CONFIDENCE_ABSTAIN_THRESHOLD áp cho ĐIỂM TỔNG, không cho riêng điểm OCR.
        _sp_val = evaluation.get("s_perception")
        _st_val = evaluation.get("s_total")
        _thr = m_pipeline.CONFIDENCE_ABSTAIN_THRESHOLD
        _n_lines = len((ocr_result or {}).get("lines") or [])
        # Ba ô = đủ công thức S_total = 0,5·đọc chữ + 0,5·phụ gia tra được; dòng nhỏ trong ô = delta không mũi tên.
        _m1, _m3, _m2 = st.columns(3)
        _ocr_help = ("Máy tự chấm mức chắc chắn (0–1) với chữ nó đọc được. Đây không phải tỉ lệ đọc đúng: máy có thể "
                     f"đọc sai mà vẫn tự tin. Dưới {OCR_LOW_CONFIDENCE:g} thì máy thường bỏ sót nhiều chữ hơn.")
        if isinstance(_sp_val, (int, float)):
            _low = _sp_val < OCR_LOW_CONFIDENCE
            _m1.metric("Máy đọc chữ tự tin", _fmt_score(_sp_val),
                       delta=("Thấp, dễ sót chữ — hãy so với ảnh" if _low
                              else (f"Trung bình {_n_lines} vùng chữ" if _n_lines else None)),
                       delta_color="orange" if _low else "gray", delta_arrow="off", help=_ocr_help)
        else:
            _m1.metric("Máy đọc chữ tự tin", "Không có", help=_ocr_help)
        _sr_val = evaluation.get("s_retrieval")
        _sr_basis = str(evaluation.get("s_retrieval_basis") or "")
        _sr_frac = _sr_basis.split(" ", 1)[0] if _sr_basis[:1].isdigit() else ""
        _m3.metric("Phụ gia tra được", _fmt_score(_sr_val),
                   delta=(f"{_sr_frac} phụ gia có trong cơ sở tri thức" if _sr_frac
                          else ("Không đọc thấy phụ gia" if _sr_val is None else None)),
                   delta_color="gray", delta_arrow="off",
                   help="Tỉ lệ phụ gia đọc được trên nhãn mà hệ thống tìm thấy trong cơ sở tri thức. Không đọc thấy "
                        "phụ gia nào thì không áp dụng, và điểm tổng chỉ lấy độ tự tin đọc chữ.")
        _st_help = ("Trung bình của độ tự tin đọc chữ và tỉ lệ phụ gia tìm được trong cơ sở tri thức (không đọc thấy "
                    "phụ gia nào thì chỉ lấy độ tự tin đọc chữ). Nếu điểm dưới ngưỡng và nhãn không có cảnh báo nào, "
                    "hệ thống từ chối kết luận. Đây không phải xác suất trả lời đúng.")
        if isinstance(_st_val, (int, float)):
            _ok = _st_val >= _thr
            _m2.metric("Điểm tin cậy tổng", _fmt_score(_st_val),
                       delta=f"{'Trên' if _ok else 'Dưới'} ngưỡng từ chối {_fmt_score(_thr)}",
                       delta_color="green" if _ok else "red", delta_arrow="off", help=_st_help)
        else:
            _m2.metric("Điểm tin cậy tổng", "Không có", help=_st_help)
        st.markdown("##### 📸 Vùng chữ OCR nhận diện trên bao bì")
        if annotated_img is not None:
            _show_inline_image(annotated_img, "Khung xanh là vùng chữ OCR nhận diện được")
        else:
            st.caption("Không có ảnh khung OCR cho câu trả lời này (cuộc trò chuyện được lưu trước khi lịch sử "
                       "lưu kèm ảnh khung OCR).")

        # Một mục "chữ đọc từ nhãn", 3 tab: bản đã dùng để phân tích · bản OCR thô · bảng các chỗ đã sửa (thô → sau sửa).
        # Trước đây bản thô và danh sách sửa (gạch ngang, gạch đầu dòng) nằm lẫn trong một expander dưới bản đã sửa.
        st.markdown("##### 📝 Chữ đọc từ nhãn")
        ocr_raw = ocr_result.get("raw_text_before_norm", "")
        text_edits = _word_edits(ocr_raw, raw_text) if ocr_raw else []
        phrase_edits = list(dict.fromkeys(
            (o, n) for m in mentions for o, n in (m.get("ocr_corrections") or [])))
        _edit_rows = (
            [{"Chữ OCR thô": o, "Sau khi sửa": n, "Bước sửa": "Chính tả theo cụm (danh mục tên thành phần)"}
             for o, n in phrase_edits]
            + [{"Chữ OCR thô": o or "∅", "Sau khi sửa": n or "∅ (đã bỏ)",
                "Bước sửa": "Hậu xử lý chung (mã INS/E, tách từ dính, ký tự rác)"} for o, n in text_edits])
        _t_final, _t_raw, _t_edits = st.tabs([
            "Đã dùng để phân tích", "Chữ OCR thô (chưa sửa)", f"Các chỗ đã sửa ({len(_edit_rows)})"])
        with _t_final:
            st.caption("Chữ sau hậu xử lý — đây là đầu vào của bước tách thành phần và bộ luật.")
            st.text_area("Chữ đã dùng để phân tích", raw_text, height=140, disabled=True,
                         key=f"ocr_final_text_{key}", label_visibility="collapsed")
        with _t_raw:
            if ocr_raw:
                st.caption("Chữ đúng như bộ nhận dạng (VietOCR) đọc ra, ghép theo thứ tự khung chữ, chưa sửa gì.")
                st.text_area("Chữ OCR thô", ocr_raw, height=140, disabled=True, key=f"ocr_raw_{key}",
                             label_visibility="collapsed")
            else:
                st.caption("Không có chữ OCR thô cho ảnh này.")
        with _t_edits:
            if _edit_rows:
                show_table(_edit_rows)
            else:
                st.caption("Hậu xử lý không sửa chỗ nào.")

        st.markdown("##### 🧬 Thành phần đã nhận diện (tên trên nhãn ➔ INS / FoodOn)")
        norm_rows = build_normalization_rows(linked_results)
        if norm_rows:
            show_table(norm_rows)
        else:
            st.info("Chưa nhận diện được phụ gia/dị nguyên nào để chuẩn hóa.")

    if "kb" in _tabs:
        with _tabs["kb"]:
            render_qa_trace(qa_info, evaluation.get("alerts") or [])

            if rel_regs:
                st.markdown("##### 📐 Quy chuẩn & ngưỡng an toàn của phụ gia được hỏi")
                show_table(regulatory_table_rows(rel_regs))

            if other_regs:
                with st.expander(f"📑 Quy chuẩn của các phụ gia còn lại trên nhãn ({len(other_regs)} chất)", expanded=False):
                    show_table(regulatory_table_rows(other_regs))

            _efsa_shown = [ew for ew in efsa_list
                           if not (focus["from_question"] and not _matches_focus(ew.get("substance", ""), focus))]
            if _efsa_shown:
                st.markdown("##### 🏛️ Đánh giá khoa học chuyên sâu EFSA")
                for ew in _efsa_shown:
                    with st.expander(f"📋 EFSA: {ew['substance']} ({ew['year']})"):
                        st.markdown(f"**Phát hiện chính:** {ew['key_finding']}")
                        st.caption(f"Tài liệu: {ew['reference']}")

            if passages:
                # CHỈ sắp xếp lại để đọc: mọi đoạn ở đây đều đã được gửi cho mô hình, nên vẫn hiện đủ cả.
                _direct, _other = _split_passages_by_question(passages, qa_info)
                _head = f"📑 Đoạn trích bằng chứng đã gửi cho mô hình ({len(passages)} đoạn"
                _head += f", {len(_direct)} liên quan trực tiếp đến câu hỏi)" if _direct else ")"
                with st.expander(_head, expanded=False):
                    if _direct:
                        st.markdown("**Liên quan trực tiếp đến câu hỏi**")
                        for p in _direct:
                            st.caption(_passage_line(p))
                        if _other:
                            _items = "".join(f"<p>{_passage_line(p, html=True)}</p>" for p in _other)
                            st.markdown(
                                f'<details class="fh-more-pass"><summary>Đoạn khác cũng được gửi cho mô hình '
                                f'({len(_other)})</summary>{_items}</details>', unsafe_allow_html=True)
                    else:
                        for p in passages:
                            st.caption(_passage_line(p))

    with _tabs["tech"]:
        st.caption("Dành cho người nghiên cứu / kiểm tra hệ thống.")
        st.markdown(f"**Engine OCR:** `{ocr_result.get('engine_name', 'Mặc định')}`")
        if evaluation.get("answer_refusal"):
            st.caption(f"Lý do kỹ thuật khi từ chối giải thích: {evaluation['answer_refusal']}")
        # Một nhãn kết luận; chỉ ghi thêm khi mô hình ngôn ngữ / trạng thái nội bộ KHÁC nhãn đó (trước đây luôn in cả ba,
        # nên "ABSTAIN … ABSTAIN … ABSTAIN" lặp lại).
        _status = str(evaluation.get("status") or "")
        # Chỉ tên mô hình ("Gemini", "Qwen2.5"), bỏ phần phiên bản trong ngoặc cho gọn.
        _llm_name = re.sub(r"\s*\(.*\)\s*$", "", str(res.get("llm_name") or "")).strip() or "mô hình ngôn ngữ"
        _label_line = (f"Kết luận của hệ thống: **{_code_vi(_rule_label, QA_LABEL_VI)}** — "
                       f"{QA_LABEL_MEANING.get(_rule_label, '')}")
        if _llm_label and _llm_label != _rule_label:
            _label_line += (f" · ⚠️ Nhãn của {_llm_name}: **{_code_vi(_llm_label, QA_LABEL_VI)}**, khác kết luận của "
                            "hệ thống — hệ thống dùng kết luận của bộ luật")
        elif _llm_label:
            _label_line += f" · Nhãn của {_llm_name}: trùng kết luận"
        if _status and _status != _rule_label:
            _label_line += f" · Trạng thái chi tiết của bộ luật: {_code_vi(_status, RULE_STATUS_VI)}"
        st.caption(_label_line)
        st.markdown(
            f'<span class="fh-chip2">🏷️ Lĩnh vực: {_html.escape(domain_vi)}</span> '
            f'<span class="fh-chip2 gray">{_html.escape(domain_code)}</span>',
            unsafe_allow_html=True,
        )

        # Ba điểm (đọc chữ, phụ gia tra được, điểm tổng) chỉ hiện ở tab "Nhãn đã đọc" — không lặp ở đây.

        with st.expander("📄 Từng dòng OCR kèm độ tin cậy nhận diện", expanded=False):
            for idx, line in enumerate(ocr_result.get("lines", []), 1):
                _cf = line.get("confidence")
                _cf = _fmt_score(_cf) if isinstance(_cf, (int, float)) else (_cf or "—")
                st.markdown(f"- `[{idx:02d}]` (độ tin cậy **{_cf}**): {line['text']}")

        if linked_results:
            _n_foodon = len(foodon_entities) if foodon_entities is not None else 0
            st.markdown("##### 🌐 Bảng liên kết thực thể đầy đủ"
                        + (f" (FoodOn {_n_foodon:,} nút)".replace(",", ".") if _n_foodon else ""))
            full_rows = []
            # Mỗi dòng là một CỤM pipeline đã xử lý (cụm chứa nhiều mã → mỗi mã một dòng, xem pipeline.link_all_mentions).
            # Cụm không liên kết được: ghi đúng là "chưa liên kết" — trước đây ghi "Không rõ / Nông sản", "Thành phần tự
            # nhiên" và mã giả FOODON:00000000, vd câu "Không sử dụng chất bảo quản" bị gọi là thành phần tự nhiên.
            _cat_vi = {"preservative": "chất bảo quản", "color": "phẩm màu", "sweetener": "chất tạo ngọt",
                       "acidity_regulator": "chất điều chỉnh độ acid", "antioxidant": "chất chống oxy hóa",
                       "emulsifier": "chất nhũ hóa", "raising_agent": "chất tạo xốp", "thickener": "chất làm dày",
                       "stabilizer": "chất ổn định", "flavor_enhancer": "chất điều vị", "flavouring": "hương liệu",
                       "allergen": "dị nguyên", "pal_allergen": "dị nguyên (có thể chứa)", "additive": "phụ gia"}
            from modules.constraint_model import ALLERGEN_KEYWORDS as _AK, contains_label_term as _has_term

            # Từ khóa dị nguyên: cùng bộ của bộ luật (constraint_model), dò phân biệt dấu — "ca"/"me" (OCR mất dấu)
            # KHÔNG khớp "cá"/"mè". Chỉ để HIỂN THỊ chất nào nằm trong cụm.
            # CHỈ đổi cách hiển thị (dữ liệu liên kết, điểm và kết luận giữ nguyên):
            #  - cột chữ trên nhãn chỉ trích đoạn quanh chữ đã khớp (cụm OCR có thể dài cả trăm ký tự, đủ cụm xem ở
            #    "Từng dòng OCR"); cụm nhiều mã được tách mỗi mã một dòng nên mỗi dòng trích đúng mã của nó;
            #  - cụm KHÔNG nhận ra phụ gia/dị nguyên nào ("của sản phẩm", câu cảnh báo bao bì…) tách xuống danh sách
            #    riêng, không gắn điểm/lý do "nguyên liệu tự nhiên" của luật mặc định — trên bảng chính dễ đọc nhầm là
            #    đã nhận diện.
            unlinked_rows = []
            for r in linked_results:
                e = r["matched_entity"]
                raw = str(r.get("raw_mention") or "")
                _alg_keys = [k for k, words in _AK.items()
                             if any(_has_term(raw.casefold(), w) for w in words)]
                _unc = r.get("uncertain_code") or {}
                if not e and not _alg_keys and not _unc:
                    _cat = _cat_vi.get(str(r.get("category") or ""))
                    unlinked_rows.append({"Chữ trên nhãn": raw, "Bộ tách xếp là": _cat or "—"})
                    continue
                curie_val = (e or {}).get("foodon_curie") or ""
                if curie_val == "FOODON:00000000":      # giá trị mặc định nội bộ = chưa có mã FoodOn, không phải mã thật
                    curie_val = ""
                lineage_str = "—"
                if curie_val and hasattr(foodon_entities, "get_lineage"):
                    lin = foodon_entities.get_lineage(curie_val, max_depth=4)
                    if lin:
                        lineage_str = " ➔ ".join(item.get("label", "") for item in lin[-3:])
                _ins = e.get("ins_code", "") if e else ""
                # chữ dùng để định vị đoạn trích: mã (kể cả mã chưa chắc) → tên → từ khóa dị nguyên
                _terms = [t for t in (_ins, _unc.get("code_text"),
                                      (e or {}).get("canonical_name_vi"), (e or {}).get("canonical_name")) if t]
                _terms += [w for k in _alg_keys for w in _AK.get(k, [])]
                if e:
                    _found = f"{_ins} ({r['multi_code_index']})" if r.get("multi_code_index") else (_ins or "theo tên")
                    _entity = e.get("canonical_name_vi") or e.get("canonical_name") or ""
                    _func = e.get("function") or e.get("functional_class") or "—"
                elif _unc:
                    _found = f"mã đọc chưa chắc: {_unc.get('code_text', '')}"
                    _entity, _func = "Không có trong danh mục", "—"
                else:
                    _found = "dị nguyên"
                    _entity = ", ".join(_allergen_vi(k) for k in _alg_keys)
                    _func = "dị nguyên"
                if e and _alg_keys:
                    _found += " · dị nguyên: " + ", ".join(_allergen_vi(k) for k in _alg_keys)
                full_rows.append({
                    "Chữ trên nhãn (trích)": _label_excerpt(raw, _terms),
                    "Nhận ra": _found,
                    "Thực thể": _entity,
                    "Chức năng": _func,
                    "Ràng buộc": _code_vi(r.get("constraint_type", "PERMITTED"), CONSTRAINT_TYPE_VI),
                    "Mức khớp (theo luật)": _fmt_score(r.get("confidence_tau")),
                    "Lý do khớp": r["rationale"],
                    "FoodOn": curie_val or "—",
                    "Phân loại FoodOn": lineage_str,
                })
            if full_rows:
                # bảng HTML tự xuống dòng trong ô → "Lý do khớp" hiện đủ câu; cột chữ dài có độ rộng tối thiểu
                show_table(full_rows, min_widths={"Chữ trên nhãn (trích)": "180px", "Lý do khớp": "260px",
                                                  "Ràng buộc": "140px", "Phân loại FoodOn": "200px"})
            else:
                st.info("Không cụm chữ nào trên nhãn khớp được phụ gia hay dị nguyên.")
            # chỉ giữ điều cần để ĐỌC bảng (chi tiết thuật toán đã có trong docs/MO_TA_HE_THONG.md)
            st.caption(
                "Mỗi dòng là một phụ gia hoặc dị nguyên nhận ra trên nhãn; cột đầu trích đoạn chữ quanh chỗ khớp "
                "(đủ câu xem ở \"Từng dòng OCR\"). Mức khớp là điểm theo luật (mã INS 0,97 · tên chuẩn 0,94 · "
                "tên đồng nghĩa 0,91), không phải xác suất. Lưu ý: tên dị nguyên bị mất dấu (\"ca\" thay vì \"cá\") "
                "không được nhận ra, và câu phủ định (\"không chứa cá\") vẫn bị tính là có."
            )
            if unlinked_rows:
                with st.expander(f"Cụm chữ không nhận ra phụ gia hay dị nguyên ({len(unlinked_rows)})", expanded=False):
                    st.caption("Các cụm này vẫn được bộ luật xét, nhưng không khớp mã, tên phụ gia hay từ khóa dị "
                               "nguyên nào — thường là chữ thường trên bao bì hoặc nguyên liệu thông thường.")
                    show_table(unlinked_rows)

        # Sự cố thu hồi (Food Hazard Detector, SemEval-2025 Task 9): đặt ở tab Kỹ thuật vì KHÔNG phải lý do của kết luận.
        # Trước đây nằm ở tab "Lý do kết luận" nên dễ bị đọc như một phần lý do (vd sữa non hiện 4 vụ phô mai nhiễm
        # Listeria ở Mỹ 2007–2009). Cách ghép (pipeline.check_food_hazards) giữ nguyên; chỉ đổi chỗ hiển thị và lời giải thích.
        # Sự cố trùng chủ đề câu hỏi xếp trước.
        _hazards_ref = list(rel_hazards[:3]) + [h for h in other_hazards if h not in rel_hazards][:5]
        if _hazards_ref:
            with st.expander(f"📰 Các vụ thu hồi ở sản phẩm cùng loại trên thế giới (tham khảo) "
                             f"({len(_hazards_ref)})", expanded=False):
                # Phần giải thích: chữ xám nhạt, không in đậm (như các chú thích khác); danh sách vụ thu hồi ở dưới giữ
                # chữ thường để nổi hơn.
                st.caption(
                    "Mục đích: cho biết sản phẩm cùng loại với sản phẩm này từng bị thu hồi vì lý do gì (vd dị nguyên "
                    "không ghi rõ trên nhãn, nhiễm vi khuẩn), để bạn biết loại rủi ro thường gặp của nhóm sản phẩm đó.\n\n"
                    "Cách chọn: hệ thống đối chiếu sản phẩm trong ảnh với kho 5.082 báo cáo thu hồi thực phẩm (Food "
                    "Hazard Detector, SemEval-2025 Task 9 — phần lớn ở Mỹ và châu Âu). Một vụ được liệt kê khi thỏa cả "
                    "hai điều kiện:\n"
                    "1. Sản phẩm bị thu hồi cùng nhóm với sản phẩm này (vd tên có chữ \"sữa\" → nhóm sữa, gồm cả phô "
                    "mai, sữa chua);\n"
                    "2. Tác nhân gây thu hồi ứng với một thành phần có trên nhãn (vd nhãn có \"sữa\" → dị nguyên sữa, "
                    "vi khuẩn Listeria).\n\n"
                    "Mục này không có nghĩa là sản phẩm trong ảnh bị thu hồi, bị nhiễm khuẩn hay không an toàn. Đây là "
                    "sự cố của sản phẩm khác (khác hãng, khác nước, có thể đã nhiều năm), cách ghép chỉ dựa trên từ khóa "
                    "nên có thể không sát (vd phô mai mềm nhiễm Listeria so với sữa đã tiệt trùng). Mục này không ảnh "
                    "hưởng tới kết luận an toàn."
                )
                for h in _hazards_ref:
                    st.markdown(f"- [{h.get('hazard_category', '')}] {h.get('title', '')} — tác nhân: *{h.get('hazard', '')}*")

        render_faith_judge(res, key)

        for acr in (off_cross_ref.get("allergen_cross_ref") or []):
            _tag = str(acr.get("allergen") or "").strip()
            if _tag.lower() in _OFF_NONE_TAGS:      # thẻ "không có dị nguyên" của OFF, không phải dị nguyên
                continue
            st.caption(f"Open Food Facts VN: {_off_allergen_vi(_tag)} — {acr['note']} (Nguồn: {acr['source']})")


def render_message(msg, i):
    if msg["role"] == "user":
        with st.chat_message("user"):
            # Nhúng ảnh trực tiếp (data URI) thay vì st.image: kho media của Streamlit xoá ảnh khi trang chạy lại
            # (luồng chat luôn st.rerun() sau mỗi lượt) nên ảnh người dùng đính kèm bị mất/vỡ — xem _show_png.
            for t in msg.get("thumbs") or []:
                if t:
                    st.markdown(
                        f'<img src="data:image/jpeg;base64,{base64.b64encode(t).decode("ascii")}" alt="Ảnh nhãn bạn gửi" '
                        'style="width:220px;max-width:100%;border-radius:12px;border:1px solid #e2e8f0;display:block;margin:0 0 6px">',
                        unsafe_allow_html=True)
            if msg.get("text"):
                _t = msg["text"]
                if len(_t) > 600:
                    _t = _t[:600] + f"… *(đã rút gọn, tổng {len(msg['text'])} ký tự)*"
                st.markdown(_html.escape(_t))
        return
    with st.chat_message("assistant", avatar="🥗"):
        _icons = {"error": "❌ ", "warning": "⚠️ ", "success": "✅ "}
        _parts = [_icons.get(kind, "") + body for kind, body in (msg.get("blocks") or []) if body]
        if _parts:
            st.markdown("\n\n".join(_parts))
        if msg.get("choice") and i == len(chat) - 1 and ctx.get("awaiting_image_choice"):
            b1, b2 = st.columns(2)
            if b1.button(f"✅ Dùng {_image_label()}", key=f"use_old_{i}", width="stretch", type="primary"):
                st.session_state["image_choice"] = "old"
            if b2.button("📎 Gửi ảnh khác", key=f"new_img_{i}", width="stretch"):
                st.session_state["image_choice"] = "new"
        if msg.get("result"):
            _render_result_fragment(msg["result"], i)


@st.fragment
def _render_result_fragment(result, i):
    """Phần phân tích của MỘT câu trả lời, chạy như một fragment của Streamlit.

    Mọi câu trả lời (kể cả câu mới nhất) mặc định GỌN: kết luận · câu trả lời · nguồn 1 dòng. Bấm "Xem chi tiết phân
    tích" để mở các tab đánh giá, bóc tách nhãn, tri thức, kỹ thuật. Nút nằm trong fragment nên khi bấm, Streamlit chỉ
    vẽ lại tin nhắn này — trước đây cả trang chạy lại (thanh bên, mọi tin nhắn, lưu lịch sử) chỉ để đóng/mở chi tiết.
    Nút "giám khảo LLM" bên trong vẫn gọi st.rerun() mặc định (chạy lại cả trang), như trước.
    """
    expanded = st.session_state.get(f"detail_{i}", False)
    render_analysis(result, i, compact=not expanded)
    label = "▲ Thu gọn chi tiết" if expanded else "🔎 Xem chi tiết phân tích"
    # on_click chạy TRƯỚC lần chạy lại fragment → đúng 1 lần vẽ lại, chỉ trong phạm vi fragment
    st.button(label, key=f"toggle_detail_{i}", on_click=_toggle_detail, args=(i,))


def render_context_chips():
    img_chip = (f'<span class="ok">🖼️ Đang hỏi trên {_html.escape(_image_label())}</span>' if ctx["ocr_result"] is not None
                else '<span class="miss">🖼️ Chưa có ảnh nhãn</span>')
    prof = ctx["profile"]
    prof_chip = (f'<span class="ok">👤 {_html.escape(m_chat.profile_summary(prof))}</span>' if prof.get("declared")
                 else '<span class="miss">👤 Chưa khai báo hồ sơ</span>')
    pend = (f'<span class="miss">❓ Câu hỏi đang chờ: {_html.escape(ctx["pending_question"][:60])}</span>'
            if ctx["pending_question"] else "")
    st.markdown(f'<div class="fh-ctx">{img_chip}{prof_chip}{pend}</div>', unsafe_allow_html=True)


# ── Màn hình chào (khi chưa có tin nhắn) ──
def _preview_user_message(prompt):
    """Tin nhắn người dùng vừa gửi (ảnh thu nhỏ + chữ) để vẽ NGAY khi nhấn Enter, trước khi OCR/phân tích chạy xong."""
    thumbs, text = [], (prompt.text or "").strip()
    for f in list(prompt.files or []):
        try:
            thumbs.append(_thumb_bytes(Image.open(io.BytesIO(f.getvalue()))))
        except Exception:
            thumbs.append(None)
            text = (text + f"\n\n📎 {f.name}").strip()
    return {"role": "user", "text": text, "thumbs": thumbs}


# Ô chat đã có giá trị ngay từ đầu lượt chạy này (khi vừa nhấn Enter): dùng để hiện tin nhắn lên trước khi xử lý
_pending_prompt = st.session_state.get("fh_chat_input")
if _pending_prompt is not None and not ((_pending_prompt.text or "").strip() or list(_pending_prompt.files or [])):
    _pending_prompt = None

# Vừa gửi tin nhắn mới (hoặc chọn dùng ảnh cũ / gửi ảnh khác): thu gọn MỌI câu trả lời cũ trước khi vẽ — bỏ "Xem chi
# tiết" và đóng các khung đang mở — để hai lần chạy lại của lượt này chỉ vẽ dạng gọn.
if _pending_prompt is not None or st.session_state.get("image_choice") is not None:
    _reset_view_state()

if not chat and _pending_prompt is None:
    st.markdown(
        '<div class="fh-greet"><div class="hi">Xin chào, mình là FoodHealthQA</div>'
        '<div class="sub">Bạn muốn tư vấn sản phẩm nào hôm nay?</div></div>'
        '<div class="fh-tips">'
        '<div class="fh-tip"><b>📎 Đính kèm ảnh nhãn</b>Bấm nút đính kèm trong ô nhập, chụp rõ phần <i>Thành phần</i>.'
        f'<br><small>{_html.escape(m_chat.IMAGE_FORMAT_HINT)}</small></div>'
        '<div class="fh-tip"><b>💬 Đặt câu hỏi</b><i>“Sản phẩm này có chứa dị nguyên nào không?”</i></div>'
        '<div class="fh-tip"><b>👤 Hồ sơ sức khỏe</b><i>“Tôi 40 tuổi, bị tăng huyết áp, dị ứng tôm.”</i></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption("Có thể gửi cả ba trong một tin nhắn, hoặc từng phần — hệ thống sẽ hỏi lại phần còn thiếu.")

for _i, _msg in enumerate(chat):
    render_message(_msg, _i)

if _pending_prompt is not None:
    render_message(_preview_user_message(_pending_prompt), len(chat))  # hiện ngay ảnh + câu hỏi vừa gửi

render_context_chips()

# ── Thanh nhập kiểu Gemini: ô chat + bộ chọn mô hình ngay cạnh nút gửi + gợi ý định dạng ảnh ──
@st.cache_data(ttl=20, show_spinner=False)
def _cached_ollama_status():
    # Kiểm tra Ollama là một lệnh gọi HTTP (timeout 3 s); trước đây chạy ở MỌI lần chạy lại trang
    # (bấm nút lịch sử, xem chi tiết…) nên làm giao diện chậm khi Ollama tắt. Lưu kết quả 20 s.
    return m_pipeline.ollama_status()


_provider_keys = list(m_pipeline.LLM_PROVIDERS)
_PROVIDER_SHORT = {"gemini": "Gemini", "ollama": "Qwen2.5"}
# Lượt này sẽ xử lý một tin nhắn → khóa ô nhập (cả phím Enter) và bộ chọn mô hình tới khi xong; cuối lượt có
# st.rerun() nên ô nhập tự mở lại. Tin nhắn lấy từ session_state (_pending_prompt), không phụ thuộc giá trị trả về.
_busy = _pending_prompt is not None or st.session_state.get("image_choice") is not None
with st.bottom:
    with st.container(key="fh_inputbar"):
        _prompt = st.chat_input(
            # ngắn để không bị cắt khi có ảnh đính kèm / bộ chọn mô hình chiếm chỗ bên phải
            "Gửi ảnh nhãn, câu hỏi và hồ sơ sức khỏe…",
            accept_file=True,
            file_type=list(m_chat.PICKER_IMAGE_EXT),
            max_upload_size=m_chat.UPLOAD_HARD_LIMIT_MB,
            key="fh_chat_input",
            disabled=_busy,
        )
        if _prompt is None and _busy:
            _prompt = _pending_prompt
        _provider_key = st.selectbox(
            "Mô hình sinh câu trả lời", _provider_keys,
            index=_provider_keys.index(m_pipeline.get_llm_provider()),
            format_func=lambda k: _PROVIDER_SHORT.get(k, k),
            key="llm_provider_select", label_visibility="collapsed", disabled=_busy,
            help="Mô hình sinh câu trả lời — Gemini: gọi API Google · Qwen2.5: chạy cục bộ qua Ollama.",
        )
    m_pipeline.set_llm_provider(_provider_key)
    # Định dạng ảnh đã ghi ở màn hình chào và trong thông báo lỗi; dưới thanh chat chỉ hiện khi Ollama không dùng được.
    if _provider_key == "ollama":
        _ok, _msg = _cached_ollama_status()
        if not _ok:
            st.markdown(f'<div class="fh-hint">⚠️ {_html.escape(_msg)}</div>', unsafe_allow_html=True)
_choice = st.session_state.pop("image_choice", None)

if _prompt is not None or _choice is not None:
    with st.chat_message("assistant", avatar="🥗"):
        _working = st.empty()
        _working.caption("⏳ Đang xử lý tin nhắn của bạn…")  # có ngay, kể cả khoảng trước khi OCR bắt đầu
        try:
            if _choice == "old":
                handle_turn("", [], use_old_image=True)
            elif _choice == "new":
                ctx["awaiting_image_choice"] = False
                chat.append({"role": "user", "text": "📎 Gửi ảnh khác", "thumbs": []})
                chat.append({"role": "assistant", "result": None, "blocks": [(
                    "info", "Hãy bấm nút đính kèm trong ô nhập và chọn ảnh nhãn mới (" + m_chat.IMAGE_FORMAT_HINT
                    + "). Câu hỏi đang chờ sẽ được trả lời ngay khi ảnh hợp lệ.")]})
            else:
                _text, _files = (_prompt.text or ""), list(_prompt.files or [])
                if _text.strip() or _files:
                    handle_turn(_text, _files)
        except Exception as _exc:  # không để lỗi pipeline làm vỡ cuộc trò chuyện
            st.session_state["chat"].append({"role": "assistant", "result": None, "blocks": [
                ("error", f"Đã xảy ra lỗi khi xử lý: `{_html.escape(str(_exc))[:300]}`. Vui lòng thử lại hoặc gửi ảnh khác.")
            ]})
    _persist_history()  # lưu ngay sau mỗi lượt (kể cả lượt báo lỗi) vào data/chat_history/
    # Thu gọn lần nữa trước khi vẽ lại: nút "Dùng ảnh cũ / Gửi ảnh khác" đặt image_choice SAU chỗ thu gọn đầu trang.
    _reset_view_state()
    st.rerun()
