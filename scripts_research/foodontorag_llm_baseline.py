"""Baseline FoodOntoRAG CÓ GỌI LLM (bám bài báo hơn bản tái lập theo luật) — đo recall mã INS trên 376 ảnh.

Bản "kiểu FoodOntoRAG" trong compare_reference_baselines.py thay LLM bằng luật và còn chạy bộ định danh tất định của
đề tài trước, nên không phải FoodOntoRAG đúng nghĩa. Script này làm đúng 4 tác tử như bài báo, mỗi cụm một thực thể:

  Agent 1  Truy xuất lai như bài báo: BM25 top-15 + dense top-15, NỐI danh sách (từ vựng trước), bỏ trùng, đẩy ứng
           viên khớp chính xác bề mặt / phủ hết token lên đầu; 30 ứng viên cho Selector.
  Agent 2  Selector = LLM: chọn MỘT ứng viên (khớp chính xác thắng, ưu tiên cụ thể, thận trọng), hoặc 0.
  Agent 3  Scorer   = LLM: chấm τ ∈ [0, 1] (phạt khác danh tính; dạng muối/hydrat không đổi danh tính).
  Agent 4  Synonym  = LLM: khi không chọn được hoặc τ < 0,70, nhận cụm gốc + lý do thất bại, sinh ≤ 5 cách gọi khác →
           truy xuất lại → Selector/Scorer trên cụm gốc; giữ τ cao nhất. 1 vòng (bài báo: one hop).

Đối chiếu với bài báo (arXiv:2603.09758):
  Khớp: kiến trúc 4 tác tử, K_lex = K_sem = 15, K_tot = 30, nối danh sách không chuẩn hóa điểm, τ = 0,70 (bài chọn
        0,6–0,7), ≤ 5 cách gọi, 1 vòng, 1 thực thể/cụm, LLM họ Flash Lite (bài: Gemini 2.5 Flash Lite).
  Lệch (bắt buộc do bài toán): đích là danh mục mã INS (additive_registry, 400 mã — cùng từ điển với linker
        FoodHealthQA) thay vì ontology FoodOn; nhánh dense dùng bge-m3 đa ngữ thay all-MiniLM-L6-v2 (chỉ tiếng Anh);
        BM25 của repo thay Whoosh; prompt viết tiếng Việt; Scorer không đề xuất 3 ứng viên thay thế cho người duyệt
        (bước người duyệt không có trong đánh giá tự động).
  --retriever repo --target kb --top-k 5 --n-synonyms 3 cho lại cấu hình gần bản v1 cũ của script.

KHÔNG dùng bộ định danh tất định (additive_linker) và KHÔNG tách nhiều mã trong một cụm — đó là cải tiến của đề tài.
Một cụm như "chất ổn định (412, 415)" chỉ cho tối đa một mã, đúng giả định một thực thể/cụm của FoodOntoRAG.

Chỉ số: recall mã INS theo ảnh (gold = hợp ins_codes_matched của mọi câu cùng ảnh; precision không áp dụng — xem
compare_reference_baselines.py). Trên CÙNG tập ảnh, script tính luôn BM25 top-1, kiểu FoodOntoRAG theo luật và
FoodHealthQA để so cặp, kèm CI95 bootstrap theo ảnh cho chênh lệch recall.

Mọi câu trả lời LLM được lưu đệm (llm_cache.jsonl) theo nội dung prompt: dừng giữa chừng (Ctrl+C, hết hạn mức) rồi chạy
lại đúng lệnh là chạy tiếp, không gọi lại những gì đã có.

Chạy (người dùng tự chạy — có thể lâu):
    # 0) Ước lượng số lần gọi LLM, không gọi LLM:
    .\\venv\\Scripts\\python.exe scripts_research\\foodontorag_llm_baseline.py --dry-run
    # 1) Chạy thử 10 ảnh:
    .\\venv\\Scripts\\python.exe scripts_research\\foodontorag_llm_baseline.py --llm-provider ollama --limit-images 10
    # 2) Chạy đủ (Qwen2.5 cục bộ):
    .\\venv\\Scripts\\python.exe scripts_research\\foodontorag_llm_baseline.py --llm-provider ollama
    #    hoặc Gemini, khóa một model để mọi quyết định đến từ cùng một model:
    $env:GEMINI_MODEL="gemini-3.5-flash-lite"; $env:GEMINI_STRICT_MODEL="1"
    .\\venv\\Scripts\\python.exe scripts_research\\foodontorag_llm_baseline.py --llm-provider gemini
Kết quả: data/runs/foodontorag_llm/<provider>/ (summary.json, summary.md, decisions.jsonl, llm_cache.jsonl)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts_research"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

import calibrate_confidence as cc  # noqa: E402
import generate_predictions as gp  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
PROMPT_VERSION = "foodontorag_llm_v2_paper"  # v2: quy tắc Selector/Scorer theo bài báo, Synonym nhận lý do thất bại


# ---------------------------------------------------------------------------
# Prompt của 3 tác tử LLM
# ---------------------------------------------------------------------------
def _cand_line(i: int, a: dict) -> str:
    names = ", ".join(n for n in (a.get("common_names") or [])[:6] if n)
    parts = [
        f"{i}. {a.get('ins_code', '')}",
        a.get("e_number", "") or "",
        a.get("canonical_name", "") or "",
        a.get("canonical_name_en", "") or "",
        f"chức năng: {a.get('function', '')}" if a.get("function") else "",
        f"tên khác: {names}" if names else "",
    ]
    return " | ".join(x for x in parts if x)


def selector_prompt(mention: str, cands: list[dict]) -> str:
    # Quy tắc chọn theo mục 3.3 bài báo: khớp chính xác tên/đồng nghĩa thắng; ưu tiên thuật ngữ cụ thể hơn thuật
    # ngữ chung; thận trọng với từ đồng âm / chất bị quản lý; không có ứng viên phù hợp → trả "không chọn".
    lines = "\n".join(_cand_line(i, a) for i, a in enumerate(cands, 1))
    return (
        "Bạn là tác tử chọn thực thể (Selector) trong hệ thống liên kết thực thể FoodOntoRAG.\n"
        f"Cụm chữ trong danh sách thành phần của một nhãn thực phẩm: \"{mention}\"\n\n"
        "Các ứng viên phụ gia lấy từ danh mục:\n"
        f"{lines}\n\n"
        "Quy tắc:\n"
        "1. Ứng viên có tên, tên khác hoặc mã INS/E khớp chính xác (không phân biệt hoa thường) với cụm chữ được ưu "
        "tiên trên mọi ứng viên khác.\n"
        "2. Nếu nhiều ứng viên cùng hợp, chọn ứng viên cụ thể nhất (ví dụ mã có loại con như 500(ii) thay vì tên "
        "nhóm chung).\n"
        "3. Thận trọng: không chọn chỉ vì trùng chức năng (ví dụ cùng là \"chất ổn định\") hay giống một phần tên.\n"
        "4. Nếu cụm không nói tới ứng viên nào (nguyên liệu thường như đường, muối, bột mì; hoặc phụ gia không có "
        "trong danh sách) thì chọn 0.\n"
        "Chọn đúng MỘT ứng viên. Chỉ được chọn số thứ tự có trong danh sách hoặc 0.\n"
        "Trả về đúng một dòng JSON, không thêm gì khác: "
        "{\"chon\": <số thứ tự hoặc 0>, \"ly_do\": \"<lý do ngắn, dưới 20 từ>\"}"
    )


def scorer_prompt(mention: str, entity: dict) -> str:
    # Mục 3.4 bài báo: phạt khi hai chất khác danh tính; từ chỉ dạng bào chế (muối, hydrat, lake...) không đổi danh tính.
    return (
        "Bạn là tác tử chấm điểm (Scorer) trong hệ thống liên kết thực thể FoodOntoRAG.\n"
        f"Cụm chữ trên nhãn thực phẩm: \"{mention}\"\n"
        f"Thực thể phụ gia được đề xuất: {_cand_line(1, entity)[3:]}\n\n"
        "Hãy chấm độ chắc chắn rằng cụm chữ này nói tới đúng thực thể trên, từ 0 (chắc chắn sai) đến 1 "
        "(chắc chắn đúng).\n"
        "- Chấm thấp nếu cụm và thực thể là hai chất khác nhau (khác danh tính hóa học), kể cả khi cùng chức năng.\n"
        "- Từ chỉ dạng bào chế (muối, hydrat, khan, lake) không làm đổi danh tính.\n"
        "Trả về đúng một dòng JSON, không thêm gì khác: "
        "{\"tau\": <số từ 0 đến 1>, \"ly_do\": \"<lý do ngắn, dưới 20 từ>\"}"
    )


def synonym_prompt(mention: str, failure_reason: str, n_max: int) -> str:
    # Mục 3.5 bài báo: tác tử riêng nhận cụm gốc + lý do thất bại của Scorer, sinh tối đa 5 cách gọi khác
    # (không lặp lại nguyên văn cụm gốc).
    reason = failure_reason.strip() or "không chọn được ứng viên nào"
    return (
        "Bạn là tác tử sinh từ đồng nghĩa (Synonym Generator) trong hệ thống liên kết thực thể FoodOntoRAG.\n"
        f"Cụm chữ trên nhãn thực phẩm chưa liên kết được chắc chắn với phụ gia nào: \"{mention}\"\n"
        f"Lý do lần trước thất bại: {reason}\n\n"
        f"Nếu cụm này có thể là một phụ gia thực phẩm, hãy đưa tối đa {n_max} cách gọi khác để tìm lại trong danh "
        "mục phụ gia (tên tiếng Việt, tên tiếng Anh, tên hóa học, hoặc mã INS/E). Không lặp lại nguyên văn cụm gốc. "
        "Nếu cụm chắc chắn không phải phụ gia, trả danh sách rỗng.\n"
        "Trả về đúng một dòng JSON, không thêm gì khác: "
        "{\"truy_van\": [\"...\", \"...\"], \"ly_do\": \"<lý do ngắn, dưới 20 từ>\"}"
    )


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str | None) -> dict | None:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = _JSON_RE.search(t)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    out = {}
    m = re.search(r'"chon"\s*:\s*(\d+)', t)
    if m:
        out["chon"] = int(m.group(1))
    m = re.search(r'"tau"\s*:\s*([0-9]*\.?[0-9]+)', t)
    if m:
        out["tau"] = float(m.group(1))
    return out or None


# ---------------------------------------------------------------------------
# Gọi LLM có bộ đệm
# ---------------------------------------------------------------------------
class LLMCache:
    def __init__(self, path: Path, provider: str, model_tag: str, dry_run: bool):
        self.path = path
        self.provider = provider
        self.model_tag = model_tag
        self.dry_run = dry_run
        self.data: dict[str, dict] = {}
        self.calls = self.hits = self.errors = 0
        self.pending: set[str] = set()  # dry-run: prompt chưa có trong đệm
        if path.is_file():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.data[row["key"]] = row
        self._fh = None if dry_run else open(path, "a", encoding="utf-8")

    def key(self, prompt: str) -> str:
        return hashlib.sha1(f"{PROMPT_VERSION}|{self.provider}|{self.model_tag}|{prompt}".encode("utf-8")).hexdigest()

    def ask(self, prompt: str) -> dict | None:
        from modules import pipeline as pl

        k = self.key(prompt)
        if k in self.data:
            self.hits += 1
            return self.data[k].get("parsed")
        if self.dry_run:
            self.pending.add(k)
            return None
        self.calls += 1
        # 2048: model có "thinking" có thể dùng hết token cho phần suy nghĩ và trả rỗng nếu giới hạn quá thấp
        raw = pl._call_llm(prompt, temperature=0.0, max_output_tokens=2048)
        parsed = parse_json(raw)
        if parsed is None:
            self.errors += 1
        row = {"key": k, "raw": raw, "parsed": parsed, "model": pl.get_last_llm_model(), "ts": time.time()}
        self.data[k] = row
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._fh.flush()
        return parsed

    def models_used(self) -> dict:
        out = defaultdict(int)
        for row in self.data.values():
            out[str(row.get("model"))] += 1
        return dict(out)


# ---------------------------------------------------------------------------
# FoodOntoRAG 4 tác tử có LLM
# ---------------------------------------------------------------------------
class FoodOntoRAGLLM:
    def __init__(self, retriever, llm: LLMCache, top_k: int, tau_loop: float, max_loops: int, n_synonyms: int):
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.tau_loop = tau_loop
        self.max_loops = max_loops
        self.n_synonyms = n_synonyms

    def _select_and_score(self, mention: str, query: str):
        """Trả về (entity, tau, lý do thất bại) — lý do đưa cho Synonym Generator như bài báo."""
        cands = self.retriever.retrieve(query, top_k=self.top_k)
        if not cands:
            return None, 0.0, "truy xuất không ra ứng viên"
        sel = self.llm.ask(selector_prompt(mention, cands)) or {}
        try:
            choice = int(sel.get("chon", 0))
        except (TypeError, ValueError):
            choice = 0
        if not 1 <= choice <= len(cands):
            return None, 0.0, str(sel.get("ly_do") or "Selector không chọn ứng viên nào")
        entity = cands[choice - 1]
        sc = self.llm.ask(scorer_prompt(mention, entity)) or {}
        try:
            tau = max(0.0, min(1.0, float(sc.get("tau", 0.0))))
        except (TypeError, ValueError):
            tau = 0.0
        return entity, tau, str(sc.get("ly_do") or "")

    def link(self, mention: str) -> dict:
        entity, tau, reason = self._select_and_score(mention, mention)
        first_entity, first_tau = entity, tau  # kết quả lượt đầu (bài báo: "Acc@1 first pass")
        loops = 0
        queries_used = []
        if self.llm.dry_run:  # dry-run chỉ đếm prompt Selector lượt đầu
            return {"entity": None, "tau": 0.0, "loops": 0, "queries": [], "first_entity": None, "first_tau": 0.0}
        while (entity is None or tau < self.tau_loop) and loops < self.max_loops:
            loops += 1
            syn = self.llm.ask(synonym_prompt(mention, reason, self.n_synonyms)) or {}
            seen = {" ".join(mention.casefold().split())}
            queries = []
            for q in syn.get("truy_van") or []:
                k = " ".join(str(q).casefold().split()) if isinstance(q, str) else ""
                if k and k not in seen:
                    seen.add(k)
                    queries.append(q.strip())
            queries = queries[: self.n_synonyms]
            if not queries:
                break
            for q in queries:
                queries_used.append(q)
                # Selector/Scorer vẫn nhìn CỤM GỐC (bài báo: kiểm ứng viên với cả cách gọi mới lẫn cụm gốc)
                e2, t2, r2 = self._select_and_score(mention, q)
                if e2 is not None and (entity is None or t2 > tau):
                    entity, tau, reason = e2, t2, r2
        return {"entity": entity, "tau": tau, "loops": loops, "queries": queries_used,
                "first_entity": first_entity, "first_tau": first_tau}


# ---------------------------------------------------------------------------
# Agent 1 theo bài báo: BM25 top-K_lex + dense top-K_sem, NỐI danh sách (từ vựng trước), bỏ trùng theo mã,
# đẩy ứng viên khớp chính xác bề mặt lên đầu, rồi ứng viên phủ hết token của cụm. Không chuẩn hóa điểm giữa 2 nhánh.
# ---------------------------------------------------------------------------
def build_target_vocabulary(kb: list[dict], target: str) -> list[dict]:
    """Danh mục đích để liên kết. 'registry' = additive_registry (400 mã, cũng là từ điển của linker FoodHealthQA)
    hợp với các mã KB chưa có trong đó — để baseline và hệ thống liên kết vào CÙNG một tập mã."""
    from modules.additive_linker import load_additive_registry, normalize_ins_key

    out, seen = [], set()

    def add(a: dict):
        k = normalize_ins_key(a.get("ins_code", ""))
        if not k or k in seen:
            return
        seen.add(k)
        names = list(a.get("common_names") or []) + list(a.get("aliases") or []) + list(a.get("synonyms") or [])
        e_nums = a.get("e_numbers") or a.get("e_number") or []
        if isinstance(e_nums, str):
            e_nums = [e_nums]
        out.append({
            "ins_code": a.get("ins_code", ""),
            "e_number": ", ".join(str(e) for e in e_nums if e),
            "canonical_name": a.get("canonical_name") or a.get("canonical_name_vi") or "",
            "canonical_name_en": a.get("canonical_name_en") or "",
            "function": a.get("function", ""),
            "common_names": list(dict.fromkeys(str(n) for n in names if n)),
        })

    if target == "registry":
        for a in load_additive_registry():
            add(a)
    for a in kb:
        add(a)
    return out


class PaperRetriever:
    def __init__(self, vocab: list[dict], k_lex: int, k_sem: int, dense: str):
        from modules.hybrid_retriever import BM25Index, TFIDFSemanticIndex

        self.vocab = vocab
        self.k_lex, self.k_sem = k_lex, k_sem
        self.docs = [self._doc(a) for a in vocab]
        self.bm25 = BM25Index()
        self.bm25.index(self.docs)
        self.dense_name = dense
        self.embedder = None
        self.tfidf = None
        if dense == "tfidf":
            self.tfidf = TFIDFSemanticIndex()
            self.tfidf.index(self.docs)
        else:
            from modules.ollama_embedder import OllamaEmbedder

            self.embedder = OllamaEmbedder(dense)
            self.doc_vecs = self.embedder(self.docs)  # đã chuẩn hóa L2, có đệm đĩa
            self.embedder.save_cache()

    @staticmethod
    def _doc(a: dict) -> str:
        # bài báo đánh chỉ mục nhãn, từ đồng nghĩa, định nghĩa; ở đây: mã, tên Việt/Anh, tên khác, chức năng
        return " ".join(x for x in [a["ins_code"], a["e_number"], a["canonical_name"], a["canonical_name_en"],
                                    " ".join(a["common_names"]), a["function"]] if x)

    @staticmethod
    def _surface_forms(a: dict) -> list[str]:
        from modules.additive_linker import normalize_ins_key

        key = normalize_ins_key(a["ins_code"])
        forms = [a["canonical_name"], a["canonical_name_en"], *a["common_names"]]
        return [" ".join(f.casefold().split()) for f in forms if f and len(f) >= 3] + [key]

    def prefetch(self, queries: list[str], batch: int = 64) -> None:
        """Embed trước theo lô (Ollama: ~2 s/câu lẻ so với ~0,16 s/câu theo lô); vector nằm trong đệm của embedder."""
        if self.embedder is None:
            return
        todo = list(dict.fromkeys(q for q in queries if q))
        for s in range(0, len(todo), batch):
            self.embedder(todo[s:s + batch])
        self.embedder.save_cache()

    def _dense_search(self, query: str, k: int) -> list[int]:
        if self.tfidf is not None:
            return [i for i, s in self.tfidf.search(query, top_k=k) if s > 0]
        q = self.embedder([query])[0]
        sims = self.doc_vecs @ q
        return [int(i) for i in sims.argsort()[::-1][:k]]

    def retrieve(self, query: str, top_k: int) -> list[dict]:
        from modules.hybrid_retriever import tokenize_vi

        lex = [i for i, s in self.bm25.search(query, top_k=self.k_lex) if s > 0]
        sem = self._dense_search(query, self.k_sem)
        order = list(dict.fromkeys(lex + sem))  # nối: từ vựng trước, rồi ngữ nghĩa; bỏ trùng
        q_norm = " ".join(query.casefold().split())
        q_tokens = set(tokenize_vi(query))

        def tie_break(pos_i):
            pos, i = pos_i
            a = self.vocab[i]
            exact = any(re.search(rf"(?<![\w]){re.escape(f)}(?![\w])", q_norm) for f in self._surface_forms(a))
            covers = bool(q_tokens) and q_tokens <= set(tokenize_vi(self.docs[i]))
            return (not exact, not covers, pos)

        ranked = [i for _, i in sorted(enumerate(order), key=tie_break)]
        return [self.vocab[i] for i in ranked[:top_k]]

    def info(self) -> str:
        return f"BM25 top-{self.k_lex} + {self.dense_name} top-{self.k_sem}, nối danh sách (bài báo)"


class RepoRetriever:
    """HybridRetriever của repo (trộn điểm alpha=0,5) — chỉ để so với bản cũ của script."""

    def __init__(self, vocab: list[dict]):
        from modules.hybrid_retriever import HybridRetriever

        self.r = HybridRetriever(alpha=0.5)
        self.r.build_index(vocab)

    def retrieve(self, query: str, top_k: int) -> list[dict]:
        return [a for a, _, _ in self.r.retrieve(query, top_k=top_k)]

    def info(self) -> str:
        return "HybridRetriever repo (BM25 + TF-IDF, trộn điểm alpha=0,5)"


# ---------------------------------------------------------------------------
# Đánh giá
# ---------------------------------------------------------------------------
def bootstrap_recall_diff(per_img: list[tuple[int, int, int, int]], n_boot: int, seed: int = 2026):
    """per_img: (tp_a, fn_a, tp_b, fn_b) mỗi ảnh. Trả về (Δ = recall_b − recall_a, [lo, hi]) theo điểm %."""
    def rec(rows, i, j):
        tp = sum(r[i] for r in rows)
        tot = tp + sum(r[j] for r in rows)
        return tp / tot if tot else 0.0

    base = rec(per_img, 2, 3) - rec(per_img, 0, 1)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [per_img[rng.randrange(len(per_img))] for _ in per_img]
        diffs.append(rec(s, 2, 3) - rec(s, 0, 1))
    diffs.sort()
    lo, hi = diffs[int(0.025 * n_boot)], diffs[min(int(0.975 * n_boot), n_boot - 1)]
    return 100 * base, [100 * lo, 100 * hi]


def main():
    ap = argparse.ArgumentParser(description="Baseline FoodOntoRAG có gọi LLM — recall mã INS trên ảnh nhãn")
    ap.add_argument("--benchmark", default=str(DATA_DIR / "foodhealthqa_eval_set.jsonl"))
    ap.add_argument("--ocr-cache", default=str(DATA_DIR / "ocr_cache_config_c.json"))
    ap.add_argument("--llm-provider", choices=["gemini", "ollama"], default=None)
    ap.add_argument("--inputs", nargs="+", default=["B", "C_raw", "C_pp"], choices=["B", "C_raw", "C_pp"],
                    help="B = văn bản nhãn chuẩn; C_raw = OCR thô; C_pp = OCR + hậu xử lý miền")
    ap.add_argument("--images", choices=["all", "test"], default="all",
                    help="all = 376 ảnh; test = chỉ ảnh tập kiểm tra (giảm khoảng một nửa số lần gọi LLM)")
    ap.add_argument("--limit-images", type=int, default=0, help="Chỉ chạy N ảnh đầu (chạy thử)")
    ap.add_argument("--retriever", choices=["paper", "repo"], default="paper",
                    help="paper = BM25 top-K_lex + dense top-K_sem nối danh sách như bài báo; repo = HybridRetriever cũ")
    ap.add_argument("--k-lex", type=int, default=15, help="K_lex của bài báo (15)")
    ap.add_argument("--k-sem", type=int, default=15, help="K_sem của bài báo (15)")
    ap.add_argument("--dense", default="bge-m3",
                    help="Nhánh ngữ nghĩa: model embedding Ollama (bge-m3, đa ngữ — bài báo dùng all-MiniLM-L6-v2 "
                         "chỉ tiếng Anh) hoặc 'tfidf' nếu không có Ollama")
    ap.add_argument("--target", choices=["registry", "kb"], default="registry",
                    help="Danh mục đích: registry (400 mã, cùng từ điển với linker FoodHealthQA) hoặc kb (KB nhỏ)")
    ap.add_argument("--top-k", type=int, default=30, help="Số ứng viên đưa cho Selector (bài báo K_tot = 30)")
    ap.add_argument("--n-synonyms", type=int, default=5, help="Số cách gọi khác tối đa mỗi vòng (bài báo: 5)")
    ap.add_argument("--tau-loop", type=float, default=0.70,
                    help="τ dưới ngưỡng này thì chạy vòng từ đồng nghĩa (cùng ngưỡng 0,70 của bản tái lập theo luật)")
    ap.add_argument("--max-loops", type=int, default=1)
    ap.add_argument("--dev-fraction", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--dry-run", action="store_true", help="Không gọi LLM; chỉ đếm số prompt Selector còn phải gọi")
    ap.add_argument("--out-dir", default=None, help="Mặc định data/runs/foodontorag_llm/<provider>")
    args = ap.parse_args()

    from modules import llm_keys
    from modules import pipeline as pl
    from modules.additive_linker import normalize_ins_key
    from modules.hybrid_retriever import BM25Index
    from modules.ocr_extractor import parse_ingredients_from_ocr

    gp._load_dotenv()
    if args.llm_provider:
        pl.set_llm_provider(args.llm_provider)
    provider = pl.get_llm_provider()
    if provider == "ollama":
        model_tag = pl.get_ollama_model()
    else:
        import os
        model_tag = (os.environ.get("GEMINI_MODEL") or "gemini-fallback").strip()
    if not args.dry_run:
        if provider == "gemini" and not llm_keys.get_pool().keys:
            ap.error("Chưa có khóa Gemini: đặt GEMINI_API_KEYS trong .env")
        if provider == "ollama":
            ok, msg = pl.ollama_status()
            if not ok:
                ap.error(msg)
        llm_keys.set_strict(True)  # hết hạn mức / mất kết nối → dừng sạch; chạy lại cùng lệnh để tiếp tục

    out_dir = Path(args.out_dir) if args.out_dir else DATA_DIR / "runs" / "foodontorag_llm" / provider
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = LLMCache(out_dir / "llm_cache.jsonl", provider, model_tag, args.dry_run)

    records = cc.load_benchmark(Path(args.benchmark))
    kb = gp._load_resources()["kb_additives"]
    cache = gp._load_ocr_cache(Path(args.ocr_cache)) if {"C_raw", "C_pp"} & set(args.inputs) else {}
    if {"C_raw", "C_pp"} & set(args.inputs) and not cache:
        ap.error(f"Bộ đệm OCR {args.ocr_cache} trống hoặc khác OCR_PIPELINE_VERSION. Chạy calibrate_confidence.py "
                 f"--stage ocr trước, hoặc dùng --inputs B.")

    gold_by_img, first_by_img = defaultdict(set), {}
    for r in records:
        g = str(r.get("split_group"))
        gold_by_img[g] |= cc.ins_set(r.get("ins_codes_matched"))
        first_by_img.setdefault(g, r)
    images = [g for g, r in first_by_img.items()
              if args.images == "all" or cc.split_of(r, args.dev_fraction) == "test"]
    if args.limit_images:
        images = images[: args.limit_images]

    # các phương pháp so cặp trên cùng ảnh (không gọi LLM)
    bm25 = BM25Index()
    bm25.index([f"{a.get('ins_code', '')} {a.get('name_vi', '')} {a.get('name_en', '')} "
                f"{' '.join(a.get('synonyms', []))}" for a in kb])

    def key_of(entity):
        return normalize_ins_key((entity or {}).get("ins_code", ""))

    def link_bm25(mentions):
        out = set()
        for m in mentions:
            hits = bm25.search(m.get("raw_mention", ""), top_k=1)
            if hits and hits[0][1] > 0:
                out.add(normalize_ins_key(kb[hits[0][0]].get("ins_code", "")))
        return out - {""}

    def link_rule(mentions):
        return {key_of(pl.foodontorag_entity_linking(m, kb).get("matched_entity")) for m in mentions} - {""}

    def link_full(mentions):
        return {key_of(x.get("matched_entity")) for x in pl.link_all_mentions(mentions, kb)} - {""}

    vocab = build_target_vocabulary(kb, args.target)
    if args.retriever == "paper":
        try:
            retriever = PaperRetriever(vocab, args.k_lex, args.k_sem, args.dense)
        except Exception as exc:  # Ollama tắt / chưa pull model embedding
            ap.error(f"Nhánh dense '{args.dense}' lỗi: {exc}. Bật Ollama + `ollama pull {args.dense}`, "
                     f"hoặc chạy với --dense tfidf.")
    else:
        retriever = RepoRetriever(vocab)
    agent = FoodOntoRAGLLM(retriever, llm, args.top_k, args.tau_loop, args.max_loops, args.n_synonyms)
    methods = ["bm25_top1", "foodontorag_rule", "foodontorag_llm", "foodontorag_llm_tau070", "foodhealthqa"]
    labels = {
        "bm25_top1": "BM25 top-1 mỗi cụm",
        "foodontorag_rule": "Kiểu FoodOntoRAG theo luật (bản cũ, không gọi LLM)",
        "foodontorag_llm": "FoodOntoRAG có LLM (nhận mọi lựa chọn của Selector)",
        "foodontorag_llm_tau070": "FoodOntoRAG có LLM, chỉ nhận khi τ ≥ 0,70",
        "foodhealthqa": "FoodHealthQA (tách nhiều mã + định danh INS)",
    }

    print(f"Provider: {provider} | model: {model_tag} | ảnh: {len(images)} | inputs: {args.inputs} | "
          f"{'DRY-RUN' if args.dry_run else 'gọi LLM'} | đệm sẵn: {len(llm.data)} câu trả lời | out: {out_dir}",
          flush=True)

    dec_fh = None if args.dry_run else open(out_dir / "decisions.jsonl", "w", encoding="utf-8")
    summary = {"prompt_version": PROMPT_VERSION, "provider": provider, "model_tag": model_tag,
               "top_k": args.top_k, "tau_loop": args.tau_loop, "max_loops": args.max_loops,
               "n_synonyms": args.n_synonyms, "retriever": retriever.info(), "target": args.target,
               "n_target_codes": len(vocab), "images": args.images, "n_images": len(images), "methods": labels, "results": {}}
    def mentions_for(inp: str, g: str):
        """Cụm thành phần của ảnh g theo đầu vào inp; None nếu ảnh không có trong bộ đệm OCR."""
        r = first_by_img[g]
        if inp == "B":
            text = gp._ground_truth_text(r)
        else:
            img = gp._resolve_image(r)
            entry = cache.get(str(img).casefold()) if img else None
            if entry is None:
                return None
            entry = copy.deepcopy(entry)
            if entry.get("is_ocr_unavailable"):
                text = ""
            elif inp == "C_raw":
                text = entry.get("raw_text_before_norm") or ""
            else:
                gp.refresh_postprocess(entry)
                text = entry.get("full_text", "")
        return parse_ingredients_from_ocr(text, include_allergen_statements=True)

    stopped = None
    try:
        for inp in args.inputs:
            per_img = {}  # g -> {method: (tp, fn)}
            n_mentions = 0
            mentions_by_img = {g: mentions_for(inp, g) for g in images}
            if hasattr(retriever, "prefetch"):
                qs = [m.get("raw_mention", "") for ms in mentions_by_img.values() if ms for m in ms]
                t_pf = time.time()
                retriever.prefetch(qs)
                print(f"  [{inp}] embed trước {len(set(qs))} cụm: {time.time() - t_pf:.0f} s", flush=True)
            t0 = time.time()
            for idx, g in enumerate(images, 1):
                gold = gold_by_img[g]
                mentions = mentions_by_img[g]
                if mentions is None:
                    continue
                n_mentions += len(mentions)
                preds = {"bm25_top1": link_bm25(mentions), "foodontorag_rule": link_rule(mentions),
                         "foodhealthqa": link_full(mentions), "foodontorag_llm": set(),
                         "foodontorag_llm_tau070": set()}
                for m in mentions:
                    mention = m.get("raw_mention", "")
                    res = agent.link(mention)
                    k = key_of(res["entity"])
                    if k:
                        preds["foodontorag_llm"].add(k)
                        if res["tau"] >= 0.70:
                            preds["foodontorag_llm_tau070"].add(k)
                    if dec_fh:
                        dec_fh.write(json.dumps({"input": inp, "image": g, "mention": mention, "ins": k,
                                                 "tau": res["tau"], "loops": res["loops"],
                                                 "queries": res["queries"]}, ensure_ascii=False) + "\n")
                per_img[g] = {mm: (len(preds[mm] & gold), len(gold - preds[mm])) for mm in methods}
                if idx % 10 == 0 or idx == len(images):
                    el = time.time() - t0
                    print(f"  [{inp}] {idx}/{len(images)} ảnh | gọi LLM mới {llm.calls} | lấy từ đệm {llm.hits} | "
                          f"lỗi đọc JSON {llm.errors} | {el / 60:.1f} phút", flush=True)
            if args.dry_run:
                continue
            res_inp = {"n_images": len(per_img), "n_mentions": n_mentions}
            for split in ("all", "test"):
                gs = [g for g in per_img if split == "all" or cc.split_of(first_by_img[g], args.dev_fraction) == "test"]
                if not gs:
                    continue
                block = {"n_images": len(gs)}
                for mm in methods:
                    tp = sum(per_img[g][mm][0] for g in gs)
                    fn = sum(per_img[g][mm][1] for g in gs)
                    block[mm] = {"tp": tp, "fn": fn, "recall": tp / (tp + fn) if tp + fn else None}
                paired = {}
                for a, b in (("foodontorag_rule", "foodontorag_llm"), ("foodontorag_llm", "foodhealthqa")):
                    rows = [(*per_img[g][a], *per_img[g][b]) for g in gs]
                    d, ci = bootstrap_recall_diff(rows, args.bootstrap)
                    paired[f"{b}_minus_{a}"] = {"delta_pp": d, "ci95_pp": ci}
                block["paired"] = paired
                res_inp[split] = block
            summary["results"][inp] = res_inp
    except (llm_keys.LLMQuotaExhausted, llm_keys.LLMUnavailable) as stop:
        stopped = str(stop)
    except KeyboardInterrupt:
        stopped = "Ctrl+C"
    finally:
        if dec_fh:
            dec_fh.close()

    if args.dry_run:
        print(f"\nDRY-RUN: còn {len(llm.pending)} prompt Selector (lượt đầu) chưa có trong đệm. Mỗi cụm có chọn được "
              f"ứng viên cần thêm 1 lần gọi Scorer; cụm không chọn được hoặc τ thấp cần thêm 1 lần Synonym và tối đa "
              f"{args.n_synonyms} lượt Selector/Scorer nữa. Ước lượng thô: khoảng {2 * len(llm.pending)}–"
              f"{4 * len(llm.pending)} lần gọi (đa số cụm là nguyên liệu thường: Selector chọn 0 rồi Synonym trả rỗng).")
        return
    if stopped:
        print(f"\n⛔ Dừng: {stopped}\n   Chạy lại đúng lệnh này để tiếp tục — câu trả lời đã có nằm trong "
              f"{out_dir / 'llm_cache.jsonl'}.")
        return

    summary["llm_stats"] = {"new_calls": llm.calls, "cache_hits": llm.hits, "json_errors": llm.errors,
                            "models_used": llm.models_used()}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    L = ["# FoodOntoRAG có LLM — recall mã INS (mỗi ảnh tính một lần)", "",
         f"- Provider: {provider}, model: {model_tag} (model thực tế: {summary['llm_stats']['models_used']})",
         f"- Prompt: {PROMPT_VERSION}; Agent 1: {retriever.info()}; {args.top_k} ứng viên cho Selector; danh mục "
         f"đích: {args.target} ({len(vocab)} mã).",
         f"- Vòng từ đồng nghĩa khi τ < {args.tau_loop}, tối đa {args.max_loops} vòng, ≤ {args.n_synonyms} cách gọi "
         f"mỗi vòng; temperature 0.",
         f"- Lần gọi LLM mới: {llm.calls}; lấy từ đệm: {llm.hits}; lỗi đọc JSON: {llm.errors}.",
         "- Precision không áp dụng (gold theo câu hỏi, không đủ mọi mã trên nhãn).", ""]
    names = {"B": "Văn bản nhãn chuẩn", "C_raw": "OCR thô", "C_pp": "OCR + hậu xử lý miền"}
    for split in ("all", "test"):
        L += [f"## {'Tất cả ảnh' if split == 'all' else 'Ảnh tập kiểm tra'}", "",
              "| Phương pháp | " + " | ".join(names[i] for i in args.inputs) + " |",
              "|---|" + "---|" * len(args.inputs)]
        for mm in methods:
            cells = [pct(summary["results"].get(i, {}).get(split, {}).get(mm, {}).get("recall")) for i in args.inputs]
            L.append(f"| {labels[mm]} | " + " | ".join(cells) + " |")
        L += ["", "| So cặp (điểm %, CI95 bootstrap theo ảnh) | " + " | ".join(names[i] for i in args.inputs) + " |",
              "|---|" + "---|" * len(args.inputs)]
        for key, lab in (("foodontorag_llm_minus_foodontorag_rule", "FoodOntoRAG có LLM − kiểu theo luật"),
                         ("foodhealthqa_minus_foodontorag_llm", "FoodHealthQA − FoodOntoRAG có LLM")):
            cells = []
            for i in args.inputs:
                p = summary["results"].get(i, {}).get(split, {}).get("paired", {}).get(key)
                cells.append("-" if not p else f"{p['delta_pp']:+.1f} [{p['ci95_pp'][0]:+.1f}; {p['ci95_pp'][1]:+.1f}]")
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    md = "\n".join(L)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Đã lưu {out_dir / 'summary.json'} và {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
