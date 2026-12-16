import ctypes
import dataclasses
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from .config import get_app_dir, get_assets_dir

try:
    from rapidocr_onnxruntime import RapidOCR as _RapidOCR
except Exception:
    _RapidOCR = None

try:
    import onnxruntime as _ort
except Exception:
    _ort = None

try:
    import cv2 as _cv2
except Exception:
    _cv2 = None

_ocr_engine: Any = None
_gdt_session: Any = None
_gdt_session_checked: bool = False
last_raw_ocr_spans: list[tuple[str, float]] = []
last_raw_ocr_boxes: list["RawOcrBox"] = []
last_imperial_probability: float = 0.0


GDT_CLASSES: list[tuple[str, str, str]] = [
    ("straightness", "⏤", "Přímost"),
    ("flatness", "⏥", "Rovinnost"),
    ("circularity", "○", "Kruhovitost"),
    ("cylindricity", "⌭", "Válcovitost"),
    ("profile_line", "⌒", "Profil čáry"),
    ("profile_surface", "⌓", "Profil plochy"),
    ("parallelism", "∥", "Rovnoběžnost"),
    ("perpendicularity", "⊥", "Kolmost"),
    ("angularity", "∠", "Sklon"),
    ("position", "⌖", "Poloha"),
    ("concentricity", "◎", "Souosost"),
    ("symmetry", "⌯", "Souměrnost"),
    ("circular_runout", "↗", "Jednoduché házení"),
    ("total_runout", "⌰", "Celkové házení"),
    ("non_gdt", "", ""),
    # 15..27: Strojírenské CAD znaky pro vizuální verifikaci (C2)
    ("plus_minus", "±", "Plus-mínus"),
    ("plus", "+", "Plus"),
    ("minus", "-", "Mínus"),
    ("equals", "=", "Rovná se"),
    ("diameter", "Ø", "Průměr"),
    ("zero", "0", "Nula"),
    ("one", "1", "Jednička"),
    ("multiply", "×", "Násobení / zkosení"),
    ("degree", "°", "Stupeň"),
    ("radius_r", "R", "Poloměr R"),
    ("counterbore", "⌴", "Válcové zahloubení"),
    ("countersink", "⌵", "Kuželové zahloubení"),
    ("depth", "↧", "Hloubka"),
]
GDT_ONLY_COUNT: int = 15
_CAD_CLASS_TO_INDEX: dict[str, int] = {name: i for i, (name, _, _) in enumerate(GDT_CLASSES)}

_UNICODE_GDT_MAP: dict[str, tuple[str, str]] = {
    "⏤": ("⏤", "Přímost"),
    "⏥": ("⏥", "Rovinnost"),
    "○": ("○", "Kruhovitost"),
    "⌭": ("⌭", "Válcovitost"),
    "⌒": ("⌒", "Profil čáry"),
    "⌓": ("⌓", "Profil plochy"),
    "∥": ("∥", "Rovnoběžnost"),
    "⊥": ("⊥", "Kolmost"),
    "∠": ("∠", "Sklon"),
    "⌖": ("⌖", "Poloha"),
    "◎": ("◎", "Souosost"),
    "⌯": ("⌯", "Souměrnost"),
    "↗": ("↗", "Jednoduché házení"),
    "⌰": ("⌰", "Celkové házení"),
}

# Znaky, které OCR běžně vrátí jako artefakt při pokusu přečíst grafický GD&T symbol v levé buňce
_OCR_GDT_NOISE_TOKENS = {
    "O", "o", "0", "Q", "Ø", "L", "I", "l", "|", "/", "\\", "+", "T", "U", "C", "D", "V", "Z", "X",
    "OO", "00", "//", "||", "IO", "OI", "LO",
}


def is_raster_ocr_available() -> bool:
    return _RapidOCR is not None


def is_gdt_onnx_available() -> bool:
    return _get_gdt_session() is not None


def get_last_imperial_probability() -> float:
    return float(last_imperial_probability)


def get_last_raw_ocr_boxes() -> list["RawOcrBox"]:
    return list(last_raw_ocr_boxes)


# Standardní rozměry ANSI (palce × 72 pt) vs ISO A-řada (mm × 72/25.4 pt)
_ANSI_PAGE_SIZES_PT: tuple[tuple[float, float], ...] = (
    (612.0, 792.0),    # ANSI A (8.5 × 11 in)
    (792.0, 1224.0),   # ANSI B (11 × 17 in)
    (1224.0, 1584.0),  # ANSI C (17 × 22 in)
    (1584.0, 2448.0),  # ANSI D (22 × 34 in)
    (2448.0, 3168.0),  # ANSI E (34 × 44 in)
)
_ISO_PAGE_SIZES_PT: tuple[tuple[float, float], ...] = (
    (595.28, 841.89),    # A4
    (841.89, 1190.55),   # A3
    (1190.55, 1683.78),  # A2
    (1683.78, 2383.94),  # A1
    (2383.94, 3370.39),  # A0
)

_RE_IMP_EXPLICIT = re.compile(
    r"\b(?:DIMENSIONS?\s+(?:ARE\s+)?IN\s+INCHES|UNITS?\s*[:=]?\s*INCH(?:ES)?|UNITS?\s*[:=]?\s*IN\b|"
    r"DECIMAL\s+INCHES|ALL\s+DIMENSIONS?\s+IN\s+INCHES)\b",
    re.IGNORECASE,
)
_RE_IMP_STD = re.compile(r"\b(?:ASME|ANSI)\s*Y?14\.5\b|\bANSI/ASME\b", re.IGNORECASE)
_RE_IMP_TOL_BLOCK = re.compile(r"(?:\.X{1,4}\s*[:=]?\s*±|\bINCHES\b.*\.\d{2,4})", re.IGNORECASE)
_RE_IMP_LEADING_DOT = re.compile(r"(?<![0-9.,A-Za-z])\.\d{2,4}\b|(?:[ØR±+-]|SR|SØ|CR)\s*\.\d{2,4}\b")
_RE_IMP_THREAD_CUE = re.compile(
    r"\b(?:UNC|UNF|UNEF|NPT|NPTF)\b|(?:#\d{1,2}|\d+/\d+)\s*[-–]\s*\d{1,2}\b",
    re.IGNORECASE,
)

_RE_MET_EXPLICIT = re.compile(
    r"\b(?:DIMENSIONS?\s+(?:ARE\s+)?IN\s+MILLIMET(?:ER|RE)S?|UNITS?\s*[:=]?\s*MM\b|"
    r"MILLIMET(?:ER|RE)S?\b|ROZMĚRY\s+V\s+MM)\b",
    re.IGNORECASE,
)
_RE_MET_STD = re.compile(
    r"\b(?:ISO\s*(?:2768|1302|13715|1101|7200|1502)|DIN\s*ISO|EN\s*ISO|EN\s*10025|ČSN)\b",
    re.IGNORECASE,
)
_RE_MET_THREAD_CUE = re.compile(r"\bM\d{1,2}(?:[.,]\d+)?(?:\s*[x×]\s*\d|\s*[-–]\s*\d[GHgh])", re.IGNORECASE)
_RE_MET_FIT_CUE = re.compile(r"(?:Ø|\b\d{1,4})\s*(?:[A-HJ-NP-Z]{1,2}\d{1,2}|[a-hj-np-z]\d{1,2})\b")
_RE_MET_COMMA_DEC = re.compile(r"\b\d+,\d{1,3}\b")
_RE_MET_LEAD_ZERO = re.compile(r"\b0[.,]\d{1,3}\b")


def estimate_imperial_probability(
    raw_texts: list[str],
    page_size_pt: tuple[float, float] | None = None,
) -> float:
    """
    Odhadne pravděpodobnost (0.0 – 1.0), že výkres používá imperiální (palcové / ASME) jednotky
    na základě popisového pole, ASME konvence bez úvodní nuly (.800, ±.005), závitů a formátu listu.
    """
    if not raw_texts and page_size_pt is None:
        return 0.0

    score = 0.0
    joined = "\n".join(t for t in raw_texts if t)

    if _RE_IMP_EXPLICIT.search(joined):
        score += 3.2
    if _RE_IMP_STD.search(joined):
        score += 1.8
    if _RE_IMP_TOL_BLOCK.search(joined):
        score += 2.2

    lead_dot_hits = 0
    imp_thread_hits = 0
    met_thread_hits = 0
    met_fit_hits = 0
    met_comma_hits = 0
    met_zero_hits = 0

    for txt in raw_texts:
        if not txt:
            continue
        if _RE_IMP_LEADING_DOT.search(txt):
            lead_dot_hits += 1
        if _RE_IMP_THREAD_CUE.search(txt):
            imp_thread_hits += 1
        if _RE_MET_THREAD_CUE.search(txt):
            met_thread_hits += 1
        if _RE_MET_FIT_CUE.search(txt):
            met_fit_hits += 1
        if _RE_MET_COMMA_DEC.search(txt):
            met_comma_hits += 1
        if _RE_MET_LEAD_ZERO.search(txt):
            met_zero_hits += 1

    score += min(2.8, lead_dot_hits * 0.70)
    score += min(2.8, imp_thread_hits * 1.40)

    if _RE_MET_EXPLICIT.search(joined):
        score -= 3.2
    if _RE_MET_STD.search(joined):
        score -= 2.2
    score -= min(2.4, met_thread_hits * 1.20)
    score -= min(2.0, met_fit_hits * 0.75)
    score -= min(2.0, met_comma_hits * 0.65)
    if lead_dot_hits == 0:
        score -= min(1.5, met_zero_hits * 0.35)

    if page_size_pt is not None:
        a, b = sorted((float(page_size_pt[0]), float(page_size_pt[1])))
        if any(abs(a - w) <= 3.0 and abs(b - h) <= 3.0 for w, h in _ANSI_PAGE_SIZES_PT):
            score += 1.2
        elif any(abs(a - w) <= 3.5 and abs(b - h) <= 3.5 for w, h in _ISO_PAGE_SIZES_PT):
            score -= 1.2

    # Pokud nemáme žádnou imperiální stopu, nevracej falešný poplach
    if lead_dot_hits == 0 and imp_thread_hits == 0 and not _RE_IMP_EXPLICIT.search(joined) and not _RE_IMP_TOL_BLOCK.search(joined):
        score = min(score, 0.5)

    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, score))))


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None and _RapidOCR is not None:
        _ocr_engine = _RapidOCR()
    return _ocr_engine


def _get_gdt_session():
    global _gdt_session, _gdt_session_checked
    if _gdt_session_checked:
        return _gdt_session
    _gdt_session_checked = True
    if _ort is None:
        return None
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "assets" / "gdt_classifier.onnx")
        candidates.append(exe_dir / "gdt_classifier.onnx")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            meipass_dir = Path(meipass)
            candidates.append(meipass_dir / "assets" / "gdt_classifier.onnx")
            candidates.append(meipass_dir / "gdt_classifier.onnx")
    else:
        candidates.append(get_assets_dir() / "gdt_classifier.onnx")
        candidates.append(get_app_dir() / "gdt_classifier.onnx")
        candidates.append(Path(__file__).resolve().parent / "gdt_classifier.onnx")
    model_path = next((p for p in candidates if p.is_file()), None)
    if model_path is None:
        return None
    try:
        _gdt_session = _ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    except Exception:
        _gdt_session = None
    return _gdt_session


def _resize_bilinear_32(img: np.ndarray) -> np.ndarray:
    """Čistě NumPy bilineární převzorkování 2D pole na 32×32."""
    h, w = img.shape
    if h == 32 and w == 32:
        return img.astype(np.float32)
    y_coords = np.linspace(0.0, max(0.0, h - 1.0), 32)
    x_coords = np.linspace(0.0, max(0.0, w - 1.0), 32)
    y0 = np.floor(y_coords).astype(np.int32)
    x0 = np.floor(x_coords).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y_coords - y0)[:, None]
    wx = (x_coords - x0)[None, :]
    top = img[y0][:, x0] * (1.0 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1.0 - wx) + img[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def classify_gdt_cell_onnx(
    gray_img: np.ndarray | None,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> tuple[str, str, float] | None:
    """
    Klasifikuje výřez levé buňky GD&T rámečku přes gdt_classifier.onnx.
    Vrací (symbol, český_název, confidence) nebo None při nízké jistotě / třídě non_gdt.
    """
    session = _get_gdt_session()
    if session is None or gray_img is None:
        return None

    h_img, w_img = gray_img.shape
    ix0 = max(0, int(round(x0)))
    iy0 = max(0, int(round(y0)))
    ix1 = min(w_img, int(round(x1)))
    iy1 = min(h_img, int(round(y1)))
    if ix1 - ix0 < 6 or iy1 - iy0 < 6:
        return None

    patch = gray_img[iy0:iy1, ix0:ix1].astype(np.float32)
    inv = np.clip(255.0 - patch, 0.0, 255.0)

    ph, pw = inv.shape
    mx = max(1, int(round(pw * 0.13)))
    my = max(1, int(round(ph * 0.13)))
    inner = inv[my : ph - my, mx : pw - mx] if (pw - 2 * mx >= 6 and ph - 2 * my >= 6) else inv

    ih, iw = inner.shape
    side = max(ih, iw) + 4
    sq = np.zeros((side, side), dtype=np.float32)
    oy = (side - ih) // 2
    ox = (side - iw) // 2
    sq[oy : oy + ih, ox : ox + iw] = inner

    resized = _resize_bilinear_32(sq) / 255.0
    max_val = float(resized.max())
    if max_val < 0.08:
        return None
    resized = np.clip(resized / max_val, 0.0, 1.0)

    inp = resized[None, None, :, :].astype(np.float32)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: inp})[0][0]
    exp_l = np.exp(logits - np.max(logits))
    probs_all = exp_l / np.sum(exp_l)

    best_all = int(np.argmax(probs_all))
    # Pokud 28třídní model pozná jednoznačný CAD znak kóty (±, Ø, 0, 1, R...), nejde o GD&T buňku
    if best_all >= GDT_ONLY_COUNT and float(probs_all[best_all]) >= 0.60:
        return None

    gdt_logits = logits[:GDT_ONLY_COUNT]
    exp_g = np.exp(gdt_logits - np.max(gdt_logits))
    probs_g = exp_g / np.sum(exp_g)
    best_idx = int(np.argmax(probs_g))
    conf = float(probs_g[best_idx])
    cname, sym, cz_name = GDT_CLASSES[best_idx]
    if cname == "non_gdt" or conf < 0.50:
        return None
    return (sym, cz_name, conf)


def classify_cad_symbol_patch(
    patch_gray: np.ndarray | None,
    allowed_classes: tuple[str, ...] | None = None,
) -> tuple[str, str, float] | None:
    """
    Vizuální verifikátor jednoho narovnaného CAD glyfu (černý inkoust na bílém pozadí)
    pomocí rozšířeného 28třídního gdt_classifier.onnx se subset-softmaxem přes `allowed_classes`.
    Vrací (class_name, symbol, confidence) nebo None při starém 15třídním modelu / prázdném výřezu.
    """
    session = _get_gdt_session()
    if session is None or patch_gray is None or patch_gray.size == 0:
        return None
    ph, pw = patch_gray.shape[:2]
    if ph < 5 or pw < 4:
        return None

    inv = np.clip(255.0 - patch_gray.astype(np.float32), 0.0, 255.0)
    if int((inv > 45.0).sum()) < 4:
        return None
    # Zachováme měřítko glyfu vůči výšce řádku (stejný poměr okrajů jako při trénování 54/96)
    # a vycentrujeme inkoust horizontálně i vertikálně uvnitř čtverce
    ys, xs = np.where(inv > 45.0)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    tight = inv[y0:y1, x0:x1]
    th, tw = tight.shape
    ref = max(ph, tw, th)
    side = max(ref, int(round(max(th, tw) * 1.55))) + 4
    sq = np.zeros((side, side), dtype=np.float32)
    oy = (side - th) // 2
    ox = (side - tw) // 2
    sq[oy : oy + th, ox : ox + tw] = tight

    resized = _resize_bilinear_32(sq) / 255.0
    max_val = float(resized.max())
    if max_val < 0.08:
        return None
    resized = np.clip(resized / max_val, 0.0, 1.0)

    inp = resized[None, None, :, :].astype(np.float32)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: inp})[0][0]
    if len(logits) < len(GDT_CLASSES):
        return None

    if allowed_classes:
        idxs = [_CAD_CLASS_TO_INDEX[c] for c in allowed_classes if c in _CAD_CLASS_TO_INDEX]
        if not idxs:
            return None
        sub = np.array([logits[i] for i in idxs], dtype=np.float32)
        exp_s = np.exp(sub - np.max(sub))
        probs = exp_s / np.sum(exp_s)
        k = int(np.argmax(probs))
        best_idx = idxs[k]
        conf = float(probs[k])
    else:
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        best_idx = int(np.argmax(probs))
        conf = float(probs[best_idx])

    cname, sym, _ = GDT_CLASSES[best_idx]
    return (cname, sym, conf)


def _extract_upright_crop(
    img: np.ndarray | None,
    quad: list[tuple[float, float]],
    angle_deg: float,
    pad_u: float = 3.0,
    pad_v: float = 2.0,
) -> np.ndarray | None:
    """Vyřízne a narovná orientovaný čtyřúhelník libovolného úhlu (0°/270°/±45°/...) do vodorovného pruhu."""
    if img is None or _cv2 is None or len(quad) < 3:
        return None
    ux, uy, vx, vy = _span_uv_axes(angle_deg)
    u0, u1, v0, v1 = _project_pts_uv(quad, ux, uy, vx, vy)
    out_w = int(math.ceil((u1 - u0) + 2.0 * pad_u))
    out_h = int(math.ceil((v1 - v0) + 2.0 * pad_v))
    if out_w < 6 or out_h < 6 or out_w > 1800 or out_h > 400:
        return None
    ou0 = u0 - pad_u
    ov0 = v0 - pad_v
    # Inverzní afinní matice (cíl -> zdroj) pro cv2.WARP_INVERSE_MAP
    m_inv = np.array(
        [
            [ux, vx, ou0 * ux + ov0 * vx],
            [uy, vy, ou0 * uy + ov0 * vy],
        ],
        dtype=np.float32,
    )
    border_val = (255, 255, 255) if img.ndim == 3 else 255.0
    return _cv2.warpAffine(
        img,
        m_inv,
        (out_w, out_h),
        flags=_cv2.INTER_LINEAR | _cv2.WARP_INVERSE_MAP,
        borderMode=_cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def _find_ink_glyph_boxes(strip_gray: np.ndarray) -> list[tuple[int, int]]:
    """Vrátí seznam horizontálních intervalů (x0, x1) souvislých sloupců inkoustu v narovnaném pruhu."""
    if strip_gray is None or strip_gray.size == 0:
        return []
    sh, sw = strip_gray.shape[:2]
    # Ořízneme horní/dolní 1 px pro potlačení kótovací čáry na okraji pruhu
    y0 = 1 if sh >= 10 else 0
    y1 = sh - 1 if sh >= 10 else sh
    ink = (255.0 - strip_gray[y0:y1, :]) > 55.0
    # Vyfiltrujeme sloupce, kde je jen vodorovná linka u samého okraje
    col_has_ink = ink.sum(axis=0) >= max(1, int((y1 - y0) * 0.06))
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x in range(sw):
        if col_has_ink[x] and not in_run:
            start = x
            in_run = True
        elif not col_has_ink[x] and in_run:
            if x - start >= 2:
                runs.append((start, x))
            in_run = False
    if in_run and sw - start >= 2:
        runs.append((start, sw))
    return runs


def _verify_span_cad_symbols(span: "_RawSpan", gray_img: np.ndarray | None) -> "_RawSpan":
    """
    C2 vizuální verifikace problematických CAD glyfů pomocí 28třídního ONNX modelu:
    - '+0.3' -> '±0.3' pokud CNN na skutečných pixelech potvrdí 'plus_minus' (skutečné '+0.3' zůstane '+0.3'!)
    - '09' / '012' -> 'Ø9' / 'Ø12' pokud CNN na prvním znaku potvrdí přeškrtnutý 'diameter' (ne obyčejná '0')
    - 'A15' / 'A15 (2x)' -> 'R15' pokud CNN na prvním znaku potvrdí 'radius_r'
    """
    if gray_img is None or _get_gdt_session() is None or _cv2 is None:
        return span
    t = span.text.strip()
    if not t:
        return span

    # 1. Ověření '+0.x' (např. '44.8 +0.3' kde OCR přehlédlo spodní čárku u ±)
    m_plus_tol = re.match(r"^((?:\d+\s*×\s*)?(?:S?Ø|S?R|CR|□)?\s*(?:\d+(?:[.,]\d+)?|\.\d+))\s*\+\s*(\d+(?:[.,]\d+)?|\.\d+)(\s*\(.*\))?$", t)
    if m_plus_tol and span.source == "ocr":
        strip = _extract_upright_crop(gray_img, span.get_quad(), span.angle_deg, pad_u=3.0, pad_v=2.0)
        if strip is not None:
            runs = _find_ink_glyph_boxes(strip)
            # Znaménko '+'/'±' leží přibližně za nominálem; hledáme mezeru mezi nominálem a tolerancí
            if len(runs) >= 3:
                # Spočteme pozici znaků: hledáme skupinu za největší mezerou (nebo před posledními 2–3 glyfy tolerance)
                gaps = [(runs[k + 1][0] - runs[k][1], k + 1) for k in range(len(runs) - 1)]
                # Vybereme kandidátní indexy glyfu, kde může stát '+'/'±'
                best_gap_idx = max(gaps, key=lambda g: g[0])[1]
                cand_idxs = sorted({best_gap_idx, max(1, len(runs) - 4), max(1, len(runs) - 3)})
                for ci in cand_idxs:
                    if 0 < ci < len(runs) - 1:
                        gx0, gx1 = runs[ci]
                        patch = strip[:, max(0, gx0 - 2) : min(strip.shape[1], gx1 + 2)]
                        res = classify_cad_symbol_patch(
                            patch,
                            allowed_classes=("plus_minus", "plus", "minus", "equals", "one", "non_gdt"),
                        )
                        if res is not None and res[0] == "plus_minus" and res[2] >= 0.72:
                            tail = m_plus_tol.group(3) or ""
                            return dataclasses.replace(span, text=f"{m_plus_tol.group(1)} ±{m_plus_tol.group(2)}{tail}")

    # 2. Ověření úvodního '0' u krátkých čísel ('09', '08', '012') -> 'Ø9' jen pokud CNN vidí šikmé přeškrtnutí
    m_lead0 = re.match(r"^0([1-9]\d*(?:[.,]\d+)?(?:\s+.*)?)$", t)
    if m_lead0 and span.source == "ocr":
        strip = _extract_upright_crop(gray_img, span.get_quad(), span.angle_deg, pad_u=3.0, pad_v=2.0)
        if strip is not None:
            runs = _find_ink_glyph_boxes(strip)
            if runs:
                gx0, gx1 = runs[0]
                patch = strip[:, max(0, gx0 - 2) : min(strip.shape[1], gx1 + 2)]
                res = classify_cad_symbol_patch(
                    patch,
                    allowed_classes=("diameter", "zero", "one", "radius_r", "non_gdt"),
                )
                if res is not None and res[0] == "diameter" and res[2] >= 0.75:
                    return dataclasses.replace(span, text=f"Ø{m_lead0.group(1)}")

    # 3. Ověření 'A15' / 'A15 (2x)' -> 'R15' pokud první glyf je vizuálně 'R'
    m_leada = re.match(r"^A(\d+(?:[.,]\d+)?(?:\s*\(.*\))?)$", t)
    if m_leada and span.source == "ocr":
        strip = _extract_upright_crop(gray_img, span.get_quad(), span.angle_deg, pad_u=3.0, pad_v=2.0)
        if strip is not None:
            runs = _find_ink_glyph_boxes(strip)
            if runs:
                gx0, gx1 = runs[0]
                patch = strip[:, max(0, gx0 - 2) : min(strip.shape[1], gx1 + 2)]
                res = classify_cad_symbol_patch(
                    patch,
                    allowed_classes=("radius_r", "non_gdt"),
                )
                if res is not None and res[0] == "radius_r" and res[2] >= 0.78:
                    return dataclasses.replace(span, text=f"R{m_leada.group(1)}")

    # 4. Vizuální ověření dvou čísel oddělených mezerou v jednom spanu (křivkou kreslené '×' nebo '±' v PDF vektoru: '(2x) 3.5 3.5' / '44.8 0.3')
    m_two_nums = re.match(
        r"^(\(\s*\d+\s*[x×]\s*\)\s*)?(\d+(?:[.,]\d+)?)\s+(\d+(?:[.,]\d+)?)(\s*\(.*\))?$",
        t,
        re.IGNORECASE,
    )
    if m_two_nums:
        strip = _extract_upright_crop(gray_img, span.get_quad(), span.angle_deg, pad_u=3.0, pad_v=2.0)
        if strip is not None:
            runs = _find_ink_glyph_boxes(strip)
            if len(runs) >= 3:
                mid_x0 = int(strip.shape[1] * 0.25)
                mid_x1 = int(strip.shape[1] * 0.78)
                for gx0, gx1 in runs[1:-1]:
                    gc = 0.5 * (gx0 + gx1)
                    if not (mid_x0 <= gc <= mid_x1):
                        continue
                    patch = strip[:, max(0, gx0 - 2) : min(strip.shape[1], gx1 + 2)]
                    res = classify_cad_symbol_patch(
                        patch,
                        allowed_classes=("multiply", "plus_minus", "plus", "minus", "zero", "one", "non_gdt"),
                    )
                    if res is None:
                        continue
                    lead = m_two_nums.group(1) or ""
                    v1, v2 = m_two_nums.group(2), m_two_nums.group(3)
                    tail = m_two_nums.group(4) or ""
                    if res[0] == "multiply" and res[2] >= 0.72:
                        return dataclasses.replace(span, text=f"{lead}{v1}×{v2}{tail}")
                    if res[0] == "plus_minus" and res[2] >= 0.75:
                        return dataclasses.replace(span, text=f"{lead}{v1} ±{v2}{tail}")

    return span


def _rerecognize_merged_ocr_span(
    span: "_RawSpan",
    rgb_img: np.ndarray | None,
) -> "_RawSpan":
    """
    C1: Znovu rozpozná sloučený OCR box (např. rozříznuté '1.7 :' + '=0 .2') na jediném
    plnorozlišovacím narovnaném výřezu přes RapidOCR text_rec (~5 ms/box).
    """
    if rgb_img is None or span.source != "ocr" or _cv2 is None:
        return span
    ocr = _get_ocr_engine()
    if ocr is None or not hasattr(ocr, "text_rec"):
        return span
    crop = _extract_upright_crop(rgb_img, span.get_quad(), span.angle_deg, pad_u=6.0, pad_v=4.0)
    if crop is None or crop.shape[0] < 10 or crop.shape[1] < 12:
        return span
    try:
        rec_out, _ = ocr.text_rec([crop])
        if not rec_out:
            return span
        raw_txt, rec_score = str(rec_out[0][0]).strip(), float(rec_out[0][1])
    except Exception:
        return span
    if not raw_txt or rec_score < 0.78:
        return span
    norm_txt = normalize_cad_ocr_text(raw_txt)
    if not norm_txt:
        return span
    # Přijmeme výsledek jen pokud jde o validní kótu a buď opravuje nevalidní/slabý sloučený text,
    # nebo má vyšší jistotu a zachovává toleranci
    new_parsed = _parse_dimension_parts(norm_txt)
    if new_parsed is None:
        return span
    old_parsed = _parse_dimension_parts(span.text)
    if old_parsed is None:
        return dataclasses.replace(span, text=norm_txt, confidence=rec_score)
    old_has_tol = bool(old_parsed[2] or old_parsed[3])
    new_has_tol = bool(new_parsed[2] or new_parsed[3])
    if (new_has_tol and not old_has_tol) or (new_has_tol == old_has_tol and rec_score > span.confidence + 0.04):
        return dataclasses.replace(span, text=norm_txt, confidence=rec_score)
    return span


def _locate_gdt_symbol_cell(
    gray_img: np.ndarray | None,
    val_x0: float,
    val_cy: float,
    text_h: float,
) -> tuple[tuple[float, float, float, float] | None, bool]:
    """
    Najde v rastru přesné hranice levé buňky se symbolem GD&T (hledáním horní/dolní
    hrany rámečku a dvou svislých čar vlevo od textu tolerance).
    Vrací (box_4tuple_or_None, confirmed_by_frame_lines).
    """
    if gray_img is None:
        fh = text_h * 1.9
        x1 = val_x0 - 0.35 * text_h
        x0 = max(0.0, x1 - fh)
        return (x0, val_cy - fh * 0.5, x1, val_cy + fh * 0.5), False

    h_img, w_img = gray_img.shape
    ink = ((255.0 - gray_img) > 55.0).astype(np.float32)

    search_r = int(round(text_h * 1.55))
    y_min = max(0, int(round(val_cy - search_r)))
    y_max = min(h_img, int(round(val_cy + search_r)))
    x_probe0 = max(0, int(round(val_x0 - text_h * 0.3)))
    x_probe1 = min(w_img, int(round(val_x0 + text_h * 1.6)))
    if y_max - y_min < 6 or x_probe1 - x_probe0 < 4:
        return None, False

    row_prof = ink[y_min:y_max, x_probe0:x_probe1].mean(axis=1)
    mid = int(round(val_cy)) - y_min
    top_candidates = [y for y in range(0, max(1, mid - 2)) if row_prof[y] > 0.60]
    bot_candidates = [y for y in range(min(len(row_prof) - 1, mid + 3), len(row_prof)) if row_prof[y] > 0.60]
    if not top_candidates or not bot_candidates:
        fh = text_h * 1.9
        x1 = val_x0 - 0.35 * text_h
        x0 = max(0.0, x1 - fh)
        return (x0, val_cy - fh * 0.5, x1, val_cy + fh * 0.5), False

    fy0 = float(y_min + top_candidates[-1])
    fy1 = float(y_min + bot_candidates[0])
    fh = max(8.0, fy1 - fy0)
    iy0 = max(0, int(round(fy0 + 1)))
    iy1 = min(h_img, int(round(fy1)))
    if iy1 - iy0 < 6:
        return None, False

    scan_x0 = max(0, int(round(val_x0 - fh * 3.8)))
    scan_x1 = min(w_img, int(round(val_x0 + 3)))
    if scan_x1 - scan_x0 < 8:
        return None, False

    col_prof = ink[iy0:iy1, scan_x0:scan_x1].mean(axis=0)
    v_lines = [scan_x0 + idx for idx, v in enumerate(col_prof) if v > 0.68]
    clusters: list[list[int]] = []
    for x in v_lines:
        if not clusters or x > clusters[-1][-1] + 2:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    line_xs = [sum(c) / len(c) for c in clusters if c[0] <= val_x0 + 2.0]

    if len(line_xs) >= 2:
        div_x = line_xs[-1]
        left_x = line_xs[-2]
        cell_w = div_x - left_x
        if 0.62 * fh <= cell_w <= 1.70 * fh:
            return (left_x, fy0, div_x, fy1), True

    x1 = val_x0 - 0.35 * text_h
    x0 = max(0.0, x1 - fh)
    return (x0, fy0, x1, fy1), False


@dataclasses.dataclass
class RawOcrBox:
    """Surový OCR box pro tajný debug režim (Ctrl+D) — zachovává původní text, jistotu i průchod."""

    rect: tuple[float, float, float, float]  # (x, y, w, h)
    quad: list[tuple[float, float]]
    raw_text: str
    norm_text: str
    confidence: float
    pass_label: str  # "0°", "90°", "+45°", "-45°"
    status: str = "kept"  # "kept" | "low_conf" | "boilerplate" | "replaced" | "vector"


@dataclasses.dataclass
class DetectedDimension:
    uid: str
    rect: tuple[float, float, float, float]  # (x, y, w, h) v souřadnicích plátna (px)
    raw_text: str
    kind: str  # "dimension", "gdt", "thread", "surface", "chamfer"
    nominal: str
    tol_upper: str
    tol_lower: str
    zone: str
    angle_deg: float = 0.0
    source: str = "vector"
    confidence: float = 1.0
    spec: str = ""
    quad: list[tuple[float, float]] | None = None


@dataclasses.dataclass
class _RawSpan:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    angle_deg: float = 0.0
    source: str = "vector"
    confidence: float = 1.0
    spec: str = ""
    nx0: float = 0.0
    ny0: float = 0.0
    nx1: float = 0.0
    ny1: float = 0.0
    quad: list[tuple[float, float]] | None = None

    @property
    def w(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def h(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    def get_quad(self) -> list[tuple[float, float]]:
        if self.quad and len(self.quad) >= 3:
            return self.quad
        return [
            (self.x0, self.y0),
            (self.x1, self.y0),
            (self.x1, self.y1),
            (self.x0, self.y1),
        ]


# --- 2D orientovaná geometrie a průnik konvexních polygonů (čtyřúhelníků) ---

def _angle_diff_deg(a: float, b: float) -> float:
    """Nejkratší úhlová vzdálenost dvou orientací ve stupních (0 – 180)."""
    d = abs((a - b) % 360.0)
    return 360.0 - d if d > 180.0 else d


def _span_uv_axes(angle_deg: float) -> tuple[float, float, float, float]:
    """
    Jednotkové vektory lokální báze textu ve screen souřadnicích (Y dolů):
    - u = směr čtení zleva doprava (cos θ, sin θ)
    - v = kolmice směrem dolů k účaří (-sin θ, cos θ)
    """
    rad = math.radians(angle_deg)
    ux = math.cos(rad)
    uy = math.sin(rad)
    return ux, uy, -uy, ux


def _project_pts_uv(
    pts: list[tuple[float, float]],
    ux: float,
    uy: float,
    vx: float,
    vy: float,
) -> tuple[float, float, float, float]:
    us = [px * ux + py * uy for px, py in pts]
    vs = [px * vx + py * vy for px, py in pts]
    return min(us), max(us), min(vs), max(vs)


def _quad_from_uv(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    ux: float,
    uy: float,
    vx: float,
    vy: float,
) -> list[tuple[float, float]]:
    return [
        (u0 * ux + v0 * vx, u0 * uy + v0 * vy),
        (u1 * ux + v0 * vx, u1 * uy + v0 * vy),
        (u1 * ux + v1 * vx, u1 * uy + v1 * vy),
        (u0 * ux + v1 * vx, u0 * uy + v1 * vy),
    ]


def _merge_quads_oriented(
    a: _RawSpan,
    b: _RawSpan,
    angle_deg: float | None = None,
) -> tuple[float, float, float, float, list[tuple[float, float]]]:
    ang = a.angle_deg if angle_deg is None else angle_deg
    ux, uy, vx, vy = _span_uv_axes(ang)
    pts = a.get_quad() + b.get_quad()
    u0, u1, v0, v1 = _project_pts_uv(pts, ux, uy, vx, vy)
    quad = _quad_from_uv(u0, u1, v0, v1, ux, uy, vx, vy)
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    return min(xs), min(ys), max(xs), max(ys), quad


def _poly_signed_area(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def _ensure_ccw(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return list(reversed(pts)) if _poly_signed_area(pts) < 0.0 else list(pts)


def _clip_convex_polygons(
    subj: list[tuple[float, float]],
    clip: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland–Hodgman průnik dvou konvexních polygonů (bez externích závislostí)."""
    output = _ensure_ccw(subj)
    clip_ccw = _ensure_ccw(clip)
    if len(output) < 3 or len(clip_ccw) < 3:
        return []

    for i in range(len(clip_ccw)):
        cp1 = clip_ccw[i]
        cp2 = clip_ccw[(i + 1) % len(clip_ccw)]
        ex = cp2[0] - cp1[0]
        ey = cp2[1] - cp1[1]
        inp = output
        output = []
        if not inp:
            break
        s = inp[-1]
        s_in = ex * (s[1] - cp1[1]) - ey * (s[0] - cp1[0]) >= -1e-9
        for e in inp:
            e_in = ex * (e[1] - cp1[1]) - ey * (e[0] - cp1[0]) >= -1e-9
            if e_in:
                if not s_in:
                    dx = e[0] - s[0]
                    dy = e[1] - s[1]
                    denom = ex * dy - ey * dx
                    if abs(denom) > 1e-12:
                        t = (ex * (cp1[1] - s[1]) - ey * (cp1[0] - s[0])) / denom
                        output.append((s[0] + t * dx, s[1] + t * dy))
                output.append(e)
            elif s_in:
                dx = e[0] - s[0]
                dy = e[1] - s[1]
                denom = ex * dy - ey * dx
                if abs(denom) > 1e-12:
                    t = (ex * (cp1[1] - s[1]) - ey * (cp1[0] - s[0])) / denom
                    output.append((s[0] + t * dx, s[1] + t * dy))
            s = e
            s_in = e_in
    return output


def _quad_overlap_metrics(
    q1: list[tuple[float, float]],
    q2: list[tuple[float, float]],
) -> tuple[float, float, float, float, float, float]:
    """
    Přesný překryv dvou konvexních čtyřúhelníků.
    Vrací (iou, contain_min, contain_1_in_2, contain_2_in_1, area1, area2).
    """
    # Rychlý AABB reject před přesným ořezem polygonu
    x1s = [p[0] for p in q1]
    y1s = [p[1] for p in q1]
    x2s = [p[0] for p in q2]
    y2s = [p[1] for p in q2]
    a1 = abs(_poly_signed_area(q1))
    a2 = abs(_poly_signed_area(q2))
    if max(x1s) <= min(x2s) or max(x2s) <= min(x1s) or max(y1s) <= min(y2s) or max(y2s) <= min(y1s):
        return 0.0, 0.0, 0.0, 0.0, a1, a2
    inter_poly = _clip_convex_polygons(q1, q2)
    inter = abs(_poly_signed_area(inter_poly))
    if inter <= 1e-9:
        return 0.0, 0.0, 0.0, 0.0, a1, a2
    union = max(a1 + a2 - inter, 1e-6)
    c1 = inter / max(a1, 1e-6)
    c2 = inter / max(a2, 1e-6)
    return inter / union, max(c1, c2), c1, c2, a1, a2


def _det_quad(det: DetectedDimension) -> list[tuple[float, float]]:
    if det.quad and len(det.quad) >= 3:
        return det.quad
    x, y, w, h = det.rect
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


# Mapování CAD Symbol/PUA/Unicode znaků (AutoCAD, SolidWorks, Inventor, Creo, CATIA, PaddleOCR)
_CAD_CHAR_TRANSLATE = str.maketrans({
    "\uf0b1": "±",
    "\uf0c6": "Ø",
    "\uf0b0": "°",
    "\uf0b4": "×",
    "\uf0d7": "×",
    "\uf02d": "-",
    "\uf02b": "+",
    "\u2205": "Ø",  # ∅
    "\u2300": "Ø",  # ⌀
    "\u2349": "Ø",  # ⍉
    "\u00f8": "Ø",  # ø
    "\u03c6": "Ø",  # φ
    "\u03a6": "Ø",  # Φ
    "\u2212": "-",  # − (minus)
    "\u2013": "-",  # – (en-dash)
    "\u571f": "±",  # 土 (častý CJK omyl PaddleOCR pro ±)
})


def compute_iso_zone(nx: float, ny: float) -> str:
    """Vypočte zónu dle ISO 5457 (řádky A–F shora dolů, sloupce 1–8 zleva doprava)."""
    col = min(8, max(1, int(nx * 8.0) + 1))
    row_idx = min(5, max(0, int(ny * 6.0)))
    return f"{'ABCDEF'[row_idx]}{col}"


def normalize_cad_ocr_text(raw: str) -> str:
    """
    Opraví typické záměny rastrového OCR u strojírenských kót a tolerancí:
    - '4x 0 9 H13' / '4* O 9 H13' -> '4× Ø 9 H13'
    - '14 +0,1/Ø' / '14 +0,1/O' / '14 +0,1/' / '14+0,1/0' -> '14 +0,1/0'
    - '0 0,02' / 'O 0,02' -> 'Ø 0,02'
    - '10 J59' -> '10 JS9'
    """
    t = " ".join(raw.strip().translate(_CAD_CHAR_TRANSLATE).split())
    if not t:
        return ""

    # 0. AutoCAD řídicí sekvence (%%c -> Ø, %%p -> ±, %%d -> °)
    t = re.sub(r"%%[cC]", "Ø", t)
    t = re.sub(r"%%[pP]", "±", t)
    t = re.sub(r"%%[dD]", "°", t)

    # 1. Násobnost děr/prvků: '4x', '4X', '4*' na začátku -> '4×'
    t = re.sub(r"^(\d+)\s*[xX*]\s*", r"\1× ", t)

    # 1b. Odstranění mezery kolem desetinné tečky ('. 800' -> '.800', '73 .4' -> '73.4', 'R .250' -> 'R.250')
    t = re.sub(r"(^|[\sØR±+/(-])\.\s+(\d)", r"\1.\2", t)
    t = re.sub(r"(?<=\d)\s+\.(?=\d)", ".", t)
    t = re.sub(r"(^|×\s*)(S?R|CR)\s+(\.?\d)", r"\1\2\3", t)
    # 1c. Záměna '±' za '=' nebo '1'/'I'/'l'/'t' u CAD fontů ('=0.2' -> '±0.2', '36.7 =0.3' -> '36.7 ±0.3', '44.8 10.3' -> '44.8 ±0.3')
    t = re.sub(r"^=\s*(\d+(?:[.,]\d+)?|\.\d+)$", r"±\1", t)
    t = re.sub(r"(?<=\d)\s*=\s*(?=(?:0?[.,]\d+|\.\d+)(?:\s|$))", " ±", t)
    t = re.sub(r"(?<=\d)\s+[1Ilt]0([.,]\d+)(?=\s|$)", r" ±0\1", t)
    t = re.sub(r"(?<=\d)\s+[Ilt](\.\d+)(?=\s|$)", r" ±\1", t)
    # 1d. Očištění zbloudilé odkazové čáry / šumu nalepeného na okraj kóty ('/R15' -> 'R15', '1.7 :' -> '1.7', 'R15/' -> 'R15')
    # (Koncovou tečku '40.' ponecháváme až do parsování pro _merge_spans; '/' u '+0,1/' ponecháváme pro pravidlo 3)
    t = re.sub(r"^[|/\\—–_-]+(?=(?:S?R|CR|S?Ø|\d|\.\d))", "", t)
    t = re.sub(r"(?<=\d)\s*[,;:—–_\\|]+$", "", t)
    if not re.search(r"[+-]\s*(?:\d|\.\d)", t):
        t = re.sub(r"(?<=\d)\s*/+$", "", t)

    # 2. Značka průměru Ø zaměněná OCR za '0', 'O', 'o', 'Q', 'Φ', '⌀' před číslicí nebo ASME '.800'
    t = re.sub(r"(^|×\s*)[0OoQΦ⌀]\s+(?=\d)", r"\1Ø ", t)
    t = re.sub(r"(^|×\s*)[OoQΦ⌀]\s*(?=(?:\d|\.\d))", r"\1Ø ", t)
    # Pozor na 2místná čísla pozic/revizí ('01'..'09') -> převádíme jen 3+ znaková ('012') nebo s desetinnou/tolerancí ('09.5', '08 H7')
    t = re.sub(r"(^|×\s*)0(?=[1-9]\d+(?:\s|$)|[1-9][.,]\d|[1-9]\s+(?:[A-Za-z]{1,2}\d|[±+-]))", r"\1Ø ", t)

    # 3. Nula v asymetrické toleranci přeškrtnutá šrafováním nebo obrysovou čárou
    t = re.sub(r"([+-]?\s*(?:\d+(?:[.,]\d+)?|\.\d+)\s*/\s*0)[/\\|Il)]+(?=\s|$)", r"\1", t)
    t = re.sub(r"([+-]?\s*(?:\d+(?:[.,]\d+)?|\.\d+)\s*/\s*)[ØOoQDU(%)|Il/\\cCeG?]+(?=\s|$)", r"\g<1>0", t)
    t = re.sub(r"([+-]?\s*(?:\d+(?:[.,]\d+)?|\.\d+)\s*/)\s*$", r"\g<1>0", t)
    t = re.sub(r"(^|\s)[ØOoQDU](\s*/\s*[+-]?\s*(?:\d+(?:[.,]\d+)?|\.\d+))", r"\g<1>0\2", t)

    # 4. Častá záměna 'JS' -> 'J5' u tolerančního pole lícování (např. '10 J59' -> '10 JS9')
    t = re.sub(r"(\d\s*)J5(\d{1,2})\b", r"\1JS\2", t)

    # 4b. Odstranění svislé čáry přečtené mezi nominálem a znaménkem tolerance ('10|-0,05' -> '10 -0,05')
    t = re.sub(r"(\d)\s*[|Il]\s*([+-]\s*(?:\d|\.\d))", r"\1 \2", t)

    # 5. Oddělení přilepeného lícování ('10JS9' -> '10 JS9', 'Ø35H7' -> 'Ø 35 H7')
    t = re.sub(
        r"^(?:(\d+\s*×)\s*)?([ØR])?(\d+(?:[.,]\d+)?)\s*([A-Za-z]{1,2}\d{1,2}(?:/[A-Za-z]{1,2}\d{1,2})?)$",
        lambda m: " ".join(p for p in [m.group(1), m.group(2), m.group(3), m.group(4)] if p),
        t,
    )

    return " ".join(t.split())


_RE_GRID_LABEL = re.compile(r"^(?:[A-H]|[1-9]|1[0-6])$")
_RE_TITLEBLOCK_KW = re.compile(
    r"(?:ISO\s*2768|ISO\s*13715|ISO\s*7200|EN\s*10025|"
    r"Měřítko|Scale|Materiál|Material|Polotovar|Stock|Hmotnost|Mass|"
    r"Kreslil|Drawn|Schválil|Approved|Revize|Rev\.|Formát|Size|List|Sheet|"
    r"Název|Part\s*Title|Číslo\s*výkresu|Drawing\s*No|Tepelné|Povrchová|"
    r"Všeob\.|Gen\.\s*tol|Hrany\s*/\s*Edges|Drsnost\s*/\s*Surface|"
    r"^\d+\s*:\s*\d+$|^A[0-4]$|^\d+\s*/\s*\d+$)",
    re.IGNORECASE,
)
_RE_NOTE_LINE = re.compile(
    r"(?:TECHNICKÉ\s+POŽADAVKY|TECHNICAL\s+NOTES|GENERAL\s+NOTES|"
    r"^\d+\.\s+[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ]|^ŘEZ\s+[A-Z]|^SECTION\s+[A-Z]|^DETAIL\s+[A-Z])",
    re.IGNORECASE,
)


def _is_boilerplate(
    span: _RawSpan,
    filter_border: bool = True,
    filter_titleblock: bool = True,
    pre_merge: bool = True,
) -> bool:
    txt = span.text.strip()
    if not txt:
        return True

    ncx = 0.5 * (span.nx0 + span.nx1)
    ncy = 0.5 * (span.ny0 + span.ny1)

    if filter_border:
        in_border = ncx < 0.048 or ncx > 0.976 or ncy < 0.036 or ncy > 0.964
        if in_border and (_RE_GRID_LABEL.match(txt) or len(txt) <= 2):
            return True

    if filter_titleblock:
        in_tb_zone = ncx >= 0.58 and ncy >= 0.82
        if in_tb_zone:
            if _RE_TITLEBLOCK_KW.search(txt):
                return True
            # Svislé (90°/270°) a šikmé (±45°) kóty nejsou popisové pole razítka
            is_horizontal = min(_angle_diff_deg(span.angle_deg, 0.0), _angle_diff_deg(span.angle_deg, 180.0)) <= 20.0
            if is_horizontal and not pre_merge:
                # Po sloučení v _merge_spans ponecháme jednoznačné strojírenské kóty (tolerance, '(154.34)', Ø/R/M)
                has_cad_syntax = bool(
                    re.search(
                        r"[±Ø]|[+-]\s*(?:\d|\.\d)|^\(\s*\d+(?:[.,]\d+)?\s*\)$|^(?:S?R|M)\d",
                        txt,
                        re.IGNORECASE,
                    )
                )
                if not has_cad_syntax:
                    return True

    if _RE_NOTE_LINE.search(txt) or len(txt) > 32:
        return True

    return False


_DEC_NUM = r"(?:\d+(?:[.,]\d+)?|\.\d+)"
_RE_PREFIX_ONLY = re.compile(r"^(?:\d+\s*[x×]\s*)?(?:[Ø0OoQΦ⌀R□M]|S[ØR]|CR|\d+\s*[x×])$", re.IGNORECASE)
_RE_TOL_ONLY = re.compile(
    rf"^(?:[±]\s*{_DEC_NUM}|\+/?-\s*{_DEC_NUM}|"
    rf"[+-]\s*{_DEC_NUM}(?:\s*/\s*(?:[+-]?\s*(?:{_DEC_NUM}|[ØOoQDU(%)|Il/\\cCeG?]*))?)?)$"
)
_RE_GDT_VAL = re.compile(rf"^(?:(?:S?Ø|S?R)\s*)?(?:\d+[.,]\d+|\.\d+)(?:\s*[ⓂⓁⓅⒻ])?$")
_RE_DATUM_CELL = re.compile(r"^[A-Z](?:-[A-Z])?(?:\s*[ⓂⓁ])?$")


_RE_STACKABLE_DEV = re.compile(rf"^[+-]\s*{_DEC_NUM}$")
_RE_DEC_LEFT_INT = re.compile(r"^(?:(?:\d+\s*[x×]\s*)?(?:S?Ø|S?R|CR|□)?\s*)?\d+$", re.IGNORECASE)
_RE_DEC_LEFT_DOT = re.compile(r"^(?:(?:\d+\s*[x×]\s*)?(?:S?Ø|S?R|CR|□)?\s*)?\d+[.,]$", re.IGNORECASE)
_RE_DEC_RIGHT_DOT = re.compile(
    r"^[.,]\d+(?:\s*(?:±.*|[+-].*|°.*|\(.*\)|[A-Za-z]{1,2}\d{1,2}))?$"
)
_RE_DEC_RIGHT_DIGITS = re.compile(
    r"^\d+(?:\s*(?:±.*|[+-].*|°.*|\(.*\)|[A-Za-z]{1,2}\d{1,2}))?$"
)


def _is_tolerance_only(text: str) -> bool:
    t = text.strip()
    return bool(t) and bool(_RE_TOL_ONLY.match(t))


def _is_stackable_dev(text: str) -> bool:
    """Pouze jednostranná odchylka (+0.02, -0.01) nebo 0 – nikdy bilaterální ±0.6."""
    t = text.strip()
    return t in ("0", "O", "Ø") or bool(_RE_STACKABLE_DEV.match(t))


_RE_PAREN_QUAL_ONLY = re.compile(
    r"^\(\s*(?:\d+\s*[x×]|[x×]\s*\d+|\d+\s*(?:PLCS?\.?|PLACES?)|TYP\.?|REF\.?|MAX\.?|MIN\.?|BSC\.?|THRU|THROUGH)\s*\)$",
    re.IGNORECASE,
)
_RE_CHAMFER_CONT = re.compile(rf"^[x×]\s*{_DEC_NUM}(?:\s*°)?$", re.IGNORECASE)


def _has_decimal_dot_in_gap(
    left: _RawSpan,
    right: _RawSpan,
    gray_img: np.ndarray | None,
) -> bool:
    """
    Ověří v rastru podél lokální báze (u, v), zda v mezeře mezi '40' a '70' leží samostatná
    desetinná tečka na účaří (tmavý bod v dolní polovině výšky písma bez čáry v horní polovině).
    Funguje pro vodorovný, svislý i šikmý text.
    """
    if gray_img is None:
        return False
    h_img, w_img = gray_img.shape
    ux, uy, vx, vy = _span_uv_axes(left.angle_deg)
    lu0, lu1, lv0, lv1 = _project_pts_uv(left.get_quad(), ux, uy, vx, vy)
    ru0, ru1, rv0, rv1 = _project_pts_uv(right.get_quad(), ux, uy, vx, vy)
    gu0, gu1 = lu1 - 1.0, ru0 + 1.0
    gv0, gv1 = min(lv0, rv0), max(lv1, rv1)
    gw = gu1 - gu0
    gh = gv1 - gv0
    if gw < 3.0 or gh < 6.0:
        return False

    nu = max(4, min(32, int(round(gw))))
    nv = max(6, min(32, int(round(gh))))
    us = np.linspace(gu0, gu1, nu, dtype=np.float32)
    vs = np.linspace(gv0, gv1, nv, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    xs = np.round(uu * ux + vv * vx).astype(np.int32)
    ys = np.round(uu * uy + vv * vy).astype(np.int32)
    valid = (xs >= 0) & (xs < w_img) & (ys >= 0) & (ys < h_img)
    if not np.any(valid):
        return False
    xs_c = np.clip(xs, 0, w_img - 1)
    ys_c = np.clip(ys, 0, h_img - 1)
    patch = ((255.0 - gray_img[ys_c, xs_c]) > 55.0) & valid

    top_band = patch[: max(1, int(nv * 0.45)), :]
    bot_band = patch[int(nv * 0.48) :, :]
    if int(top_band.sum()) > max(1, int(0.015 * top_band.size)):
        return False
    bot_ink = int(bot_band.sum())
    if bot_ink < 2 or bot_ink > int(0.45 * bot_band.size):
        return False
    return True


def _merge_split_decimals(spans: list[_RawSpan], gray_img: np.ndarray | None) -> list[_RawSpan]:
    """
    Fáze 0b: Sloučí desetinné kóty rozdělené CAD mezerou kolem tečky v libovolném úhlu (u, v):
    - '40' + '.70' -> '40.70'
    - '40.' + '70' -> '40.70'
    - '40' + '.' + '70' -> '40.70'
    - '40' + '70' (s viditelnou tečkou na účaří v rastru) -> '40.70'
    """
    cur = list(spans)
    used_d = [False] * len(cur)
    step_dot: list[_RawSpan] = []
    for i, a in enumerate(cur):
        if used_d[i] or not _RE_DEC_LEFT_INT.match(a.text.strip()):
            continue
        ux, uy, vx, vy = _span_uv_axes(a.angle_deg)
        au0, au1, av0, av1 = _project_pts_uv(a.get_quad(), ux, uy, vx, vy)
        ah = max(1.0, av1 - av0)
        best_j = -1
        best_gap = 1e9
        for j, dot in enumerate(cur):
            if i == j or used_d[j] or dot.text.strip() not in (".", ","):
                continue
            du0, du1, dv0, dv1 = _project_pts_uv(dot.get_quad(), ux, uy, vx, vy)
            gap = du0 - au1
            dvc = 0.5 * (dv0 + dv1)
            if -0.20 * ah <= gap <= 0.95 * ah and av0 <= dvc <= av1 + 0.25 * ah:
                if gap < best_gap:
                    best_gap = gap
                    best_j = j
        if best_j != -1:
            dot = cur[best_j]
            used_d[i] = True
            used_d[best_j] = True
            mx0, my0, mx1, my1, mquad = _merge_quads_oriented(a, dot, a.angle_deg)
            step_dot.append(
                _RawSpan(
                    x0=mx0,
                    y0=my0,
                    x1=mx1,
                    y1=my1,
                    text=f"{a.text.strip()}{dot.text.strip()}",
                    angle_deg=a.angle_deg,
                    source=a.source,
                    confidence=a.confidence,
                    nx0=min(a.nx0, dot.nx0),
                    ny0=min(a.ny0, dot.ny0),
                    nx1=max(a.nx1, dot.nx1),
                    ny1=max(a.ny1, dot.ny1),
                    quad=mquad,
                )
            )
    for i, s in enumerate(cur):
        if not used_d[i]:
            step_dot.append(s)

    used_m = [False] * len(step_dot)
    out: list[_RawSpan] = []
    for i, a in enumerate(step_dot):
        if used_m[i]:
            continue
        ta = a.text.strip()
        is_int = bool(_RE_DEC_LEFT_INT.match(ta))
        is_dot = bool(_RE_DEC_LEFT_DOT.match(ta))
        if not (is_int or is_dot):
            continue
        ux, uy, vx, vy = _span_uv_axes(a.angle_deg)
        au0, au1, av0, av1 = _project_pts_uv(a.get_quad(), ux, uy, vx, vy)
        ah = max(1.0, av1 - av0)
        avc = 0.5 * (av0 + av1)
        best_j = -1
        best_gap = 1e9
        best_sep = ""
        for j, b in enumerate(step_dot):
            if i == j or used_m[j]:
                continue
            if _angle_diff_deg(a.angle_deg, b.angle_deg) > 22.0:
                continue
            tb = b.text.strip()
            sep = ""
            if is_int and _RE_DEC_RIGHT_DOT.match(tb):
                sep = ""
            elif is_dot and _RE_DEC_RIGHT_DIGITS.match(tb):
                sep = ""
            elif is_int and _RE_DEC_RIGHT_DIGITS.match(tb):
                sep = "."
            else:
                continue

            bu0, bu1, bv0, bv1 = _project_pts_uv(b.get_quad(), ux, uy, vx, vy)
            bh = max(1.0, bv1 - bv0)
            bvc = 0.5 * (bv0 + bv1)
            gap = bu0 - au1
            size_ref = max(ah, bh, 1.0)
            ratio = max(ah, bh) / max(1.0, min(ah, bh))
            aligned = (
                abs(avc - bvc) <= 0.45 * size_ref
                and ratio <= 1.85
                and (-0.20 * size_ref <= gap <= 1.35 * size_ref)
            )
            if not aligned:
                continue
            if sep == ".":
                if gap < 0.12 * size_ref or not _has_decimal_dot_in_gap(a, b, gray_img):
                    continue
            if gap < best_gap:
                best_gap = gap
                best_j = j
                best_sep = sep

        if best_j != -1:
            b = step_dot[best_j]
            used_m[i] = True
            used_m[best_j] = True
            mx0, my0, mx1, my1, mquad = _merge_quads_oriented(a, b, a.angle_deg)
            out.append(
                _RawSpan(
                    x0=mx0,
                    y0=my0,
                    x1=mx1,
                    y1=my1,
                    text=normalize_cad_ocr_text(f"{ta}{best_sep}{b.text.strip()}"),
                    angle_deg=a.angle_deg,
                    source=a.source,
                    confidence=min(a.confidence, b.confidence),
                    nx0=min(a.nx0, b.nx0),
                    ny0=min(a.ny0, b.ny0),
                    nx1=max(a.nx1, b.nx1),
                    ny1=max(a.ny1, b.ny1),
                    quad=mquad,
                )
            )
    for i, s in enumerate(step_dot):
        if not used_m[i]:
            out.append(s)
    return out


def _merge_inline_qualifiers_and_chamfers(
    spans: list[_RawSpan],
    gray_img: np.ndarray | None = None,
) -> list[_RawSpan]:
    """
    Fáze 0c: Sloučí na téže ose (u, v):
    - oddělené zkosení '3.5' + 'x' + '3.5' nebo '3.5' + '× 3.5' -> '3.5 × 3.5'
    - samostatné '(2x)' / '(TYP)' bezprostředně před nebo za kótou -> '(2x) R15' / 'R15 (2x)'
    """
    cur = list(spans)
    # 1. Samostatné 'x'/'×' + číslo -> '× 3.5'
    used_x = [False] * len(cur)
    step1: list[_RawSpan] = []
    for i, xsp in enumerate(cur):
        if used_x[i] or xsp.text.strip().lower() not in ("x", "×"):
            continue
        best_j = -1
        best_gap = 1e9
        for j, b in enumerate(cur):
            if i == j or used_x[j] or not re.match(rf"^{_DEC_NUM}(?:\s*°)?$", b.text.strip()):
                continue
            ux, uy, vx, vy = _span_uv_axes(b.angle_deg)
            xu0, xu1, xv0, xv1 = _project_pts_uv(xsp.get_quad(), ux, uy, vx, vy)
            bu0, bu1, bv0, bv1 = _project_pts_uv(b.get_quad(), ux, uy, vx, vy)
            bh = max(1.0, bv1 - bv0)
            gap = bu0 - xu1
            dv = abs(0.5 * (xv0 + xv1) - 0.5 * (bv0 + bv1))
            if -0.25 * bh <= gap <= 1.45 * bh and dv <= 0.55 * bh and gap < best_gap:
                best_gap = gap
                best_j = j
        if best_j != -1:
            b = cur[best_j]
            used_x[i] = True
            used_x[best_j] = True
            mx0, my0, mx1, my1, mquad = _merge_quads_oriented(xsp, b, b.angle_deg)
            step1.append(
                _RawSpan(
                    x0=mx0, y0=my0, x1=mx1, y1=my1,
                    text=f"× {b.text.strip()}",
                    angle_deg=b.angle_deg, source=b.source,
                    confidence=min(xsp.confidence, b.confidence),
                    nx0=min(xsp.nx0, b.nx0), ny0=min(xsp.ny0, b.ny0),
                    nx1=max(xsp.nx1, b.nx1), ny1=max(xsp.ny1, b.ny1),
                    quad=mquad,
                )
            )
    for i, s in enumerate(cur):
        if not used_x[i]:
            step1.append(s)

    # 2. Číslo + '× 3.5' / '× 45°' -> '3.5 × 3.5'
    used_c = [False] * len(step1)
    step2: list[_RawSpan] = []
    for i, a in enumerate(step1):
        if used_c[i] or not re.match(rf"^(?:\(\s*\d+\s*[x×]\s*\)\s*)?{_DEC_NUM}$", a.text.strip(), re.IGNORECASE):
            continue
        ux, uy, vx, vy = _span_uv_axes(a.angle_deg)
        au0, au1, av0, av1 = _project_pts_uv(a.get_quad(), ux, uy, vx, vy)
        ah = max(1.0, av1 - av0)
        avc = 0.5 * (av0 + av1)
        best_j = -1
        best_gap = 1e9
        for j, b in enumerate(step1):
            if i == j or used_c[j] or not _RE_CHAMFER_CONT.match(b.text.strip()):
                continue
            if _angle_diff_deg(a.angle_deg, b.angle_deg) > 22.0:
                continue
            bu0, bu1, bv0, bv1 = _project_pts_uv(b.get_quad(), ux, uy, vx, vy)
            bh = max(1.0, bv1 - bv0)
            size_ref = max(ah, bh, 1.0)
            gap = bu0 - au1
            dv = abs(avc - 0.5 * (bv0 + bv1))
            if -0.25 * size_ref <= gap <= 1.45 * size_ref and dv <= 0.55 * size_ref and gap < best_gap:
                best_gap = gap
                best_j = j
        if best_j != -1:
            b = step1[best_j]
            used_c[i] = True
            used_c[best_j] = True
            mx0, my0, mx1, my1, mquad = _merge_quads_oriented(a, b, a.angle_deg)
            step2.append(
                _RawSpan(
                    x0=mx0, y0=my0, x1=mx1, y1=my1,
                    text=normalize_cad_ocr_text(f"{a.text.strip()} {b.text.strip()}"),
                    angle_deg=a.angle_deg, source=a.source,
                    confidence=min(a.confidence, b.confidence),
                    nx0=min(a.nx0, b.nx0), ny0=min(a.ny0, b.ny0),
                    nx1=max(a.nx1, b.nx1), ny1=max(a.ny1, b.ny1),
                    quad=mquad,
                )
            )
    for i, s in enumerate(step1):
        if not used_c[i]:
            step2.append(s)

    # 3. Samostatné '(2x)' / '(TYP)' bezprostředně před nebo za číselnou kótou
    used_q = [False] * len(step2)
    out: list[_RawSpan] = []
    for i, q in enumerate(step2):
        if used_q[i] or not _RE_PAREN_QUAL_ONLY.match(q.text.strip()):
            continue
        best_j = -1
        best_gap = 1e9
        best_pos = ""  # "before" | "after"
        for j, d in enumerate(step2):
            if i == j or used_q[j] or _RE_PAREN_QUAL_ONLY.match(d.text.strip()) or _is_tolerance_only(d.text):
                continue
            if not re.search(r"\d", d.text):
                continue
            if _angle_diff_deg(q.angle_deg, d.angle_deg) > 22.0:
                continue
            ux, uy, vx, vy = _span_uv_axes(d.angle_deg)
            qu0, qu1, qv0, qv1 = _project_pts_uv(q.get_quad(), ux, uy, vx, vy)
            du0, du1, dv0, dv1 = _project_pts_uv(d.get_quad(), ux, uy, vx, vy)
            size_ref = max(qv1 - qv0, dv1 - dv0, 1.0)
            dv = abs(0.5 * (qv0 + qv1) - 0.5 * (dv0 + dv1))
            if dv > 0.60 * size_ref:
                continue
            gap_before = du0 - qu1
            gap_after = qu0 - du1
            if -0.30 * size_ref <= gap_before <= 1.50 * size_ref and abs(gap_before) < best_gap:
                best_gap = abs(gap_before)
                best_j = j
                best_pos = "before"
            elif -0.30 * size_ref <= gap_after <= 1.50 * size_ref and abs(gap_after) < best_gap:
                best_gap = abs(gap_after)
                best_j = j
                best_pos = "after"
        if best_j != -1:
            d = step2[best_j]
            used_q[i] = True
            used_q[best_j] = True
            mx0, my0, mx1, my1, mquad = _merge_quads_oriented(d, q, d.angle_deg)
            merged_t = f"{q.text.strip()} {d.text.strip()}" if best_pos == "before" else f"{d.text.strip()} {q.text.strip()}"
            out.append(
                _RawSpan(
                    x0=mx0, y0=my0, x1=mx1, y1=my1,
                    text=normalize_cad_ocr_text(merged_t),
                    angle_deg=d.angle_deg, source=d.source,
                    confidence=min(q.confidence, d.confidence),
                    nx0=min(q.nx0, d.nx0), ny0=min(q.ny0, d.ny0),
                    nx1=max(q.nx1, d.nx1), ny1=max(q.ny1, d.ny1),
                    quad=mquad,
                )
            )
    for i, s in enumerate(step2):
        if not used_q[i]:
            out.append(s)

    # 4. C2 vizuální ověření křivkového symbolu ('×' nebo '±') v mezeře mezi dvěma sousedními čísly
    if gray_img is not None and _get_gdt_session() is not None and _cv2 is not None:
        used_g = [False] * len(out)
        out2: list[_RawSpan] = []
        for i, a in enumerate(out):
            if used_g[i]:
                continue
            ta = a.text.strip()
            if not re.match(rf"^(?:\(\s*\d+\s*[x×]\s*\)\s*)?{_DEC_NUM}$", ta, re.IGNORECASE):
                continue
            ux, uy, vx, vy = _span_uv_axes(a.angle_deg)
            au0, au1, av0, av1 = _project_pts_uv(a.get_quad(), ux, uy, vx, vy)
            ah = max(1.0, av1 - av0)
            avc = 0.5 * (av0 + av1)
            best_j = -1
            best_gap = 1e9
            best_sym = ""
            for j, b in enumerate(out):
                if i == j or used_g[j]:
                    continue
                if _angle_diff_deg(a.angle_deg, b.angle_deg) > 18.0:
                    continue
                tb = b.text.strip()
                if not re.match(rf"^{_DEC_NUM}(?:\s*°)?(?:\s*\(.*\))?$", tb):
                    continue
                bu0, bu1, bv0, bv1 = _project_pts_uv(b.get_quad(), ux, uy, vx, vy)
                bh = max(1.0, bv1 - bv0)
                size_ref = max(ah, bh, 1.0)
                gap_u = bu0 - au1
                dv = abs(avc - 0.5 * (bv0 + bv1))
                if not (0.28 * size_ref <= gap_u <= 1.85 * size_ref and dv <= 0.55 * size_ref):
                    continue
                gap_quad = _quad_from_uv(au1, bu0, min(av0, bv0), max(av1, bv1), ux, uy, vx, vy)
                gap_crop = _extract_upright_crop(gray_img, gap_quad, a.angle_deg, pad_u=2.0, pad_v=2.0)
                res = classify_cad_symbol_patch(
                    gap_crop,
                    allowed_classes=("multiply", "plus_minus", "plus", "minus", "equals", "non_gdt"),
                )
                if res is None:
                    continue
                if res[0] == "multiply" and res[2] >= 0.72 and gap_u < best_gap:
                    best_gap = gap_u
                    best_j = j
                    best_sym = "×"
                elif res[0] == "plus_minus" and res[2] >= 0.75 and gap_u < best_gap:
                    best_gap = gap_u
                    best_j = j
                    best_sym = "±"
            if best_j != -1:
                b = out[best_j]
                used_g[i] = True
                used_g[best_j] = True
                mx0, my0, mx1, my1, mquad = _merge_quads_oriented(a, b, a.angle_deg)
                merged_t = f"{ta}×{b.text.strip()}" if best_sym == "×" else f"{ta} ±{b.text.strip()}"
                out2.append(
                    _RawSpan(
                        x0=mx0, y0=my0, x1=mx1, y1=my1,
                        text=normalize_cad_ocr_text(merged_t),
                        angle_deg=a.angle_deg, source=a.source,
                        confidence=min(a.confidence, b.confidence),
                        nx0=min(a.nx0, b.nx0), ny0=min(a.ny0, b.ny0),
                        nx1=max(a.nx1, b.nx1), ny1=max(a.ny1, b.ny1),
                        quad=mquad,
                    )
                )
        for i, s in enumerate(out):
            if not used_g[i]:
                out2.append(s)
        return out2

    return out


def _merge_spans(
    spans: list[_RawSpan],
    gray_img: np.ndarray | None = None,
    rgb_img: np.ndarray | None = None,
) -> list[_RawSpan]:
    """Sloučí oddělené prefixy (Ø/R/M), desetinné části, zkosení/(2x), tolerance nad sebou, připojí tolerance k nejbližšímu nominálu a složí GD&T rámečky."""
    if not spans:
        return []

    # Fáze 0: Spojení samostatného prefixu ('Ø', '0', 'O', 'R', 'M', '4×') se sousední číslicí v bázi (u, v)
    used0 = [False] * len(spans)
    stage0: list[_RawSpan] = []

    for i, pref in enumerate(spans):
        if used0[i]:
            continue
        pt = pref.text.strip()
        if not _RE_PREFIX_ONLY.match(pt):
            continue

        best_j = -1
        best_gap = 1e9
        for j, num in enumerate(spans):
            if i == j or used0[j]:
                continue
            nt = num.text.strip()
            if not re.match(r"^(?:\d|\.\d|R\.?\d|Ø\.?\d)", nt):
                continue

            ux, uy, vx, vy = _span_uv_axes(num.angle_deg)
            pu0, pu1, pv0, pv1 = _project_pts_uv(pref.get_quad(), ux, uy, vx, vy)
            nu0, nu1, nv0, nv1 = _project_pts_uv(num.get_quad(), ux, uy, vx, vy)
            size_ref = max(pv1 - pv0, nv1 - nv0, 1.0)
            gap_u = nu0 - pu1
            dv = abs(0.5 * (pv0 + pv1) - 0.5 * (nv0 + nv1))
            if -0.35 * size_ref <= gap_u <= 1.35 * size_ref and dv <= 0.65 * size_ref:
                if abs(gap_u) < best_gap:
                    best_gap = abs(gap_u)
                    best_j = j

        if best_j != -1:
            num = spans[best_j]
            used0[i] = True
            used0[best_j] = True
            norm_pref = "Ø" if pt in ("0", "O", "o", "Q", "Φ", "⌀", "φ", "ø", "∅", "⍉") else pt
            sep = "" if norm_pref.upper() in ("M", "R", "SR", "CR", "Ø", "SØ") else " "
            merged_txt = normalize_cad_ocr_text(f"{norm_pref}{sep}{num.text.strip()}")
            mx0, my0, mx1, my1, mquad = _merge_quads_oriented(pref, num, num.angle_deg)
            stage0.append(
                _RawSpan(
                    x0=mx0,
                    y0=my0,
                    x1=mx1,
                    y1=my1,
                    text=merged_txt,
                    angle_deg=num.angle_deg,
                    source=num.source,
                    confidence=min(pref.confidence, num.confidence),
                    nx0=min(pref.nx0, num.nx0),
                    ny0=min(pref.ny0, num.ny0),
                    nx1=max(pref.nx1, num.nx1),
                    ny1=max(pref.ny1, num.ny1),
                    quad=mquad,
                )
            )

    for i, s in enumerate(spans):
        if not used0[i]:
            stage0.append(s)

    # Fáze 0b: Sloučení rozdělených desetinných kót ('40' + '.70', '40.' + '70', '40' + tečka + '70')
    stage0 = _merge_split_decimals(stage0, gray_img=gray_img)

    # Fáze 0c: Sloučení rozdělených zkosení ('3.5' + 'x' + '3.5'), křivkových '×'/'±' a kvalifikátorů ('(2x)' + 'R15')
    stage0 = _merge_inline_qualifiers_and_chamfers(stage0, gray_img=gray_img)

    used = [False] * len(stage0)
    merged_stage1: list[_RawSpan] = []

    # Fáze 1: Párování horní a dolní odchylky nad sebou (+0,02 / -0,01) v libovolném úhlu (u, v) – nikdy ne ±0,6 nad ±0,8!
    for i, a in enumerate(stage0):
        if used[i] or not _is_stackable_dev(a.text):
            continue
        ux, uy, vx, vy = _span_uv_axes(a.angle_deg)
        au0, au1, av0, av1 = _project_pts_uv(a.get_quad(), ux, uy, vx, vy)
        aw = max(1.0, au1 - au0)
        ah = max(1.0, av1 - av0)
        auc = 0.5 * (au0 + au1)
        best_j = -1
        best_dist = 1e9
        for j, b in enumerate(stage0):
            if i == j or used[j] or not _is_stackable_dev(b.text):
                continue
            if a.text.strip() in ("0", "O", "Ø") and b.text.strip() in ("0", "O", "Ø"):
                continue
            if _angle_diff_deg(a.angle_deg, b.angle_deg) > 22.0:
                continue
            bu0, bu1, bv0, bv1 = _project_pts_uv(b.get_quad(), ux, uy, vx, vy)
            bw = max(1.0, bu1 - bu0)
            bh = max(1.0, bv1 - bv0)
            gap_v = bv0 - av1
            du = abs(auc - 0.5 * (bu0 + bu1))
            if -0.25 * ah <= gap_v <= 1.25 * max(ah, bh) and du <= 0.95 * max(aw, bw):
                if gap_v < best_dist:
                    best_dist = gap_v
                    best_j = j

        if best_j != -1:
            b = stage0[best_j]
            used[i] = True
            used[best_j] = True
            ta = "0" if a.text.strip() in ("O", "Ø") else a.text.strip()
            tb = "0" if b.text.strip() in ("O", "Ø") else b.text.strip()
            mx0, my0, mx1, my1, mquad = _merge_quads_oriented(a, b, a.angle_deg)
            merged_stage1.append(
                _RawSpan(
                    x0=mx0,
                    y0=my0,
                    x1=mx1,
                    y1=my1,
                    text=f"{ta}/{tb}",
                    angle_deg=a.angle_deg,
                    source=a.source,
                    confidence=min(a.confidence, b.confidence),
                    nx0=min(a.nx0, b.nx0),
                    ny0=min(a.ny0, b.ny0),
                    nx1=max(a.nx1, b.nx1),
                    ny1=max(a.ny1, b.ny1),
                    quad=mquad,
                )
            )

    for i, s in enumerate(stage0):
        if not used[i]:
            merged_stage1.append(s)

    # Fáze 2: Přiřazení každé tolerance k jejímu JEDINÉMU nejbližšímu nominálu na společné ose (u, v)
    nom_attachments: dict[int, list[int]] = {}
    used_tols: set[int] = set()
    for j, tol in enumerate(merged_stage1):
        if not _is_tolerance_only(tol.text):
            continue
        best_i = -1
        best_score = 1e9
        for i, nom in enumerate(merged_stage1):
            if i == j or _is_tolerance_only(nom.text):
                continue
            if not re.search(r"\d", nom.text):
                continue
            if _angle_diff_deg(nom.angle_deg, tol.angle_deg) > 22.0:
                continue
            ux, uy, vx, vy = _span_uv_axes(nom.angle_deg)
            nu0, nu1, nv0, nv1 = _project_pts_uv(nom.get_quad(), ux, uy, vx, vy)
            tu0, tu1, tv0, tv1 = _project_pts_uv(tol.get_quad(), ux, uy, vx, vy)
            nh = max(1.0, nv1 - nv0)
            th = max(1.0, tv1 - tv0)
            size_ref = max(nh, th, 1.0)
            gap_u = tu0 - nu1
            dv = abs(0.5 * (tv0 + tv1) - 0.5 * (nv0 + nv1))
            if (
                0.5 * (tu0 + tu1) > 0.5 * (nu0 + nu1)
                and -0.55 * nh <= gap_u <= 2.4 * size_ref
                and dv <= 0.85 * size_ref
            ):
                sc = abs(gap_u) + 0.5 * dv
                if sc < best_score:
                    best_score = sc
                    best_i = i
        if best_i != -1:
            nom_attachments.setdefault(best_i, []).append(j)
            used_tols.add(j)

    merged_stage2: list[_RawSpan] = []
    for i, nom in enumerate(merged_stage1):
        if i in used_tols:
            continue
        attached = nom_attachments.get(i)
        if attached:
            ux, uy, vx, vy = _span_uv_axes(nom.angle_deg)
            # Seřadíme připojené odchylky podél kolmice v (horní před dolní)
            attached_sorted = sorted(
                attached,
                key=lambda idx: _project_pts_uv(merged_stage1[idx].get_quad(), ux, uy, vx, vy)[2],
            )
            pts_all = list(nom.get_quad())
            nx0, ny0, nx1, ny1 = nom.nx0, nom.ny0, nom.nx1, nom.ny1
            conf = nom.confidence
            tol_texts = []
            for j in attached_sorted:
                t = merged_stage1[j]
                pts_all.extend(t.get_quad())
                nx0, ny0 = min(nx0, t.nx0), min(ny0, t.ny0)
                nx1, ny1 = max(nx1, t.nx1), max(ny1, t.ny1)
                conf = min(conf, t.confidence)
                tol_texts.append(t.text.strip())
            u0, u1, v0, v1 = _project_pts_uv(pts_all, ux, uy, vx, vy)
            mquad = _quad_from_uv(u0, u1, v0, v1, ux, uy, vx, vy)
            xs = [p[0] for p in mquad]
            ys = [p[1] for p in mquad]
            combined_tol = "/".join(tol_texts)
            merged_sp = _RawSpan(
                x0=min(xs),
                y0=min(ys),
                x1=max(xs),
                y1=max(ys),
                text=normalize_cad_ocr_text(f"{nom.text.strip()} {combined_tol}"),
                angle_deg=nom.angle_deg,
                source=nom.source,
                confidence=conf,
                nx0=nx0,
                ny0=ny0,
                nx1=nx1,
                ny1=ny1,
                quad=mquad,
            )
            if rgb_img is not None and nom.source == "ocr":
                merged_sp = _rerecognize_merged_ocr_span(merged_sp, rgb_img)
            merged_stage2.append(merged_sp)
        else:
            merged_stage2.append(nom)

    # Fáze 3: Sloučení buněk GD&T rámečků (včetně více základen A|B|C i tolerancí tvaru bez základny)
    used3 = [False] * len(merged_stage2)
    gdt_spans: list[_RawSpan] = []

    for i, a in enumerate(merged_stage2):
        if used3[i]:
            continue
        txt_a = a.text.strip()
        if _RE_GDT_VAL.match(txt_a):
            datum_indices: list[int] = []
            cursor_x1 = a.x1
            while True:
                best_dat = -1
                best_gap = 1e9
                for j, b in enumerate(merged_stage2):
                    if i == j or used3[j] or j in datum_indices:
                        continue
                    if _RE_DATUM_CELL.match(b.text.strip()):
                        gap_x = b.x0 - cursor_x1
                        dy = abs(b.cy - a.cy)
                        if 0 <= gap_x <= 3.4 * a.h and dy <= 0.55 * a.h and gap_x < best_gap:
                            best_gap = gap_x
                            best_dat = j
                if best_dat == -1:
                    break
                datum_indices.append(best_dat)
                cursor_x1 = merged_stage2[best_dat].x1

            cell_box, frame_confirmed = _locate_gdt_symbol_cell(gray_img, a.x0, a.cy, a.h)
            is_gdt_candidate = bool(datum_indices) or frame_confirmed

            if is_gdt_candidate and cell_box is not None:
                sym_cell_x0, frame_y0, sym_cell_x1, frame_y1 = cell_box
                sym_str = ""
                sym_span_idx = -1
                noise_span_indices: list[int] = []

                for j, s_left in enumerate(merged_stage2):
                    if i == j or used3[j] or j in datum_indices:
                        continue
                    st = s_left.text.strip()
                    in_left_zone = (
                        abs(s_left.cy - a.cy) <= 0.65 * a.h
                        and -0.4 * a.h <= (a.x0 - s_left.x1) <= 3.8 * a.h
                    )
                    if not in_left_zone:
                        continue
                    if st in _UNICODE_GDT_MAP:
                        sym_str, _ = _UNICODE_GDT_MAP[st]
                        sym_span_idx = j
                        sym_cell_x0 = min(sym_cell_x0, s_left.x0)
                        break
                    if st in _OCR_GDT_NOISE_TOKENS:
                        noise_span_indices.append(j)
                        sym_cell_x0 = min(sym_cell_x0, s_left.x0 - 0.25 * a.h)

                onnx_conf = 1.0
                if not sym_str:
                    pred = classify_gdt_cell_onnx(gray_img, sym_cell_x0, frame_y0, sym_cell_x1, frame_y1)
                    if pred is not None:
                        sym_str, _, onnx_conf = pred

                if not datum_indices and not sym_str:
                    continue

                used3[i] = True
                if sym_span_idx != -1:
                    used3[sym_span_idx] = True
                for nj in noise_span_indices:
                    used3[nj] = True

                x0, y0, x1, y1 = sym_cell_x0, frame_y0, a.x1, frame_y1
                nx0, ny0, nx1, ny1 = a.nx0, a.ny0, a.nx1, a.ny1
                conf = min(a.confidence, onnx_conf)
                datums_txt = []
                for dj in datum_indices:
                    b = merged_stage2[dj]
                    used3[dj] = True
                    x1 = max(x1, b.x1 + 0.35 * b.h)
                    y0 = min(y0, b.y0 - 0.15 * a.h)
                    y1 = max(y1, b.y1 + 0.15 * a.h)
                    nx0, ny0 = min(nx0, b.nx0), min(ny0, b.ny0)
                    nx1, ny1 = max(nx1, b.nx1), max(ny1, b.ny1)
                    conf = min(conf, b.confidence)
                    datums_txt.append(b.text.strip())

                prefix = f"GD&T {sym_str}" if sym_str else "GD&T"
                datum_part = f" [{'|'.join(datums_txt)}]" if datums_txt else ""
                gdt_spans.append(
                    _RawSpan(
                        x0=max(0.0, x0),
                        y0=max(0.0, y0),
                        x1=x1,
                        y1=y1,
                        text=f"{prefix} {txt_a}{datum_part}",
                        angle_deg=a.angle_deg,
                        source=a.source,
                        confidence=conf,
                        nx0=nx0,
                        ny0=ny0,
                        nx1=nx1,
                        ny1=ny1,
                    )
                )

    final_spans: list[_RawSpan] = list(gdt_spans)
    for i, a in enumerate(merged_stage2):
        if not used3[i]:
            final_spans.append(a)

    return final_spans


_RE_GDT_CHARS = re.compile(r"[⏤⏥○⌭⌒⌓∥⊥∠⌖◎⌯↗⌰]|^GD&T\b")
_RE_GDT_PARSE = re.compile(
    r"^GD&T\s*(?P<sym>[⏤⏥○⌭⌒⌓∥⊥∠⌖◎⌯↗⌰])?\s*(?P<tol>.+?)(?:\s*\[(?P<dat>[^\]]+)\])?$"
)
_RE_SURFACE = re.compile(rf"^(?:R[azq]\s*{_DEC_NUM}|N\d{{1,2}})$", re.IGNORECASE)
_RE_THREAD = re.compile(
    r'^(?:\d+\s*[x×]\s*)?(?:'
    r'M\d+(?:[.,]\d+)?(?:\s*[x×]\s*\d+(?:[.,]\d+)?)?(?:\s*[-–]\s*\d+[A-Za-z]\d?[A-Za-z]?)?|'
    r'G\s*\d+(?:/\d+)?"?|'
    r'Tr\s*\d+.*|'
    r'(?:#?\d{1,2}|\d+/\d+|\.\d+|\d+\.\d+)\s*[-–]\s*\d{1,2}\s*(?:UNC|UNF|UNEF|UN|NPT|NPTF)(?:\s*[-–]\s*\d[AB])?'
    r')$',
    re.IGNORECASE,
)
_RE_CHAMFER = re.compile(
    rf"^(?:{_DEC_NUM}\s*[x×]\s*(?:45°?|(?:[1-8]?\d(?:\.\d+)?°))|C\s*{_DEC_NUM})$",
    re.IGNORECASE,
)
_RE_CHAMFER_LEGS = re.compile(
    rf"^(?P<v1>{_DEC_NUM})\s*[x×]\s*(?P<v2>{_DEC_NUM})$",
    re.IGNORECASE,
)
_RE_HOLE_FEATURE = re.compile(
    rf"^(?:\d+\s*[x×]\s*)?(?:[⌴⌵↧]|(?:S?Ø|M)\s*{_DEC_NUM}(?:\s*[x×]\s*{_DEC_NUM})?\s*(?:[↧⌴⌵]|DEPTH)).*{_DEC_NUM}.*$",
    re.IGNORECASE,
)

_RE_BILATERAL = re.compile(
    rf"^(?P<nom>.+?)\s*(?:[±]|\+/?-)\s*(?P<val>{_DEC_NUM}(?:°\d+'?)?)$"
)
_RE_ASYM_SIGNED = re.compile(
    rf"^(?P<nom>.+?)\s*(?P<up>[+-]\s*{_DEC_NUM})\s*/\s*(?P<lo>[+-]?\s*{_DEC_NUM})$"
)
_RE_ASYM_SPACED = re.compile(
    rf"^(?P<nom>.+?)\s+(?P<up>[+-]?\s*{_DEC_NUM})\s*/\s*(?P<lo>[+-]?\s*{_DEC_NUM})$"
)
_RE_SINGLE_DEV = re.compile(
    rf"^(?P<nom>.+?)\s*(?P<dev>[+-]\s*{_DEC_NUM})$"
)
_RE_ISO_FIT = re.compile(
    rf"^(?P<nom>(?:\d+\s*[x×]\s*)?(?:S?Ø|S?R|CR)?\s*{_DEC_NUM})\s*(?P<fit>[A-Za-z]{{1,2}}\d{{1,2}}(?:/[A-Za-z]{{1,2}}\d{{1,2}})?)$"
)
_RE_PLAIN_DIM = re.compile(
    rf"^\(?(?:\d+\s*[x×]\s*)?(?:S?Ø|S?R|CR|□)?\s*{_DEC_NUM}(?:\s*°(?:\s*\(\d+°\))?)?(?:\s*(?:MAX|MIN|TYP|REF|BSC))?\)?$",
    re.IGNORECASE,
)
_RE_LEADING_PAREN_COUNT = re.compile(r"^\(\s*\d+\s*[x×]\s*\)\s*", re.IGNORECASE)
_RE_TRAILING_QUAL = re.compile(
    r"(?:\s*\(\s*(?:\d+\s*[x×]|[x×]\s*\d+|\d+\s*(?:PLCS?\.?|PLACES?)|TYP\.?|REF\.?|MAX\.?|MIN\.?|BSC\.?|THRU|THROUGH)\s*\)"
    r"|\s+(?:\d+\s*[x×]|[x×]\s*\d+|\d+\s*(?:PLCS?\.?|PLACES?)|TYP\.?|REF\.?|MAX\.?|MIN\.?|BSC\.?|THRU|THROUGH))+$",
    re.IGNORECASE,
)


_RE_VALID_NOMINAL = re.compile(
    rf"^(?:\d+\s*[x×]\s*)?(?:S?Ø|S?R|CR|□)?\s*{_DEC_NUM}(?:\s*°)?$",
    re.IGNORECASE,
)
_RE_DATE_LIKE = re.compile(
    r"^(?:"
    r"(?:19|20)\d{2}\s*[-/.]\s*(?:0?[1-9]|1[0-2])\s*[-/.]\s*(?:0?[1-9]|[12]\d|3[01])|"
    r"(?:0?[1-9]|[12]\d|3[01])\s*[-/.]\s*(?:0?[1-9]|1[0-2])\s*[-/.]\s*(?:(?:19|20)\d{2}|\d{2})|"
    r"(?:0?[1-9]|1[0-2])\s*[-/.]\s*(?:0?[1-9]|[12]\d|3[01])\s*[-/.]\s*(?:(?:19|20)\d{2}|\d{2})|"
    r"(?:19|20)\d{2}-(?:0[1-9]|1[0-2])"
    r")$"
)


def _extract_spec_wrappers(text: str) -> tuple[str, str, bool, str]:
    """
    Oddělí okrajové závorky a kvalifikátory počtu/poznámek od jádra kóty:
    - '(2X) R15' -> lead='(2X)', core='R15', ref_parens=False, trail=''
    - 'R15(2x)' / 'R15 (2X)' -> lead='', core='R15', ref_parens=False, trail='(2x)'
    - '(15)' -> lead='', core='15', ref_parens=True, trail=''
    """
    core = text.strip()
    lead_qual = ""
    trail_qual = ""
    ref_parens = False

    m_lead = _RE_LEADING_PAREN_COUNT.match(core)
    if m_lead:
        lead_qual = " ".join(m_lead.group(0).strip().split())
        core = core[m_lead.end():].strip()

    m_trail = _RE_TRAILING_QUAL.search(core)
    if m_trail:
        trail_qual = " ".join(m_trail.group(0).strip().split())
        core = core[:m_trail.start()].strip()

    if len(core) >= 3 and core.startswith("(") and core.endswith(")"):
        inner = core[1:-1].strip()
        if inner and "(" not in inner and ")" not in inner:
            ref_parens = True
            core = inner

    return lead_qual, core, ref_parens, trail_qual


def _apply_spec_wrappers(base_spec: str, lead_qual: str, ref_parens: bool, trail_qual: str) -> str:
    spec = f"({base_spec})" if (ref_parens and base_spec) else base_spec
    parts = [p for p in (lead_qual, spec, trail_qual) if p]
    return " ".join(parts)


def _parse_dimension_parts(raw: str) -> tuple[str, str, str, str, str] | None:
    """
    Rozloží text kóty na (kind, nominal, tol_upper, tol_lower, full_spec).
    `full_spec` zachovává závorky a kvalifikátory (např. 'R15 (2x)', '(2X) R15', '(15)'),
    zatímco `nominal` a tolerance jsou čisté bez těchto závorek.
    """
    txt = normalize_cad_ocr_text(raw)
    if not txt or _RE_DATE_LIKE.match(txt):
        return None

    if _RE_GDT_CHARS.search(txt):
        mg = _RE_GDT_PARSE.match(txt)
        if mg:
            sym = (mg.group("sym") or "").strip()
            tol = (mg.group("tol") or "").strip()
            dat = (mg.group("dat") or "").strip()
            nom_label = f"{sym} {tol}".strip() if sym else tol
            spec = compose_specification("gdt", nom_label, dat, "")
            return ("gdt", nom_label, dat, "", spec)
        return ("gdt", txt, "", "", txt)

    lead_qual, core, ref_parens, trail_qual = _extract_spec_wrappers(txt)
    # Odstranění osamocené koncové tečky po číslici ('R15.' -> 'R15') až po sloučení v _merge_spans
    core = re.sub(r"(?<=\d)\.$", "", core).strip()
    if not core:
        return None

    def _finish(kind: str, nom: str, up: str, lo: str) -> tuple[str, str, str, str, str]:
        nom_c = nom.strip()
        base_spec = compose_specification(kind, nom_c, up, lo)
        full_spec = _apply_spec_wrappers(base_spec, lead_qual, ref_parens, trail_qual)
        return (kind, nom_c, up, lo, full_spec)

    if _RE_SURFACE.match(core):
        return _finish("surface", core, "", "")

    if _RE_CHAMFER.match(core):
        ch_fmt = re.sub(r"\s*[xX×]\s*", "×", core)
        return _finish("chamfer", ch_fmt, "", "")

    m_ch_legs = _RE_CHAMFER_LEGS.match(core)
    if m_ch_legs:
        v1, v2 = m_ch_legs.group("v1"), m_ch_legs.group("v2")
        # Zkosení '3.5 x 3.5', '2.5 x 1.5', '2 x 2' (odlišíme od násobnosti '4× 10' celočíselného počtu)
        if ("." in v1 or "," in v1 or "." in v2 or "," in v2 or v1 == v2):
            return _finish("chamfer", f"{v1}×{v2}", "", "")

    if _RE_HOLE_FEATURE.match(core):
        return _finish("dimension", core, "", "")

    if _RE_THREAD.match(core):
        return _finish("thread", core, "", "")

    m = _RE_BILATERAL.match(core)
    if m and _RE_VALID_NOMINAL.match(m.group("nom").strip()):
        v = m.group("val").strip()
        return _finish("dimension", m.group("nom"), f"+{v}", f"-{v}")

    m = _RE_ASYM_SIGNED.match(core) or _RE_ASYM_SPACED.match(core)
    if m and _RE_VALID_NOMINAL.match(m.group("nom").strip()):
        up = m.group("up").replace(" ", "")
        lo = m.group("lo").replace(" ", "")
        if up != "0" and not up.startswith(("+", "-")):
            up = f"+{up}"
        if lo != "0" and not lo.startswith(("+", "-")):
            lo = f"-{lo}"
        return _finish("dimension", m.group("nom"), up, lo)

    m = _RE_SINGLE_DEV.match(core)
    if m and _RE_VALID_NOMINAL.match(m.group("nom").strip()):
        dev = m.group("dev").replace(" ", "")
        if dev.startswith("-"):
            return _finish("dimension", m.group("nom"), "0", dev)
        return _finish("dimension", m.group("nom"), dev, "0")

    m = _RE_ISO_FIT.match(core)
    if m:
        return _finish("dimension", m.group("nom"), m.group("fit").strip(), "")

    if _RE_PLAIN_DIM.match(core):
        return _finish("dimension", core, "", "")

    return None


def parse_dimension_text(raw: str) -> tuple[str, str, str, str] | None:
    """
    Rozloží text kóty na (kind, nominal, tol_upper, tol_lower).
    Vrací None, pokud text nepředstavuje strojírenskou kótu ani technický údaj.
    """
    parsed = _parse_dimension_parts(raw)
    if parsed is None:
        return None
    kind, nom, up, lo, _ = parsed
    return (kind, nom, up, lo)


def _rgb_buffer_to_gray(rgb_bytes: bytes | None, width: int, height: int, bytes_per_line: int) -> np.ndarray | None:
    if rgb_bytes is None or width <= 0 or height <= 0:
        return None
    arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((height, bytes_per_line))[:, : width * 3]
    rgb = arr.reshape((height, width, 3)).astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _split_line_occluded_tolerance(span: _RawSpan, gray_img: np.ndarray | None) -> _RawSpan:
    """
    Opraví případ, kdy svislá čára splyne se znaménkem '-' v toleranci ('10 |-0,05')
    a OCR celý shluk spojí do jednoho čísla ('100,05' nebo '101-0,05').
    """
    if span.source != "ocr":
        return span
    t = span.text.strip()
    m = re.match(r"^((?:\d+\s*×\s*)?[ØR□]?\s*\d+?)(?:[|Il1])?([+-]?\s*0[.,]\d+)$", t)
    if not m:
        return span

    nom_part, tol_part = m.group(1), m.group(2).replace(" ", "")
    if tol_part.startswith(("+", "-")) and not re.search(r"\d1$", nom_part):
        return dataclasses.replace(span, text=f"{nom_part} {tol_part}")

    if gray_img is None:
        return span

    h_img, w_img = gray_img.shape
    if span.w < 6 or span.h < 6:
        return span

    ink = ((255.0 - gray_img) > 55.0).astype(np.float32)

    if min(_angle_diff_deg(span.angle_deg, 0.0), _angle_diff_deg(span.angle_deg, 180.0)) < 45.0:
        xs0 = max(0, int(round(span.x0 + 0.15 * span.w)))
        xs1 = min(w_img, int(round(span.x1 - 0.25 * span.w)))
        if xs1 - xs0 < 3:
            return span
        strips = []
        yt0 = max(0, int(round(span.y0 - 0.70 * span.h)))
        yt1 = max(0, int(round(span.y0 - 2.0)))
        if yt1 - yt0 >= 3:
            strips.append(ink[yt0:yt1, xs0:xs1].mean(axis=0))
        yb0 = min(h_img, int(round(span.y1 + 2.0)))
        yb1 = min(h_img, int(round(span.y1 + 0.70 * span.h)))
        if yb1 - yb0 >= 3:
            strips.append(ink[yb0:yb1, xs0:xs1].mean(axis=0))
    else:
        ys0 = max(0, int(round(span.y0 + 0.25 * span.h)))
        ys1 = min(h_img, int(round(span.y1 - 0.15 * span.h)))
        if ys1 - ys0 < 3:
            return span
        strips = []
        xl0 = max(0, int(round(span.x0 - 0.70 * span.w)))
        xl1 = max(0, int(round(span.x0 - 2.0)))
        if xl1 - xl0 >= 3:
            strips.append(ink[ys0:ys1, xl0:xl1].mean(axis=1))
        xr0 = min(w_img, int(round(span.x1 + 2.0)))
        xr1 = min(w_img, int(round(span.x1 + 0.70 * span.w)))
        if xr1 - xr0 >= 3:
            strips.append(ink[ys0:ys1, xr0:xr1].mean(axis=1))

    if not strips:
        return span

    line_score = np.maximum.reduce(strips) if len(strips) > 1 else strips[0]
    if float(np.max(line_score)) < 0.65:
        return span

    if tol_part.startswith(("+", "-")) and len(nom_part) >= 2 and nom_part.endswith("1"):
        nom_part = nom_part[:-1]
    if not tol_part.startswith(("+", "-")):
        tol_part = f"-{tol_part}"

    return dataclasses.replace(span, text=f"{nom_part} {tol_part}")


def _rect_overlap_metrics(
    r1: tuple[float, float, float, float],
    r2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Vrací (iou, containment_ratio, area1, area2) pro dva obdélníky (x, y, w, h)."""
    x1, y1, w1, h1 = r1
    x2, y2, w2, h2 = r2
    a1 = max(0.0, w1) * max(0.0, h1)
    a2 = max(0.0, w2) * max(0.0, h2)
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0, a1, a2
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = max(a1 + a2 - inter, 1e-6)
    min_a = max(min(a1, a2), 1e-6)
    return inter / union, inter / min_a, a1, a2


def _norm_nominal_key(text: str) -> str:
    return re.sub(r"\s+", "", text).replace(",", ".").upper()


def _deduplicate_dimensions(items: list[DetectedDimension]) -> list[DetectedDimension]:
    """
    Odstraní duplicitní detekce téže kóty vzniklé z více průchodů OCR (0° vs. 90°)
    nebo z překryvu dílčího a sloučeného boxu. Upřednostní přesnější/těsnější box.
    """
    if len(items) <= 1:
        return items

    keep = [True] * len(items)
    for i in range(len(items)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(items)):
            if not keep[j]:
                continue
            a, b = items[i], items[j]
            iou, contain, _, _, area_a, area_b = _quad_overlap_metrics(_det_quad(a), _det_quad(b))
            same_value = (a.kind, a.nominal, a.tol_upper, a.tol_lower) == (
                b.kind,
                b.nominal,
                b.tol_upper,
                b.tol_lower,
            )

            if same_value and (iou > 0.30 or contain > 0.65):
                spec_a = a.spec or a.nominal
                spec_b = b.spec or b.nominal
                score_a = (1 if a.source == "vector" else 0, len(spec_a), a.confidence - 1e-7 * area_a)
                score_b = (1 if b.source == "vector" else 0, len(spec_b), b.confidence - 1e-7 * area_b)
                if score_a >= score_b:
                    keep[j] = False
                else:
                    keep[i] = False
                    break
            elif contain > 0.78:
                rich_a = (a.kind == "gdt", bool(a.tol_upper or a.tol_lower), len(a.spec or a.nominal), a.confidence)
                rich_b = (b.kind == "gdt", bool(b.tol_upper or b.tol_lower), len(b.spec or b.nominal), b.confidence)
                if rich_a >= rich_b:
                    keep[j] = False
                else:
                    keep[i] = False
                    break

    filtered = [d for d, k in zip(items, keep) if k]
    return [dataclasses.replace(d, uid=f"det_{idx}") for idx, d in enumerate(filtered)]


def _merge_vector_and_ocr_dimensions(
    vector_dims: list[DetectedDimension],
    ocr_dims: list[DetectedDimension],
) -> tuple[list[DetectedDimension], int]:
    """
    Sloučí vektorové detekce z PDF s rastrovými OCR detekcemi s přísnou prioritou vektoru:
    - Jakýkoliv OCR box překrývající existující vektorový box je potlačen (žádné dvojité detekce).
    - Výjimka (obohacení bez duplicity): pokud OCR box těsně pokrývá holý vektorový nominál
      (bez tolerance) a přidává toleranci nebo GD&T rámeček bez kolize s jiným vektorovým boxem,
      jediný záznam se povýší na zdroj 'hybrid'.
    Vrací (sloučený_seznam, počet_přidaných_nebo_obohacených_OCR).
    """
    if not ocr_dims:
        return list(vector_dims), 0
    if not vector_dims:
        return list(ocr_dims), len(ocr_dims)

    merged: list[DetectedDimension] = list(vector_dims)
    ocr_contributed = 0
    center_pad = 4.0

    for o in ocr_dims:
        ox, oy, ow, oh = o.rect
        ocx = ox + 0.5 * ow
        ocy = oy + 0.5 * oh
        o_key = _norm_nominal_key(o.nominal)
        o_quad = _det_quad(o)

        colliding_indices: list[tuple[int, float]] = []
        for idx, v in enumerate(merged):
            vx, vy, vw, vh = v.rect
            vcx = vx + 0.5 * vw
            vcy = vy + 0.5 * vh
            v_quad = _det_quad(v)

            iou, contain, v_covered, o_covered, _, _ = _quad_overlap_metrics(v_quad, o_quad)

            v_key = _norm_nominal_key(v.nominal)
            max_span = max(vw, vh, ow, oh, 12.0)
            near_same_val = bool(v_key and v_key == o_key) and (math.hypot(vcx - ocx, vcy - ocy) <= 0.85 * max_span)

            if iou > 0.20 or contain > 0.45 or near_same_val:
                colliding_indices.append((idx, v_covered))

        if not colliding_indices:
            merged.append(o)
            ocr_contributed += 1
            continue

        # Jednoznačné obohacení 1–2 holých vektorových částí (např. tolerance, GD&T nebo křivkami kreslené R/Ø/×/±/(2x))
        if 1 <= len(colliding_indices) <= 2:
            all_bare_covered = True
            matched_keys: list[str] = []
            for v_idx, v_covered in colliding_indices:
                v = merged[v_idx]
                if not (
                    v.source == "vector"
                    and v.kind == "dimension"
                    and not v.tol_upper
                    and not v.tol_lower
                    and v_covered > 0.65
                ):
                    all_bare_covered = False
                    break
                vk = _norm_nominal_key(v.nominal)
                if not vk:
                    all_bare_covered = False
                    break
                matched_keys.append(vk)

            if all_bare_covered:
                o_spec_key = _norm_nominal_key(o.spec or o.nominal)
                if len(colliding_indices) == 1:
                    v_idx = colliding_indices[0][0]
                    v = merged[v_idx]
                    v_key = matched_keys[0]
                    v_spec_key = _norm_nominal_key(v.spec or v.nominal)
                    can_enrich_tol = (
                        o.kind == "dimension"
                        and bool(o.tol_upper or o.tol_lower)
                        and o_key == v_key
                    )
                    can_enrich_gdt = o.kind == "gdt" and (v_key in o_key)
                    can_enrich_symbol = (
                        o.confidence >= 0.85
                        and o.kind in ("dimension", "chamfer", "thread")
                        and len(o_spec_key) > len(v_spec_key)
                        and v_key in o_spec_key
                    )
                    if can_enrich_tol or can_enrich_gdt or can_enrich_symbol:
                        merged[v_idx] = dataclasses.replace(o, source="hybrid", confidence=min(1.0, o.confidence))
                        ocr_contributed += 1
                else:
                    # 2 holé vektorové části spojené křivkovým symbolem (např. '(2x) 3.5' + '3.5' -> '(2x) 3.5×3.5' nebo '44.8' + '0.3' -> '44.8 ±0.3')
                    if (
                        o.confidence >= 0.85
                        and (o.kind == "chamfer" or bool(o.tol_upper or o.tol_lower))
                        and all(vk in o_spec_key for vk in matched_keys)
                    ):
                        idxs_desc = sorted((idx for idx, _ in colliding_indices), reverse=True)
                        merged[idxs_desc[-1]] = dataclasses.replace(o, source="hybrid", confidence=min(1.0, o.confidence))
                        for rm_idx in idxs_desc[:-1]:
                            merged.pop(rm_idx)
                        ocr_contributed += 1

    return _deduplicate_dimensions(merged), ocr_contributed


def _finalize_spans(
    spans: list[_RawSpan],
    gray_img: np.ndarray | None = None,
    filter_titleblock: bool = False,
    rgb_img: np.ndarray | None = None,
) -> list[DetectedDimension]:
    pre_spans = [_split_line_occluded_tolerance(s, gray_img) for s in spans]
    merged = _merge_spans(pre_spans, gray_img=gray_img, rgb_img=rgb_img)
    results: list[DetectedDimension] = []
    for idx, m in enumerate(merged):
        m = _verify_span_cad_symbols(m, gray_img)
        if filter_titleblock and _is_boilerplate(m, filter_border=False, filter_titleblock=True, pre_merge=False):
            continue
        parsed = _parse_dimension_parts(m.text)
        if parsed is None:
            continue
        kind, nom, up, lo, full_spec = parsed
        zone = compute_iso_zone(0.5 * (m.nx0 + m.nx1), 0.5 * (m.ny0 + m.ny1))
        pad = 2.0
        results.append(
            DetectedDimension(
                uid=f"det_{idx}",
                rect=(max(0.0, m.x0 - pad), max(0.0, m.y0 - pad), m.w + 2.0 * pad, m.h + 2.0 * pad),
                raw_text=" ".join(m.text.split()),
                kind=kind,
                nominal=nom,
                tol_upper=up,
                tol_lower=lo,
                zone=zone,
                angle_deg=m.angle_deg,
                source=m.source,
                confidence=m.confidence,
                spec=full_spec,
                quad=m.quad,
            )
        )
    return _deduplicate_dimensions(results)


def _extract_pdf_vector_spans(
    tp: pdfium.PdfTextPage,
    x0_pt: float,
    y0_pt: float,
    w_pt: float,
    h_pt: float,
    scale: float,
    total_cw: int,
    full_w_px: float,
    full_h_px: float,
    crop_x0_px: float,
    crop_y0_px: float,
    crop_x1_px: float,
    crop_y1_px: float,
    filter_border: bool,
    filter_titleblock: bool,
) -> tuple[list[_RawSpan], list[str]]:
    """
    Znaková extrakce vektorového textu z PDFium s přesnou polohou, velikostí písma
    a úhlem otočení každého znaku. Seskupuje znaky v jejich lokální otočené bázi (u, v),
    takže šikmé kóty ('R 15 (2x)', '(2x) 3.5 x 3.5') i svislé 1znakové kóty ('2')
    zůstávají celistvé s přesným otočeným čtyřúhelníkem.
    """
    n_chars = pdfium_c.FPDFText_CountChars(tp.raw)
    if n_chars <= 0:
        return [], []

    def _pt_to_canvas(px_pt: float, py_pt: float) -> tuple[float, float, float, float]:
        ux = (px_pt - x0_pt) / w_pt
        uy = 1.0 - (py_pt - y0_pt) / h_pt
        if total_cw == 0:
            nx, ny = ux, uy
        elif total_cw == 90:
            nx, ny = 1.0 - uy, ux
        elif total_cw == 180:
            nx, ny = 1.0 - ux, 1.0 - uy
        else:
            nx, ny = uy, 1.0 - ux
        return nx * full_w_px - crop_x0_px, ny * full_h_px - crop_y0_px, nx, ny

    # Každý znak drží surové canvas souřadnice, aby projekce i rekonstrukce quadu používaly PŘESNĚ tutéž bázi (u, v)!
    # (ch, screen_ang, fs_px, sx_o, sy_o, c_pts_xy)
    chars: list[tuple[str, float, float, float, float, list[tuple[float, float]]]] = []
    ox_c = ctypes.c_double()
    oy_c = ctypes.c_double()
    l_c = ctypes.c_double()
    r_c = ctypes.c_double()
    b_c = ctypes.c_double()
    t_c = ctypes.c_double()
    mat_c = pdfium_c.FS_MATRIX()

    for i in range(n_chars):
        u_code = pdfium_c.FPDFText_GetUnicode(tp.raw, i)
        if u_code <= 32:
            continue
        raw_ch = chr(u_code)
        if not raw_ch.strip():
            continue
        ch = raw_ch.translate(_CAD_CHAR_TRANSLATE)
        if not ch.strip():
            continue

        if not pdfium_c.FPDFText_GetCharOrigin(tp.raw, i, ctypes.byref(ox_c), ctypes.byref(oy_c)):
            continue
        if not pdfium_c.FPDFText_GetCharBox(
            tp.raw, i, ctypes.byref(l_c), ctypes.byref(r_c), ctypes.byref(b_c), ctypes.byref(t_c)
        ):
            continue

        fs_pt = float(pdfium_c.FPDFText_GetFontSize(tp.raw, i))
        if pdfium_c.FPDFText_GetMatrix(tp.raw, i, ctypes.byref(mat_c)):
            tm_scale = math.hypot(float(mat_c.c), float(mat_c.d))
            if tm_scale > 1e-4:
                fs_pt = fs_pt * tm_scale if fs_pt > 1e-4 else tm_scale
        fs_px = max(4.0, fs_pt * scale)

        ang_pdf_deg = math.degrees(float(pdfium_c.FPDFText_GetCharAngle(tp.raw, i)))
        screen_ang = (ang_pdf_deg + float(total_cw)) % 360.0

        sx_o, sy_o, _, _ = _pt_to_canvas(ox_c.value, oy_c.value)
        c_pts = [
            _pt_to_canvas(l_c.value, b_c.value),
            _pt_to_canvas(r_c.value, b_c.value),
            _pt_to_canvas(r_c.value, t_c.value),
            _pt_to_canvas(l_c.value, t_c.value),
        ]
        cx_full = 0.5 * (min(p[0] for p in c_pts) + max(p[0] for p in c_pts)) + crop_x0_px
        cy_full = 0.5 * (min(p[1] for p in c_pts) + max(p[1] for p in c_pts)) + crop_y0_px
        if not (crop_x0_px <= cx_full <= crop_x1_px and crop_y0_px <= cy_full <= crop_y1_px):
            continue

        chars.append((ch, screen_ang, fs_px, sx_o, sy_o, [(p[0], p[1]) for p in c_pts]))

    if not chars:
        return [], []

    # 1. Seskupení podle úhlu (±1.0° — znaky téže kóty v PDF mají shodný úhel na <0.01°)
    ang_groups: list[tuple[float, list[int]]] = []
    for idx, c in enumerate(chars):
        c_ang = c[1]
        placed = False
        for g_idx, (g_ang, g_list) in enumerate(ang_groups):
            if _angle_diff_deg(c_ang, g_ang) <= 1.0:
                g_list.append(idx)
                placed = True
                break
        if not placed:
            ang_groups.append((c_ang, [idx]))

    raw_spans: list[_RawSpan] = []
    all_pdf_texts: list[str] = []

    def _project_char(c_item, ux: float, uy: float, vx: float, vy: float, ang_deg: float):
        ch, _, fs_px, sx_o, sy_o, pts_xy = c_item
        ou = sx_o * ux + sy_o * uy
        ov = sx_o * vx + sy_o * vy
        cu0, cu1, cv0, cv1 = _project_pts_uv(pts_xy, ux, uy, vx, vy)
        min_cardinal = min(_angle_diff_deg(ang_deg, a) for a in (0.0, 90.0, 180.0, 270.0))
        if min_cardinal > 5.0:
            cv0 = max(cv0, ov - 0.98 * fs_px)
            cv1 = min(cv1, ov + 0.30 * fs_px)
            if cv1 < cv0:
                cv0, cv1 = ov - 0.80 * fs_px, ov + 0.20 * fs_px
            cu0 = max(cu0, ou - 0.22 * fs_px)
        return ch, fs_px, ou, ov, cu0, cu1, cv0, cv1

    for g_ang, g_indices in ang_groups:
        ux_g, uy_g, vx_g, vy_g = _span_uv_axes(g_ang)
        proj_g = {k: _project_char(chars[k], ux_g, uy_g, vx_g, vy_g, g_ang) for k in g_indices}

        # 2. Seskupení do řádků podle kolmé souřadnice účaří ov a velikosti písma
        lines: list[list[int]] = []
        sorted_g = sorted(g_indices, key=lambda k: (proj_g[k][3], proj_g[k][2]))
        for k in sorted_g:
            pk = proj_g[k]
            placed_line = False
            for ln in reversed(lines):
                ref = proj_g[ln[-1]]
                fs_min = min(pk[1], ref[1])
                fs_max = max(pk[1], ref[1])
                if fs_max / max(fs_min, 1e-3) > 1.55:
                    continue
                if abs(pk[3] - ref[3]) <= 0.34 * fs_min:
                    ln.append(k)
                    placed_line = True
                    break
            if not placed_line:
                lines.append([k])

        # 3. Rozdělení každého řádku na logické shluky podle mezery podél směru čtení u
        for ln in lines:
            ln.sort(key=lambda k: (proj_g[k][2], proj_g[k][4]))
            runs: list[list[int]] = [[ln[0]]]
            for k in ln[1:]:
                prev = proj_g[runs[-1][-1]]
                cur = proj_g[k]
                fs_ref = max(prev[1], cur[1])
                gap_u = cur[4] - prev[5]
                if gap_u > 1.25 * fs_ref:
                    runs.append([k])
                else:
                    runs[-1].append(k)

            for run in runs:
                # Přesný kruhový průměr úhlu pro tento konkrétní shluk (projekce i rekonstrukce v PŘESNĚ téže bázi!)
                sum_c = sum(math.cos(math.radians(chars[k][1])) for k in run)
                sum_s = sum(math.sin(math.radians(chars[k][1])) for k in run)
                run_ang = math.degrees(math.atan2(sum_s, sum_c)) % 360.0
                ux, uy, vx, vy = _span_uv_axes(run_ang)
                p_run = [_project_char(chars[k], ux, uy, vx, vy, run_ang) for k in run]
                p_run.sort(key=lambda p: (p[2], p[4]))

                parts: list[str] = [p_run[0][0]]
                for idx_r in range(1, len(p_run)):
                    prev = p_run[idx_r - 1]
                    cur = p_run[idx_r]
                    gap_u = cur[4] - prev[5]
                    fs_min = min(prev[1], cur[1])
                    if gap_u > 0.24 * fs_min:
                        parts.append(" ")
                    parts.append(cur[0])
                raw_txt = "".join(parts).strip()
                if not raw_txt:
                    continue
                all_pdf_texts.append(raw_txt)

                u0 = min(p[4] for p in p_run)
                u1 = max(p[5] for p in p_run)
                v0 = min(p[6] for p in p_run)
                v1 = max(p[7] for p in p_run)
                quad = _quad_from_uv(u0, u1, v0, v1, ux, uy, vx, vy)
                xs = [p[0] for p in quad]
                ys = [p[1] for p in quad]
                sx0, sy0, sx1, sy1 = min(xs), min(ys), max(xs), max(ys)

                nx0 = max(0.0, min(1.0, (sx0 + crop_x0_px) / max(full_w_px, 1.0)))
                ny0 = max(0.0, min(1.0, (sy0 + crop_y0_px) / max(full_h_px, 1.0)))
                nx1 = max(0.0, min(1.0, (sx1 + crop_x0_px) / max(full_w_px, 1.0)))
                ny1 = max(0.0, min(1.0, (sy1 + crop_y0_px) / max(full_h_px, 1.0)))

                txt = normalize_cad_ocr_text(raw_txt)
                if not txt:
                    continue
                sp = _RawSpan(
                    x0=sx0,
                    y0=sy0,
                    x1=sx1,
                    y1=sy1,
                    text=txt,
                    angle_deg=run_ang,
                    source="vector",
                    confidence=1.0,
                    nx0=nx0,
                    ny0=ny0,
                    nx1=nx1,
                    ny1=ny1,
                    quad=quad,
                )
                if not _is_boilerplate(sp, filter_border=filter_border, filter_titleblock=filter_titleblock):
                    raw_spans.append(sp)

    return raw_spans, all_pdf_texts


def detect_from_pdf(
    pdf_bytes: bytes,
    page_index: int,
    dpi: int,
    cw_rotation: int = 0,
    crop_norm: tuple[float, float, float, float] | None = None,
    rgb_bytes: bytes | None = None,
    img_w: int = 0,
    img_h: int = 0,
    bytes_per_line: int = 0,
    filter_border: bool = True,
    filter_titleblock: bool = True,
) -> list[DetectedDimension]:
    """Vektorová extrakce kót a tolerancí z PDF vrstvy (znaková úroveň) + ONNX klasifikace GD&T symbolů."""
    global last_imperial_probability
    gray_img = _rgb_buffer_to_gray(rgb_bytes, img_w, img_h, bytes_per_line)
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page = doc[page_index]
        total_cw = (page.get_rotation() + cw_rotation) % 360
        x0_pt, y0_pt, x1_pt, y1_pt = page.get_bbox()
        w_pt = max(1e-6, x1_pt - x0_pt)
        h_pt = max(1e-6, y1_pt - y0_pt)
        scale = dpi / 72.0

        full_w_px = (h_pt if total_cw in (90, 270) else w_pt) * scale
        full_h_px = (w_pt if total_cw in (90, 270) else h_pt) * scale

        if crop_norm is not None:
            cx_n, cy_n, cw_n, ch_n = crop_norm
        else:
            cx_n, cy_n, cw_n, ch_n = 0.0, 0.0, 1.0, 1.0

        crop_x0_px = cx_n * full_w_px
        crop_y0_px = cy_n * full_h_px
        crop_x1_px = (cx_n + cw_n) * full_w_px
        crop_y1_px = (cy_n + ch_n) * full_h_px

        tp = page.get_textpage()
        raw_spans, all_pdf_texts = _extract_pdf_vector_spans(
            tp,
            x0_pt,
            y0_pt,
            w_pt,
            h_pt,
            scale,
            total_cw,
            full_w_px,
            full_h_px,
            crop_x0_px,
            crop_y0_px,
            crop_x1_px,
            crop_y1_px,
            filter_border=filter_border,
            filter_titleblock=filter_titleblock,
        )

        last_imperial_probability = estimate_imperial_probability(all_pdf_texts, (w_pt, h_pt))
        return _finalize_spans(raw_spans, gray_img=gray_img, filter_titleblock=filter_titleblock)
    finally:
        doc.close()


def detect_from_pdf_hybrid(
    pdf_bytes: bytes,
    page_index: int,
    dpi: int,
    cw_rotation: int = 0,
    crop_norm: tuple[float, float, float, float] | None = None,
    rgb_bytes: bytes | None = None,
    img_w: int = 0,
    img_h: int = 0,
    bytes_per_line: int = 0,
    filter_border: bool = True,
    filter_titleblock: bool = True,
) -> tuple[list[DetectedDimension], str]:
    """
    Hybridní detekce pro PDF: vždy extrahuje vektorovou vrstvu a zároveň spustí rastrové OCR
    (je-li dostupné), poté sloučí nepřekrývající se OCR detekce s přísnou prioritou vektoru.
    Vrací (detekce, popisek_režimu).
    """
    global last_imperial_probability
    vector_dims = detect_from_pdf(
        pdf_bytes,
        page_index,
        dpi,
        cw_rotation=cw_rotation,
        crop_norm=crop_norm,
        rgb_bytes=rgb_bytes,
        img_w=img_w,
        img_h=img_h,
        bytes_per_line=bytes_per_line,
        filter_border=filter_border,
        filter_titleblock=filter_titleblock,
    )
    vec_imp_prob = last_imperial_probability

    if rgb_bytes is None or img_w <= 0 or img_h <= 0 or not is_raster_ocr_available():
        return vector_dims, "vector PDF"

    # Na oříznutém detailu/řezu nejsou relativní souřadnice OCR v pravém dolním rohu razítkem listu
    raster_filter_tb = filter_titleblock and (crop_norm is None)
    ocr_dims = detect_from_raster_rgb(
        rgb_bytes,
        img_w,
        img_h,
        bytes_per_line,
        filter_border=filter_border and (crop_norm is None),
        filter_titleblock=raster_filter_tb,
    )
    ocr_imp_prob = last_imperial_probability

    # Spojíme odhad imperiálních jednotek (vektor + OCR + rozměr listu PDF)
    if vector_dims:
        last_imperial_probability = max(vec_imp_prob, ocr_imp_prob) if ocr_imp_prob > 0.80 else vec_imp_prob
    else:
        doc = pdfium.PdfDocument(pdf_bytes)
        try:
            x0_pt, y0_pt, x1_pt, y1_pt = doc[page_index].get_bbox()
            page_sz = (max(1e-6, x1_pt - x0_pt), max(1e-6, y1_pt - y0_pt))
        finally:
            doc.close()
        last_imperial_probability = estimate_imperial_probability(
            [t for t, _ in last_raw_ocr_spans], page_sz
        )

    if not vector_dims:
        mode = "PDF raster OCR" if ocr_dims else "hybrid PDF+OCR"
        return ocr_dims, mode

    fused, _ = _merge_vector_and_ocr_dimensions(vector_dims, ocr_dims)
    # Označit v Ctrl+D debugu raw OCR boxy, které nakonec přebila vektorová vrstva PDF ('·vec')
    vec_winners = [d for d in fused if d.source == "vector"]
    if vec_winners and last_raw_ocr_boxes:
        for rb in last_raw_ocr_boxes:
            if rb.status != "kept":
                continue
            rb_quad = rb.quad if len(rb.quad) >= 3 else [
                (rb.rect[0], rb.rect[1]),
                (rb.rect[0] + rb.rect[2], rb.rect[1]),
                (rb.rect[0] + rb.rect[2], rb.rect[1] + rb.rect[3]),
                (rb.rect[0], rb.rect[1] + rb.rect[3]),
            ]
            for v in vec_winners:
                iou, contain, _, _, _, _ = _quad_overlap_metrics(_det_quad(v), rb_quad)
                if iou > 0.20 or contain > 0.45:
                    rb.status = "vector"
                    break
    return fused, "hybrid PDF+OCR"


def _box_iou(a: _RawSpan, b: _RawSpan) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = a.w * a.h + b.w * b.h - inter
    return inter / max(union, 1e-6)


def _box_containment(inner: _RawSpan, outer: _RawSpan) -> float:
    """Podíl plochy boxu `inner`, který leží uvnitř boxu `outer` (0.0 – 1.0)."""
    ix0 = max(inner.x0, outer.x0)
    iy0 = max(inner.y0, outer.y0)
    ix1 = min(inner.x1, outer.x1)
    iy1 = min(inner.y1, outer.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_in = max(inner.w * inner.h, 1e-6)
    return inter / area_in


def detect_from_raster_rgb(
    rgb_bytes: bytes,
    width: int,
    height: int,
    bytes_per_line: int,
    filter_border: bool = True,
    filter_titleblock: bool = True,
) -> list[DetectedDimension]:
    """
    Víceúhlová rastrová OCR detekce (0° + 90° + ±45°) s globálním řešením konfliktů
    pomocí přesného průniku otočených čtyřúhelníků + ONNX GD&T.
    """
    global last_raw_ocr_spans, last_raw_ocr_boxes, last_imperial_probability
    last_raw_ocr_spans = []
    last_raw_ocr_boxes = []

    ocr = _get_ocr_engine()
    if ocr is None or width <= 0 or height <= 0:
        last_imperial_probability = 0.0
        return []

    arr = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape((height, bytes_per_line))[:, : width * 3]
    img_0 = arr.reshape((height, width, 3))
    gray_img = _rgb_buffer_to_gray(rgb_bytes, width, height, bytes_per_line)

    # Každý kandidát: (span, pass_label, is_native, is_dim_or_tol, quad_area, raw_box_ref)
    raw_candidates: list[tuple[_RawSpan, str, bool, bool, float, RawOcrBox]] = []

    def _record_raw(
        orig_pts: list[tuple[float, float]],
        raw_txt: str,
        norm_txt: str,
        score: float,
        pass_label: str,
        status: str,
    ) -> RawOcrBox:
        clamped = [(max(0.0, min(float(width), px)), max(0.0, min(float(height), py))) for px, py in orig_pts]
        xs = [p[0] for p in clamped]
        ys = [p[1] for p in clamped]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        rb = RawOcrBox(
            rect=(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)),
            quad=clamped,
            raw_text=raw_txt,
            norm_text=norm_txt,
            confidence=score,
            pass_label=pass_label,
            status=status,
        )
        last_raw_ocr_boxes.append(rb)
        return rb

    def _collect_pass(
        res_list: Any,
        pass_label: str,
        min_score: float,
        map_pt_fn,
        max_ang_err: float | None = None,
    ):
        if not res_list:
            return
        for entry in res_list:
            pts, raw_txt, score = entry[0], str(entry[1]).strip(), float(entry[2])
            if not raw_txt:
                continue
            dx_r = float(pts[1][0] - pts[0][0])
            dy_r = float(pts[1][1] - pts[0][1])
            rot_w = math.hypot(dx_r, dy_r)
            rot_h = max(1.0, math.hypot(float(pts[3][0] - pts[0][0]), float(pts[3][1] - pts[0][1])))
            ang_r = abs(math.degrees(math.atan2(dy_r, dx_r)))
            ang_err = min(ang_r, abs(ang_r - 180.0))
            if max_ang_err is not None and ang_err > max_ang_err:
                continue

            orig_pts = [map_pt_fn(float(p[0]), float(p[1])) for p in pts]
            txt = normalize_cad_ocr_text(raw_txt)
            if score < min_score or not txt:
                _record_raw(orig_pts, raw_txt, txt, score, pass_label, "low_conf")
                continue

            last_raw_ocr_spans.append((raw_txt, score))
            clamped = [(max(0.0, min(float(width), px)), max(0.0, min(float(height), py))) for px, py in orig_pts]
            xs = [p[0] for p in clamped]
            ys = [p[1] for p in clamped]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            if x1 - x0 < 3.0 or y1 - y0 < 3.0:
                continue

            dx_o = clamped[1][0] - clamped[0][0]
            dy_o = clamped[1][1] - clamped[0][1]
            screen_ang = math.degrees(math.atan2(dy_o, dx_o)) % 360.0
            if ang_r > 90.0:
                screen_ang = (screen_ang + 180.0) % 360.0

            # Skutečný vodorovný/svislý CAD text v 0°/90° má úhlovou odchylku <= 12° (ne 18° šikmý úlomek '5' uvnitř 45° kóty!)
            native_ang_tol = 12.0 if pass_label in ("0°", "90°") else 22.0
            is_native = (ang_err <= native_ang_tol) and (rot_h <= rot_w * 1.25)
            if pass_label == "0°" and rot_h > rot_w * 1.20:
                is_native = False

            sp = _RawSpan(
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                text=txt,
                angle_deg=screen_ang,
                source="ocr",
                confidence=score,
                nx0=x0 / width,
                ny0=y0 / height,
                nx1=x1 / width,
                ny1=y1 / height,
                quad=clamped,
            )
            if _is_boilerplate(sp, filter_border=filter_border, filter_titleblock=filter_titleblock):
                _record_raw(orig_pts, raw_txt, txt, score, pass_label, "boilerplate")
                continue

            rb = _record_raw(orig_pts, raw_txt, txt, score, pass_label, "kept")
            is_dim_or_tol = (_parse_dimension_parts(txt) is not None) or _is_tolerance_only(txt)
            q_area = max(1.0, abs(_poly_signed_area(clamped)))
            raw_candidates.append((sp, pass_label, is_native, is_dim_or_tol, q_area, rb))

    # --- Průchod 0° (vodorovný text) ---
    res_0, _ = ocr(img_0)
    _collect_pass(res_0, "0°", 0.16, lambda px, py: (px, py))

    # --- Průchod 90° CW (svislý text čtený zdola nahoru -> 270° ve screen souřadnicích) ---
    img_90 = np.rot90(img_0, k=-1)
    res_90, _ = ocr(img_90)
    _collect_pass(res_90, "90°", 0.16, lambda px, py: (py, float(height) - px))

    # --- Diagonální průchody (+45° a -45°) ---
    if _cv2 is not None:
        diag_scale = min(1.0, 3600.0 / float(max(width, height)))
        cx_orig, cy_orig = width / 2.0, height / 2.0
        for rot_deg, pass_lbl in ((45.0, "+45°"), (-45.0, "-45°")):
            mat = _cv2.getRotationMatrix2D((cx_orig, cy_orig), rot_deg, diag_scale)
            cos_a = abs(float(mat[0, 0]))
            sin_a = abs(float(mat[0, 1]))
            new_w = max(1, int(math.ceil(height * sin_a + width * cos_a)))
            new_h = max(1, int(math.ceil(height * cos_a + width * sin_a)))
            mat[0, 2] += (new_w / 2.0) - cx_orig
            mat[1, 2] += (new_h / 2.0) - cy_orig
            rot_img = _cv2.warpAffine(
                img_0,
                mat,
                (new_w, new_h),
                flags=_cv2.INTER_LINEAR,
                borderMode=_cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            res_diag, _ = ocr(rot_img)
            if not res_diag:
                continue
            inv_mat = _cv2.invertAffineTransform(mat)
            m00, m01, m02 = float(inv_mat[0, 0]), float(inv_mat[0, 1]), float(inv_mat[0, 2])
            m10, m11, m12 = float(inv_mat[1, 0]), float(inv_mat[1, 1]), float(inv_mat[1, 2])
            _collect_pass(
                res_diag,
                pass_lbl,
                0.22,
                lambda px, py, a=m00, b=m01, c=m02, d=m10, e=m11, f=m12: (a * px + b * py + c, d * px + e * py + f),
                max_ang_err=28.0,
            )

    # --- Globální řešení překryvů napříč všemi 4 průchody podle přesného průniku čtyřúhelníků ---
    def _cand_priority(item: tuple[_RawSpan, str, bool, bool, float, RawOcrBox]):
        sp, pass_lbl, is_native, is_dim_or_tol, q_area, _ = item
        is_cardinal = pass_lbl in ("0°", "90°")
        is_strong = sp.confidence >= (0.72 if is_cardinal else 0.80)
        is_multi = len(sp.text.strip()) >= 2
        is_high_cardinal = is_cardinal and is_native and is_multi and sp.confidence >= 0.88
        return (
            1 if (is_native and is_dim_or_tol and is_strong and is_multi) else 0,
            1 if (is_native and is_dim_or_tol and is_strong) else 0,
            1 if (is_high_cardinal or (is_native and is_dim_or_tol and is_cardinal and is_multi)) else 0,
            1 if (is_native and is_dim_or_tol) else 0,
            1 if (is_dim_or_tol and is_strong) else 0,
            1 if is_native else 0,
            round(sp.confidence, 2) + (0.04 if (is_cardinal and is_native) else 0.0),
            min(len(sp.text), 18),
            -q_area,
        )

    ranked = sorted(raw_candidates, key=_cand_priority, reverse=True)
    accepted: list[tuple[_RawSpan, bool, list[tuple[float, float]]]] = []
    for sp, pass_lbl, is_native, is_dim_or_tol, q_area, rb in ranked:
        sp_quad = sp.get_quad()
        blocked = False
        for acc_sp, acc_is_dim, acc_quad in accepted:
            iou, contain_min, c_in_acc, acc_in_c, _, _ = _quad_overlap_metrics(sp_quad, acc_quad)
            if iou > 0.28 or c_in_acc >= 0.50 or acc_in_c >= 0.50:
                blocked = True
                break
            # Slabý nerozpoznaný šum (např. šikmý kosočtverec '30-' přes vodorovnou kótu '36.7 ±0.3')
            if (not is_dim_or_tol) and acc_is_dim and (iou > 0.14 or contain_min >= 0.30):
                blocked = True
                break
        if blocked:
            rb.status = "replaced"
        else:
            accepted.append((sp, is_dim_or_tol, sp_quad))

    raw_spans = [a[0] for a in accepted]
    last_imperial_probability = estimate_imperial_probability([t for t, _ in last_raw_ocr_spans], None)
    return _finalize_spans(raw_spans, gray_img=gray_img, filter_titleblock=filter_titleblock, rgb_img=img_0)


def _ray_rect_intersection_t(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> float | None:
    """Nejmenší kladná vzdálenost t >= 0 průsečíku paprsku (ox, oy) + t*(dx, dy) s obdélníkem."""
    t_min = 0.0
    t_max = 1e18

    if abs(dx) < 1e-9:
        if ox < rx0 or ox > rx1:
            return None
    else:
        tx1 = (rx0 - ox) / dx
        tx2 = (rx1 - ox) / dx
        if tx1 > tx2:
            tx1, tx2 = tx2, tx1
        t_min = max(t_min, tx1)
        t_max = min(t_max, tx2)
        if t_max < t_min:
            return None

    if abs(dy) < 1e-9:
        if oy < ry0 or oy > ry1:
            return None
    else:
        ty1 = (ry0 - oy) / dy
        ty2 = (ry1 - oy) / dy
        if ty1 > ty2:
            ty1, ty2 = ty2, ty1
        t_min = max(t_min, ty1)
        t_max = min(t_max, ty2)
        if t_max < t_min:
            return None

    return t_min if t_max >= 0.0 else None


def _ray_exit_rect_t(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
) -> float:
    """Vzdálenost t >= 0, při níž paprsek vycházející zevnitř obdélníku opustí jeho hranici."""
    t_exit = 1e18
    if abs(dx) > 1e-9:
        tx = (rx1 - ox) / dx if dx > 0.0 else (rx0 - ox) / dx
        if tx >= 0.0:
            t_exit = min(t_exit, tx)
    if abs(dy) > 1e-9:
        ty = (ry1 - oy) / dy if dy > 0.0 else (ry0 - oy) / dy
        if ty >= 0.0:
            t_exit = min(t_exit, ty)
    return 0.0 if t_exit >= 1e17 else t_exit


def _detection_obb(
    det: DetectedDimension,
) -> tuple[float, float, float, float, float, float, float, float]:
    """
    Vrátí orientovaný opsaný obdélník (OBB) pro detekovanou kótu:
    `(cx, cy, ax_x, ax_y, ay_x, ay_y, hu, hv)`,
    kde `(ax_x, ax_y)` a `(ay_x, ay_y)` tvoří ortonormální bázi textu a `hu, hv` jsou poloviny stran.
    Pokud `det.quad` není k dispozici nebo je zdegenerovaný, spadne zpět na osově zarovnaný `det.rect`.
    """
    quad = det.quad
    if quad and len(quad) == 4:
        e01x = quad[1][0] - quad[0][0]
        e01y = quad[1][1] - quad[0][1]
        len01 = math.hypot(e01x, e01y)
        e12x = quad[2][0] - quad[1][0]
        e12y = quad[2][1] - quad[1][1]
        len12 = math.hypot(e12x, e12y)
        if len01 >= 1e-3 or len12 >= 1e-3:
            if len01 >= len12:
                ax_x = e01x / len01
                ax_y = e01y / len01
            else:
                ax_x = e12x / len12
                ax_y = e12y / len12
            ay_x = -ax_y
            ay_y = ax_x

            u_vals = [px * ax_x + py * ax_y for px, py in quad]
            v_vals = [px * ay_x + py * ay_y for px, py in quad]
            u_min, u_max = min(u_vals), max(u_vals)
            v_min, v_max = min(v_vals), max(v_vals)
            cu = 0.5 * (u_min + u_max)
            cv = 0.5 * (v_min + v_max)
            hu = max(0.5 * (u_max - u_min), 1e-3)
            hv = max(0.5 * (v_max - v_min), 1e-3)
            cx = cu * ax_x + cv * ay_x
            cy = cu * ax_y + cv * ay_y
            return cx, cy, ax_x, ax_y, ay_x, ay_y, hu, hv

    rx0, ry0, rw, rh = det.rect
    return rx0 + rw * 0.5, ry0 + rh * 0.5, 1.0, 0.0, 0.0, 1.0, max(rw * 0.5, 1e-3), max(rh * 0.5, 1e-3)


def find_aware_detection(
    tip_x: float,
    tip_y: float,
    angle_deg: int | None,
    diameter: float,
    detections: list[DetectedDimension],
    max_range: float | None = None,
) -> tuple[DetectedDimension | None, tuple[float, float] | None]:
    """
    Vyhledá nejvhodnější detekovanou kótu / GD&T pro Aware Ballooning.

    Pro šipkovou značku (`angle_deg is not None`) testuje přesnou 90° výseč vymezenou
    tečnami šipky (`angle_deg ± 45°`, tj. první kvadrant v ortonormální bázi tečen t1, t2)
    do vzdálenosti `r_max = max(diameter * 3.2, 96.0)`.

    Všechny výpočty (vzdálenost, 90° kužel i vyhýbání se textu) pracují nad skutečným
    natočeným obdélníkem `det.quad` (OBB), nikoli nad nafouknutým X/Y obalem `det.rect`.

    Vrací `(matched_detection, avoid_pos)`:
    - Značka se k boxu kóty zvenčí magneticky NEPŘICHYTÁVÁ (volně sleduje kurzor).
    - Pokud by však značka měla překrýt text zaměřené kóty (hrot šipky nebo kruh značky
      zasáhne natočený box kóty + odstup 3 px), plynule ji odsuneme těsně mimo šikmou hranu.
    """
    if not detections:
        return None, None

    r_max = float(max_range) if max_range is not None else max(float(diameter) * 3.2, 96.0)
    clearance = 3.0

    if angle_deg is None:
        radius = float(diameter) * 0.5
        circle_max = max(float(diameter) * 1.6, 52.0)
        best_det: DetectedDimension | None = None
        best_obb: tuple[float, float, float, float, float, float, float, float] | None = None
        best_score = 1e18
        for det in detections:
            obb = _detection_obb(det)
            cx, cy, ax_x, ax_y, ay_x, ay_y, hu, hv = obb
            dx_c = tip_x - cx
            dy_c = tip_y - cy
            lu = dx_c * ax_x + dy_c * ax_y
            lv = dx_c * ay_x + dy_c * ay_y
            nu = max(-hu, min(lu, hu))
            nv = max(-hv, min(lv, hv))
            dist_box = math.hypot(lu - nu, lv - nv)
            if dist_box > circle_max:
                continue
            dist_center = math.hypot(lu, lv)
            area = 4.0 * hu * hv
            score = dist_box + 0.15 * dist_center + area * 1e-6
            if score < best_score:
                best_score = score
                best_det = det
                best_obb = obb
        if best_det is None or best_obb is None:
            return None, None
        # Vyhnutí se překryvu kruhové značky s natočeným boxem kóty (bez přitahování zvenčí)
        cx, cy, ax_x, ax_y, ay_x, ay_y, hu, hv = best_obb
        dx_c = tip_x - cx
        dy_c = tip_y - cy
        lu = dx_c * ax_x + dy_c * ax_y
        lv = dx_c * ay_x + dy_c * ay_y
        nu = max(-hu, min(lu, hu))
        nv = max(-hv, min(lv, hv))
        du = lu - nu
        dv = lv - nv
        dist_box = math.hypot(du, dv)
        min_dist = radius + clearance
        if dist_box >= min_dist:
            return best_det, None
        if dist_box > 1e-6:
            scale = min_dist / dist_box
            out_u = nu + du * scale
            out_v = nv + dv * scale
        else:
            # Střed kruhu je uvnitř OBB -> odsuneme k nejbližší hraně OBB + poloměr + odstup
            d_left = lu + hu
            d_right = hu - lu
            d_top = lv + hv
            d_bottom = hv - lv
            m = min(d_left, d_right, d_top, d_bottom)
            if m == d_left:
                out_u, out_v = -hu - min_dist, lv
            elif m == d_right:
                out_u, out_v = hu + min_dist, lv
            elif m == d_top:
                out_u, out_v = lu, -hv - min_dist
            else:
                out_u, out_v = lu, hv + min_dist
        return best_det, (cx + out_u * ax_x + out_v * ay_x, cy + out_u * ax_y + out_v * ay_y)

    theta = math.radians(angle_deg % 360)
    ux = math.cos(theta)
    uy = math.sin(theta)

    # Dvě vzájemně kolmé tečny svírající přesně 90° výseč (angle_deg - 45° a angle_deg + 45°).
    # Bod p = tip + v leží uvnitř 90° kuželu právě tehdy, když dot(v, t1) >= 0 a dot(v, t2) >= 0.
    t1x = math.cos(theta - math.pi * 0.25)
    t1y = math.sin(theta - math.pi * 0.25)
    t2x = math.cos(theta + math.pi * 0.25)
    t2y = math.sin(theta + math.pi * 0.25)

    align_weight = max(float(diameter) * 1.4, 48.0)

    best_det = None
    best_obb = None
    best_score = 1e18

    for det in detections:
        obb = _detection_obb(det)
        cx, cy, ax_x, ax_y, ay_x, ay_y, hu, hv = obb
        dx_c = tip_x - cx
        dy_c = tip_y - cy
        lu = dx_c * ax_x + dy_c * ax_y
        lv = dx_c * ay_x + dy_c * ay_y

        nu = max(-hu, min(lu, hu))
        nv = max(-hv, min(lv, hv))
        dist_box = math.hypot(nu - lu, nv - lv)
        if dist_box > r_max:
            continue

        inside = (-hu - clearance) <= lu <= (hu + clearance) and (-hv - clearance) <= lv <= (hv + clearance)

        hit_in_cone = inside
        cone_best_dist = 0.0 if inside else 1e18
        cone_best_align = 0.0

        if not inside:
            # Převod osy šipky a hraničních tečen do lokální ortonormální báze OBB
            u_lu = ux * ax_x + uy * ax_y
            u_lv = ux * ay_x + uy * ay_y
            t1_lu = t1x * ax_x + t1y * ax_y
            t1_lv = t1x * ay_x + t1y * ay_y
            t2_lu = t2x * ax_x + t2y * ax_y
            t2_lv = t2x * ay_x + t2y * ay_y

            sample_pts = (
                (nu, nv),
                (0.0, 0.0),
                (-hu, -hv),
                (hu, -hv),
                (-hu, hv),
                (hu, hv),
                (0.0, -hv),
                (0.0, hv),
                (-hu, 0.0),
                (hu, 0.0),
            )
            for pu, pv in sample_pts:
                vu = pu - lu
                vv = pv - lv
                d = math.hypot(vu, vv)
                if d > r_max:
                    continue
                if vu * t1_lu + vv * t1_lv >= -1e-6 and vu * t2_lu + vv * t2_lv >= -1e-6:
                    hit_in_cone = True
                    cos_a = (vu * u_lu + vv * u_lv) / max(d, 1e-9)
                    align_err = 1.0 - max(0.0, min(1.0, cos_a))
                    cand_d = d + align_err * align_weight * 0.25
                    if cand_d < cone_best_dist:
                        cone_best_dist = d
                        cone_best_align = align_err

            # Exaktní kontrola průsečíků hraničních tečen t1, t2 a osy u s OBB v lokální bázi
            for ray_u, ray_v, ray_align in (
                (u_lu, u_lv, 0.0),
                (t1_lu, t1_lv, 1.0 - math.sqrt(0.5)),
                (t2_lu, t2_lv, 1.0 - math.sqrt(0.5)),
            ):
                t_hit = _ray_rect_intersection_t(lu, lv, ray_u, ray_v, -hu, -hv, hu, hv)
                if t_hit is not None and t_hit <= r_max:
                    hit_in_cone = True
                    if t_hit < cone_best_dist:
                        cone_best_dist = t_hit
                        cone_best_align = ray_align

        if not hit_in_cone:
            continue

        area = 4.0 * hu * hv
        if inside:
            score = -10.0 + area * 1e-5
        else:
            score = cone_best_dist + cone_best_align * align_weight + area * 1e-6

        if score < best_score:
            best_score = score
            best_det = det
            best_obb = obb

    if best_det is None or best_obb is None:
        return None, None

    cx, cy, ax_x, ax_y, ay_x, ay_y, hu, hv = best_obb
    dx_c = tip_x - cx
    dy_c = tip_y - cy
    lu = dx_c * ax_x + dy_c * ax_y
    lv = dx_c * ay_x + dy_c * ay_y
    ehu = hu + clearance
    ehv = hv + clearance

    # Vyhnutí se překryvu: pouze pokud hrot zasahuje do skutečného natočeného boxu kóty (+ 3 px odstup),
    # plynule jej odsuneme proti směru šipky na vnější šikmou hranici (bez magnetického přitahování zvenčí).
    if -ehu <= lu <= ehu and -ehv <= lv <= ehv:
        u_lu = ux * ax_x + uy * ax_y
        u_lv = ux * ay_x + uy * ay_y
        t_exit = _ray_exit_rect_t(lu, lv, -u_lu, -u_lv, -ehu, -ehv, ehu, ehv)
        avoid_x = tip_x - ux * t_exit
        avoid_y = tip_y - uy * t_exit
        return best_det, (avoid_x, avoid_y)

    # Mimo natočený box kóty zůstává značka přesně na pozici kurzoru (žádné přichytávání)
    return best_det, None


# ---------------------------------------------------------------------------
# Obousměrný kodek specifikace (Unicode symboly <-> krátké kódy <-> pole kót)
# ---------------------------------------------------------------------------

_GDT_CODE_TO_SYM: dict[str, str] = {
    "STR": "⏤",
    "FLAT": "⏥",
    "CIRC": "○",
    "CYL": "⌭",
    "PROFL": "⌒",
    "PROFS": "⌓",
    "PAR": "∥",
    "PERP": "⊥",
    "ANG": "∠",
    "POS": "⌖",
    "CONC": "◎",
    "SYM": "⌯",
    "RUN": "↗",
    "TRUN": "⌰",
}

_GDT_SYM_TO_CODE: dict[str, str] = {v: k for k, v in _GDT_CODE_TO_SYM.items()}

_SPECIAL_SPEC_GLYPHS = frozenset(
    "⏤⏥○⌭⌒⌓∥⊥∠⌖◎⌯↗⌰Ø±°×□⌴⌵↧ⓂⓁⓈ"
)

_NUM_RE = r"(?:\d+(?:[.,]\d+)?|\.\d+)"
_TOL_NUM_RE = r"[+-]\s*(?:\d+(?:[.,]\d+)?|\.\d+)(?:\s*(?:°|DEG))?"
_ISO_FIT_RE = r"(?:[A-HJ-NP-Z]{1,2}\d{1,2}|[a-hj-np-z]{1,2}\d{1,2})(?:/(?:[A-HJ-NP-Z]{1,2}\d{1,2}|[a-hj-np-z]{1,2}\d{1,2}))?"


def spec_needs_symbol_font(spec: str, kind: str = "") -> bool:
    """Vrací True, pokud specifikace obsahuje GD&T či technické Unicode symboly."""
    if kind == "gdt":
        return True
    return any(ch in _SPECIAL_SPEC_GLYPHS for ch in (spec or ""))


def extract_gdt_tolerance_value(spec_or_text: str) -> str:
    """
    Vytáhne číselnou hodnotu geometrické tolerance z prvního pole GD&T rámečku
    (např. '⌖ Ø0.05 Ⓜ | A | B' -> '0.05', '⏥ 0.02' -> '0.02').
    """
    raw = (spec_or_text or "").strip()
    if not raw:
        return ""
    head = raw.split("|", 1)[0]
    m = re.search(_NUM_RE, head)
    if not m:
        return ""
    return m.group(0).replace(",", ".")


def update_gdt_spec_tolerance(spec: str, new_tol: str) -> str:
    """
    Aktualizuje číselnou hodnotu tolerance v existujícím GD&T řetězci při úpravě sloupce Tol+,
    přičemž zachová GD&T symbol, Ø/SØ, modifikátory (Ⓜ/Ⓛ/Ⓢ) i základny (| A | B).
    """
    raw_spec = (spec or "").strip()
    clean_tol = (new_tol or "").strip().lstrip("+").replace(",", ".")
    if not raw_spec or not clean_tol or not re.fullmatch(_NUM_RE, clean_tol):
        return raw_spec
    parts = raw_spec.split("|", 1)
    head = parts[0]
    new_head, count = re.subn(_NUM_RE, clean_tol, head, count=1)
    if count == 0:
        return raw_spec
    if len(parts) == 2:
        return f"{new_head.rstrip()} | {parts[1].lstrip()}"
    return new_head.strip()


def compose_specification(
    kind: str,
    nominal: str,
    tol_upper: str = "",
    tol_lower: str = "",
    existing_spec: str = "",
) -> str:
    """
    Složí jednu úplnou specifikaci (s Unicode symboly) z dílčích polí
    (kind, nominal, tol_upper, tol_lower).
    """
    nom = (nominal or "").strip()
    tu = (tol_upper or "").strip()
    tl = (tol_lower or "").strip()

    if kind == "gdt":
        if existing_spec and any(ch in _GDT_SYM_TO_CODE for ch in existing_spec):
            return update_gdt_spec_tolerance(existing_spec, tu) if tu else existing_spec.strip()
        if not nom and not tu and not tl:
            return ""
        if tu and tl:
            return f"{nom} | {tu} | {tl}".strip(" |")
        if tu:
            if "|" in nom and nom.rstrip().endswith(tu):
                return nom
            return f"{nom} | {tu}" if nom else tu
        return nom

    if not nom and not tu and not tl:
        return ""

    if nom:
        # Sjednotíme × v rozměrech jako 2x45° nebo M8x1.25
        nom_fmt = re.sub(r"(\d)\s*[xX]\s*(\d)", r"\1×\2", nom)
    else:
        nom_fmt = ""

    if tu and tl:
        if tu.startswith("±"):
            base = f"{nom_fmt} {tu}".strip()
        elif tu.startswith("+") and tl.startswith("-") and tu[1:] and tu[1:] == tl[1:]:
            base = f"{nom_fmt} ±{tu[1:]}".strip()
        else:
            base = f"{nom_fmt} {tu} / {tl}".strip()
    elif tu:
        if kind == "thread" and re.fullmatch(r"\d[A-Za-z]", tu):
            base = f"{nom_fmt} - {tu}".strip()
        else:
            base = f"{nom_fmt} {tu}".strip()
    elif tl:
        base = f"{nom_fmt} {tl}".strip()
    else:
        base = nom_fmt

    if existing_spec:
        ex_lead, _, ex_ref_parens, ex_trail = _extract_spec_wrappers(existing_spec)
        if ex_lead or ex_ref_parens or ex_trail:
            # Nezdvojuj závorky, pokud už uživatel ručně dopsal vlastní do nominálu
            if ex_lead and base.startswith(ex_lead):
                ex_lead = ""
            if ex_trail and base.endswith(ex_trail):
                ex_trail = ""
            if ex_ref_parens and base.startswith("(") and base.endswith(")"):
                ex_ref_parens = False
            return _apply_spec_wrappers(base, ex_lead, ex_ref_parens, ex_trail)
    return base


def spec_to_shortcodes(spec: str, kind: str = "", is_custom: bool = False) -> str:
    """
    Převede Unicode specifikaci na čisté textové krátké kódy pro ruční editaci a CSV export
    (např. '⌖ Ø0.05 | A | B' -> 'POS DIA 0.05 | A | B', 'Ø25 +0.05 / -0.02' -> 'DIA 25 +0.05 / -0.02',
    'Ra 1.6' -> 'RA 1.6', '2×45°' -> 'CH 2x45 DEG', 'M8×1.25' -> 'THD M8x1.25').
    U vlastních nerozpoznaných textových specifikací (`is_custom=True`) vrací text beze změny.
    """
    raw = (spec or "").strip()
    if not raw or is_custom:
        return raw

    out = raw

    # GD&T symboly -> krátké kódy
    for sym, code in _GDT_SYM_TO_CODE.items():
        if sym in out:
            out = out.replace(sym, f"{code} ")

    # Speciální geometrické a otvorové symboly
    out = out.replace("SØ", "SDIA ")
    out = out.replace("Ø", "DIA ")
    out = out.replace("□", "SQ ")
    out = out.replace("⌴", "CBORE ")
    out = out.replace("⌵", "CSINK ")
    out = out.replace("↧", "DEPTH ")
    out = out.replace("Ⓜ", " MMC")
    out = out.replace("Ⓛ", " LMC")
    out = out.replace("Ⓢ", " RFS")
    out = out.replace("±", "PM ")
    out = out.replace("°", " DEG")
    out = out.replace("×", "x")

    # Drsnost povrchu Ra/Rz/Rq -> RA/RZ/RQ
    out = re.sub(r"\b(R[azq])\s*(?=\d)", lambda m: m.group(1).upper() + " ", out)

    # Poloměr R<číslo> -> RAD <číslo> (mimo SR a Ra/Rz/Rq)
    out = re.sub(r"(?<![A-Za-z])R(\d)", r"RAD \1", out)

    # Zkosení C<číslo> nebo <číslo>x<úhel> DEG -> CH ...
    if re.match(r"^C\s*\d", out):
        out = re.sub(r"^C\s*(\d)", r"CH \1", out)
    elif kind == "chamfer" and not out.upper().startswith("CH "):
        out = f"CH {out}"

    # Závity -> prefix THD
    if kind == "thread" and not out.upper().startswith("THD "):
        out = f"THD {out}"

    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"\s*\|\s*", " | ", out)
    return out


def _normalize_tol_token(tok: str) -> str:
    t = re.sub(r"\s+", "", tok.strip())
    t = re.sub(r"(?i)DEG$", "°", t)
    t = t.replace(",", ".")
    return t


def _parse_tolerance_tail(tail: str) -> tuple[str, str] | None:
    """
    Rozparsuje toleranční konec (bilaterální, symetrický PM/±, jednostranný, ISO uložení).
    Vrací (tol_upper, tol_lower) nebo None při nerozpoznaném textu.
    """
    s = tail.strip()
    if not s:
        return "", ""

    # Symetrická tolerance: PM 0.1 / ±0.1 / ±0.5 DEG -> (+0.1, -0.1)
    m_sym = re.fullmatch(
        rf"(?:PM|±)\s*({_NUM_RE})(?:\s*(°|DEG))?",
        s,
        flags=re.IGNORECASE,
    )
    if m_sym:
        val = m_sym.group(1).replace(",", ".")
        deg = "°" if m_sym.group(2) else ""
        return f"+{val}{deg}", f"-{val}{deg}"

    # Bilaterální: +0.05 / -0.02  nebo  +0.05/-0.02  nebo  +0.05 -0.02  nebo  0 / -0.05
    m_bi = re.fullmatch(
        rf"([+-]?\s*{_NUM_RE}(?:\s*(?:°|DEG))?)\s*(?:/|\s+)\s*([+-]?\s*{_NUM_RE}(?:\s*(?:°|DEG))?)",
        s,
        flags=re.IGNORECASE,
    )
    if m_bi:
        raw_a, raw_b = m_bi.group(1).strip(), m_bi.group(2).strip()
        if any(c in raw_a + raw_b for c in "+-"):
            t1 = _normalize_tol_token(raw_a)
            t2 = _normalize_tol_token(raw_b)
            return t1, t2

    # Jednostranná se znaménkem: +0.05 nebo -0.05
    m_one = re.fullmatch(rf"([+-])\s*({_NUM_RE})(?:\s*(°|DEG))?", s, flags=re.IGNORECASE)
    if m_one:
        sign = m_one.group(1)
        val = m_one.group(2).replace(",", ".")
        deg = "°" if m_one.group(3) else ""
        tok = f"{sign}{val}{deg}"
        return (tok, "") if sign == "+" else ("", tok)

    # ISO tolerance uložení (např. H7, g6, JS7, H7/g6) nebo třída závitu (6H, 6g)
    m_fit = re.fullmatch(rf"(?:-\s*)?({_ISO_FIT_RE}|\d[A-Za-z])", s)
    if m_fit:
        return m_fit.group(1), ""

    return None


def parse_spec_input(text: str) -> dict | None:
    """
    Parsuje ručně zadanou specifikaci (krátké kódy nebo Unicode symboly) na strukturovaná pole:
      {"kind", "nominal", "tol_upper", "tol_lower", "spec"}

    Pokud text neodpovídá rozpoznatelnému formátu kóty / GD&T / drsnosti / závitu / zkosení
    (např. volná textová poznámka konstruktéra nebo překlep v kódu), vrací None.
    """
    raw = (text or "").strip()
    if not raw:
        return {
            "kind": "manual",
            "nominal": "",
            "tol_upper": "",
            "tol_lower": "",
            "spec": "",
        }

    # 1. GD&T: krátký kód (POS, FLAT, PERP...) nebo Unicode symbol
    first_tok = raw.split()[0]
    gdt_sym: str | None = None
    gdt_rest = ""
    if first_tok.upper() in _GDT_CODE_TO_SYM:
        gdt_sym = _GDT_CODE_TO_SYM[first_tok.upper()]
        gdt_rest = raw[len(first_tok) :].strip()
    elif raw[0] in _GDT_SYM_TO_CODE:
        gdt_sym = raw[0]
        gdt_rest = raw[1:].strip()

    if gdt_sym is not None:
        parts = [p.strip() for p in gdt_rest.split("|")]
        if not parts or not parts[0]:
            return None
        val_part = parts[0]
        datums = [d for d in parts[1:] if d]

        # Validace hodnotové části GD&T: [SDIA|DIA|SR|R] <číslo> [MMC|LMC|RFS]
        m_val = re.fullmatch(
            rf"(?:(SDIA|SØ|DIA|Ø|SR|RAD|R)\s*)?({_NUM_RE})(?:\s*(MMC|LMC|RFS|Ⓜ|Ⓛ|Ⓢ))?",
            val_part,
            flags=re.IGNORECASE,
        )
        if not m_val:
            return None

        pref_raw = (m_val.group(1) or "").upper()
        num_str = m_val.group(2).replace(",", ".")
        mod_raw = (m_val.group(3) or "").upper()

        pref_map = {"SDIA": "SØ", "SØ": "SØ", "DIA": "Ø", "Ø": "Ø", "SR": "SR", "RAD": "R", "R": "R"}
        mod_map = {"MMC": " Ⓜ", "Ⓜ": " Ⓜ", "LMC": " Ⓛ", "Ⓛ": " Ⓛ", "RFS": " Ⓢ", "Ⓢ": " Ⓢ"}
        pref_sym = pref_map.get(pref_raw, "")
        mod_sym = mod_map.get(mod_raw, "")

        # Validace základen (např. A, B, A-B, A MMC)
        clean_datums: list[str] = []
        for d in datums:
            m_d = re.fullmatch(
                r"([A-Z](?:\s*-\s*[A-Z])?)(?:\s*(MMC|LMC|RFS|Ⓜ|Ⓛ|Ⓢ))?",
                d.strip(),
                flags=re.IGNORECASE,
            )
            if not m_d:
                return None
            d_base = re.sub(r"\s+", "", m_d.group(1).upper())
            d_mod = mod_map.get((m_d.group(2) or "").upper(), "")
            clean_datums.append(f"{d_base}{d_mod}")

        frame_head = f"{gdt_sym} {pref_sym}{num_str}{mod_sym}".strip()
        datums_str = " | ".join(clean_datums)
        spec = f"{frame_head} | {datums_str}" if datums_str else frame_head
        return {
            "kind": "gdt",
            "nominal": "0",
            "tol_upper": num_str,
            "tol_lower": "",
            "spec": spec,
        }

    # Oddělíme okrajové závorky a kvalifikátory počtu ('(2X) R15', 'R15 (2X)', '(15)') pro větve 2–5
    spec_lead, core_raw, spec_ref_parens, spec_trail = _extract_spec_wrappers(raw)
    if not core_raw:
        return None
    raw = core_raw

    def _wrap_result(res: dict[str, str]) -> dict[str, str]:
        if spec_lead or spec_ref_parens or spec_trail:
            res["spec"] = _apply_spec_wrappers(res["spec"], spec_lead, spec_ref_parens, spec_trail)
        return res

    # 2. Drsnost povrchu: RA 1.6, RZ 6.3, RQ 0.8 (+ volitelná tolerance)
    m_surf = re.fullmatch(
        rf"(R[azq])\s*({_NUM_RE})(?:\s+(.*))?",
        raw,
        flags=re.IGNORECASE,
    )
    if m_surf:
        param = "R" + m_surf.group(1)[1].lower()
        val = m_surf.group(2).replace(",", ".")
        tail = (m_surf.group(3) or "").strip()
        tol_parsed = _parse_tolerance_tail(tail)
        if tol_parsed is None:
            return None
        tu, tl = tol_parsed
        nominal = f"{param} {val}"
        return _wrap_result({
            "kind": "surface",
            "nominal": nominal,
            "tol_upper": tu,
            "tol_lower": tl,
            "spec": compose_specification("surface", nominal, tu, tl),
        })

    # 3. Zkosení: CH 2x45 DEG, CH 2, 2x45 DEG, 2×45°, 3.5x3.5, C2 (+ volitelná tolerance)
    m_ch_ang = re.fullmatch(
        rf"(?:CH\s+)?({_NUM_RE})\s*[x×]\s*({_NUM_RE})\s*(?:°|DEG)(?:\s+(.*))?",
        raw,
        flags=re.IGNORECASE,
    )
    if m_ch_ang:
        v1 = m_ch_ang.group(1).replace(",", ".")
        v2 = m_ch_ang.group(2).replace(",", ".")
        tail = (m_ch_ang.group(3) or "").strip()
        tol_parsed = _parse_tolerance_tail(tail)
        if tol_parsed is None:
            return None
        tu, tl = tol_parsed
        nominal = f"{v1}×{v2}°"
        return _wrap_result({
            "kind": "chamfer",
            "nominal": nominal,
            "tol_upper": tu,
            "tol_lower": tl,
            "spec": compose_specification("chamfer", nominal, tu, tl),
        })

    m_ch_legs = re.fullmatch(
        rf"(?:CH\s+)?({_NUM_RE})\s*[x×]\s*({_NUM_RE})(?:\s+(.*))?",
        raw,
        flags=re.IGNORECASE,
    )
    if m_ch_legs:
        v1 = m_ch_legs.group(1).replace(",", ".")
        v2 = m_ch_legs.group(2).replace(",", ".")
        if "." in v1 or "." in v2 or v1 == v2 or raw.upper().startswith("CH "):
            tail = (m_ch_legs.group(3) or "").strip()
            tol_parsed = _parse_tolerance_tail(tail)
            if tol_parsed is not None:
                tu, tl = tol_parsed
                nominal = f"{v1}×{v2}"
                return _wrap_result({
                    "kind": "chamfer",
                    "nominal": nominal,
                    "tol_upper": tu,
                    "tol_lower": tl,
                    "spec": compose_specification("chamfer", nominal, tu, tl),
                })

    m_ch_c = re.fullmatch(
        rf"(?:CH\s+|C\s*)({_NUM_RE})(?:\s+(.*))?",
        raw,
        flags=re.IGNORECASE,
    )
    if m_ch_c:
        v1 = m_ch_c.group(1).replace(",", ".")
        tail = (m_ch_c.group(2) or "").strip()
        tol_parsed = _parse_tolerance_tail(tail)
        if tol_parsed is None:
            return None
        tu, tl = tol_parsed
        nominal = f"C{v1}"
        return _wrap_result({
            "kind": "chamfer",
            "nominal": nominal,
            "tol_upper": tu,
            "tol_lower": tl,
            "spec": compose_specification("chamfer", nominal, tu, tl),
        })

    # 4. Závit: THD M8x1.25 - 6H, M8x1.25, 2x M6, Tr20x4, G1/2, 1/4-20 UNC-2B, #10-32 UNF
    m_imp_thd = re.fullmatch(
        r"(?:THD\s+)?(?:(\d+)\s*[x×]\s*)?"
        r"((?:#?\d{1,2}|\d+/\d+|\.\d+|\d+\.\d+)\s*[-–]\s*\d{1,2}\s*(?:UNC|UNF|UNEF|UN|NPT|NPTF))"
        r"(?:\s*[-–]\s*(\d[AB]))?",
        raw,
        flags=re.IGNORECASE,
    )
    if m_imp_thd:
        cnt = f"{m_imp_thd.group(1)}×" if m_imp_thd.group(1) else ""
        thd_body = re.sub(r"\s*[-–]\s*", "-", m_imp_thd.group(2).strip()).upper()
        thd_body = re.sub(r"\s+", " ", thd_body)
        cls = (m_imp_thd.group(3) or "").upper()
        nominal = f"{cnt}{thd_body}"
        spec = f"{nominal}-{cls}" if cls else nominal
        return _wrap_result({
            "kind": "thread",
            "nominal": nominal,
            "tol_upper": cls,
            "tol_lower": "",
            "spec": spec,
        })

    m_thd = re.fullmatch(
        rf"(?:THD\s+)?(?:(\d+)\s*[x×]\s*)?((?:M|Tr|G)\s*\d+(?:[.,/]\d+)?(?:\s*[x×]\s*\d+(?:[.,]\d+)?)?)(?:\s*(?:-\s*|\s+)(.*))?",
        raw,
        flags=re.IGNORECASE,
    )
    if m_thd:
        cnt = f"{m_thd.group(1)}×" if m_thd.group(1) else ""
        thd_body = re.sub(r"\s+", "", m_thd.group(2))
        if thd_body[:2].lower() == "tr":
            thd_body = "Tr" + thd_body[2:]
        else:
            thd_body = thd_body[0].upper() + thd_body[1:]
        thd_body = re.sub(r"[xX]", "×", thd_body).replace(",", ".")
        tail = (m_thd.group(3) or "").strip()
        tol_parsed = _parse_tolerance_tail(tail)
        if tol_parsed is None:
            return None
        tu, tl = tol_parsed
        nominal = f"{cnt}{thd_body}"
        return _wrap_result({
            "kind": "thread",
            "nominal": nominal,
            "tol_upper": tu,
            "tol_lower": tl,
            "spec": compose_specification("thread", nominal, tu, tl),
        })

    # 5. Běžná kóta (průměr, poloměr, úhel, čtverec, hloubka, lineární rozměr, závorka ref.)
    # Např.: DIA 25.00 +0.05 / -0.02, 2x DIA 10 DEPTH 15, RAD 5, 25 PM 0.1, 45 DEG PM 0.5 DEG, (12.5)
    m_dim = re.fullmatch(
        rf"(\()?\s*(?:(\d+)\s*[x×]\s*)?"
        rf"(?:(SDIA|SØ|DIA|Ø|SR|CR|RAD|R|SQ|□|CBORE|⌴|CSINK|⌵|DEPTH|↧)\s*)?"
        rf"({_NUM_RE})(?:\s*(°|DEG))?"
        rf"(?:\s+(DEPTH|↧)\s*({_NUM_RE}))?"
        rf"(\))?"
        rf"(?:\s*(.*))?",
        raw,
        flags=re.IGNORECASE,
    )
    if m_dim:
        open_p = m_dim.group(1) or ""
        close_p = m_dim.group(8) or ""
        if bool(open_p) != bool(close_p):
            return None
        cnt = f"{m_dim.group(2)}×" if m_dim.group(2) else ""
        pref_raw = (m_dim.group(3) or "").upper()
        num_str = m_dim.group(4).replace(",", ".")
        deg = "°" if m_dim.group(5) else ""
        depth_kw = m_dim.group(6)
        depth_val = m_dim.group(7).replace(",", ".") if m_dim.group(7) else ""
        tail = (m_dim.group(9) or "").strip()

        tol_parsed = _parse_tolerance_tail(tail)
        if tol_parsed is None:
            return None
        tu, tl = tol_parsed

        pref_map = {
            "SDIA": "SØ",
            "SØ": "SØ",
            "DIA": "Ø",
            "Ø": "Ø",
            "SR": "SR",
            "CR": "CR",
            "RAD": "R",
            "R": "R",
            "SQ": "□",
            "□": "□",
            "CBORE": "⌴",
            "⌴": "⌴",
            "CSINK": "⌵",
            "⌵": "⌵",
            "DEPTH": "↧",
            "↧": "↧",
        }
        pref_sym = pref_map.get(pref_raw, "")
        depth_part = f" ↧{depth_val}" if depth_kw and depth_val else ""
        nominal = f"{cnt}{pref_sym}{num_str}{deg}{depth_part}"
        base_spec = compose_specification("dimension", nominal, tu, tl)
        if open_p and close_p:
            base_spec = f"({base_spec})"
        return _wrap_result({
            "kind": "dimension",
            "nominal": nominal,
            "tol_upper": tu,
            "tol_lower": tl,
            "spec": base_spec,
        })

    return None


