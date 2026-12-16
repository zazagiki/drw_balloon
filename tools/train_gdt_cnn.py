import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

GDT_CLASSES: list[tuple[str, str, str]] = [
    # 0..13: ISO 1101 / ASME Y14.5 GD&T symboly (indexy zachovány kvůli kompatibilitě)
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
    ("non_gdt", "", "Jiný symbol"),
    # 15..27: Strojírenské CAD znaky a snadno zaměnitelné glyfy pro vizuální verifikaci OCR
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

GDT_ONLY_COUNT: int = 15  # indexy 0..14 (14 GD&T + non_gdt)

GDT_SHORT_CODES: dict[str, str] = {
    "straightness": "STR",
    "flatness": "FLAT",
    "circularity": "CIRC",
    "cylindricity": "CYL",
    "profile_line": "PROFL",
    "profile_surface": "PROFS",
    "parallelism": "PAR",
    "perpendicularity": "PERP",
    "angularity": "ANG",
    "position": "POS",
    "concentricity": "CONC",
    "symmetry": "SYM",
    "circular_runout": "RUN",
    "total_runout": "TRUN",
    "non_gdt": "NON",
    "plus_minus": "PM",
    "plus": "PLS",
    "minus": "MIN",
    "equals": "EQ",
    "diameter": "DIA",
    "zero": "ZRO",
    "one": "ONE",
    "multiply": "MUL",
    "degree": "DEG",
    "radius_r": "RAD",
    "counterbore": "CBR",
    "countersink": "CSK",
    "depth": "DPT",
}

# Extra Unicode varianty pro CAD znakové třídy (15..27) pro sběr z běžných i CAD fontů
_CAD_SYMBOL_FONT_CHARS: dict[str, tuple[str, ...]] = {
    "plus_minus": ("±",),
    "plus": ("+",),
    "minus": ("-", "−"),
    "equals": ("=",),
    "diameter": ("Ø", "⌀", "∅"),
    "zero": ("0", "O"),
    "one": ("1",),
    "multiply": ("×", "x", "X"),
    "degree": ("°",),
    "radius_r": ("R",),
    "counterbore": ("⌴",),
    "countersink": ("⌵",),
    "depth": ("↧",),
}

GDT_CLASS_TO_INDEX: dict[str, int] = {name: i for i, (name, _, _) in enumerate(GDT_CLASSES)}
NON_GDT_INDEX: int = GDT_CLASS_TO_INDEX["non_gdt"]
DEFAULT_FONT_MAP_NAME: str = "gdt_font_map.json"

# Úrovně degradace pro trénování (curriculum) i stratifikovanou validaci:
# - clean: ostré vektorové exporty
# - medium: běžné rastrové PNG/TIFF exporty (150–200 DPI, lehká komprese)
# - hard: silnější poškození (tenké pero, výpadky toneru, okraje rámečku, šum)
# - extreme_combo: kombinace více vad současně (šrafování + JPEG + eroze + zkosení + prahování)
SEVERITY_PROFILES: dict[str, dict[str, float]] = {
    "clean": {
        "shift_px": 2.5,
        "border_prob": 0.15,
        "cross_line_prob": 0.0,
        "dropout_prob": 0.0,
        "rot_deg": 1.5,
        "shear": 0.0,
        "morph_prob": 0.0,
        "low_dpi_prob": 0.0,
        "blur_prob": 0.15,
        "jpeg_prob": 0.0,
        "thresh_prob": 0.0,
        "noise_prob": 0.15,
    },
    "medium": {
        "shift_px": 4.5,
        "border_prob": 0.45,
        "cross_line_prob": 0.12,
        "dropout_prob": 0.15,
        "rot_deg": 4.0,
        "shear": 0.04,
        "morph_prob": 0.25,
        "low_dpi_prob": 0.40,
        "blur_prob": 0.35,
        "jpeg_prob": 0.30,
        "thresh_prob": 0.05,
        "noise_prob": 0.45,
    },
    "hard": {
        "shift_px": 6.5,
        "border_prob": 0.65,
        "cross_line_prob": 0.32,
        "dropout_prob": 0.40,
        "rot_deg": 6.5,
        "shear": 0.08,
        "morph_prob": 0.55,
        "low_dpi_prob": 0.65,
        "blur_prob": 0.50,
        "jpeg_prob": 0.50,
        "thresh_prob": 0.25,
        "noise_prob": 0.65,
    },
    "extreme_combo": {
        "shift_px": 8.0,
        "border_prob": 0.80,
        "cross_line_prob": 0.50,
        "dropout_prob": 0.60,
        "rot_deg": 8.5,
        "shear": 0.11,
        "morph_prob": 0.75,
        "low_dpi_prob": 0.85,
        "blur_prob": 0.60,
        "jpeg_prob": 0.75,
        "thresh_prob": 0.45,
        "noise_prob": 0.80,
    },
}

MIXED_PHASE2_WEIGHTS: dict[str, float] = {
    "clean": 0.15,
    "medium": 0.35,
    "hard": 0.30,
    "extreme_combo": 0.20,
}

_CAD_FONT_CHAR_MAP: dict[str, str] = {
    "straightness": "a",
    "flatness": "g",
    "circularity": "u",
    "cylindricity": "e",
    "profile_line": "c",
    "profile_surface": "k",
    "parallelism": "f",
    "perpendicularity": "b",
    "angularity": "d",
    "position": "j",
    "concentricity": "r",
    "symmetry": "i",
    "circular_runout": "h",
    "total_runout": "t",
}

_OPEN_FONT_URLS: dict[str, str] = {
    "DejaVuSans.ttf": "https://raw.githubusercontent.com/dejavu-fonts/dejavu-fonts/master/ttf/DejaVuSans.ttf",
    "NotoSansSymbols2-Regular.ttf": "https://raw.githubusercontent.com/notofonts/symbols/main/fonts/NotoSansSymbols2/full/ttf/NotoSansSymbols2-Regular.ttf",
}

# Běžné znaky ze systémových fontů (a-z, A-Z, 2-9, interpunkce), které NEJSOU cílovou třídou:
# vynechány jsou '0', 'O', '1', 'I', 'l', 'R', 'x', 'X' kvůli jednoznačnosti oproti CAD třídám
_SYSTEM_NEGATIVE_CHARS: str = "ABCDEFGHJKMNPQSTUVWYZabcdefghijkmnopqrstuvwyz23456789():/[]?!"

_SYSTEM_FONT_CANDIDATES = {
    "seguisym.ttf",
    "cambria.ttc",
    "arialuni.ttf",
    "dejavusans.ttf",
    "notosanssymbols2-regular.ttf",
    "isocpeur.ttf",
    "isocp___.ttf",
    "segoeui.ttf",
    "arial.ttf",
    "consola.ttf",
    "calibri.ttf",
    "tahoma.ttf",
    "verdana.ttf",
}

_CAD_GDT_FONT_CANDIDATES = {
    "amgdt___.ttf",
    "amgdt.ttf",
    "gdt_____.ttf",
    "gdt.ttf",
    "swgdt.ttf",
}


def download_open_fonts(fonts_dir: Path):
    """Stáhne otevřené TTF fonty s kompletní sadou ISO 1101 znaků do lokální složky fonts/."""
    fonts_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in _OPEN_FONT_URLS.items():
        dest = fonts_dir / fname
        if dest.is_file() and dest.stat().st_size > 10_000:
            continue
        try:
            print(f"Stahuji otevřený font {fname}...")
            urllib.request.urlretrieve(url, str(dest))
        except Exception as exc:
            print(f"  Přeskočeno ({fname}): {exc}")


def get_default_font_map_path() -> Path:
    return Path(__file__).resolve().parent / DEFAULT_FONT_MAP_NAME


def load_font_map(font_map_path: Path | None = None) -> dict | None:
    """Načte JSON tabulku mapování fontů (gdt_font_map.json), pokud existuje."""
    target = Path(font_map_path) if font_map_path is not None else get_default_font_map_path()
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Varování: Nepodařilo se načíst mapu fontů '{target}': {exc}")
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("fonts"), dict):
        print(f"Varování: Neplatný formát souboru '{target}' (chybí slovník 'fonts').")
        return None

    normalized_fonts: dict[str, dict] = {}
    for k, v in raw["fonts"].items():
        if isinstance(k, str) and isinstance(v, dict):
            normalized_fonts[k.lower()] = v
    return {
        "version": int(raw.get("version", 1)),
        "path": str(target),
        "fonts": normalized_fonts,
    }


def get_expected_mappings_for_font(source_kind: str) -> dict[str, str]:
    """Vrátí výchozí očekávané mapování znak -> název GD&T/CAD třídy podle typu fontu."""
    if source_kind == "cad":
        return {ch: cname for cname, ch in _CAD_FONT_CHAR_MAP.items() if ch}
    out = {sym: cname for cname, sym, _ in GDT_CLASSES if cname != "non_gdt" and sym}
    for cname, chs in _CAD_SYMBOL_FONT_CHARS.items():
        for ch in chs:
            out.setdefault(ch, cname)
    return out


def discover_font_files(
    allow_download: bool = True,
    extra_font_paths: list[Path] | None = None,
    extra_filenames: set[str] | None = None,
) -> list[tuple[Path, str]]:
    """
    Vyhledá lokální, systémové a CAD fonty ve stejném pořadí jako trénování.
    Vrací seznam dvojic (Path, source_kind), kde source_kind je 'unicode', 'cad' nebo 'custom'.
    """
    root_dir = Path(__file__).resolve().parent
    local_fonts_dir = root_dir / "fonts"
    if allow_download:
        download_open_fonts(local_fonts_dir)

    search_dirs: list[Path] = [local_fonts_dir]
    win_dir = os.environ.get("WINDIR")
    if win_dir:
        search_dirs.append(Path(win_dir) / "Fonts")
    search_dirs.extend([Path("/usr/share/fonts"), Path("/System/Library/Fonts")])

    extra_names_low = {n.lower() for n in (extra_filenames or set())}
    found_sys: list[tuple[Path, str]] = []
    found_cad: list[tuple[Path, str]] = []
    found_custom: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def _register(p: Path, forced_kind: str | None = None):
        if not p.is_file():
            return
        full_key = str(p.resolve()).lower()
        if full_key in seen:
            return
        low_name = p.name.lower()
        if forced_kind == "custom":
            seen.add(full_key)
            if low_name in _CAD_GDT_FONT_CANDIDATES:
                found_cad.append((p, "cad"))
            elif low_name in _SYSTEM_FONT_CANDIDATES:
                found_sys.append((p, "unicode"))
            else:
                found_custom.append((p, "custom"))
            return
        if low_name in _SYSTEM_FONT_CANDIDATES:
            seen.add(full_key)
            found_sys.append((p, "unicode"))
        elif low_name in _CAD_GDT_FONT_CANDIDATES:
            seen.add(full_key)
            found_cad.append((p, "cad"))
        elif low_name in extra_names_low:
            seen.add(full_key)
            found_custom.append((p, "custom"))

    for base in search_dirs:
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_file():
                _register(p)

    for prog_env in ("ProgramFiles", "ProgramFiles(x86)"):
        pf = os.environ.get(prog_env)
        if not pf:
            continue
        for vendor in ("Autodesk", "SOLIDWORKS Corp"):
            vdir = Path(pf) / vendor
            if not vdir.is_dir():
                continue
            for p in vdir.rglob("*.ttf"):
                _register(p)

    for extra_p in extra_font_paths or []:
        if extra_p and Path(extra_p).is_file():
            _register(Path(extra_p), forced_kind="custom")

    return found_sys + found_cad + found_custom


def _discover_font_glyphs(
    allow_download: bool = True,
    font_map_path: Path | None = None,
) -> tuple[dict[int, list[tuple[ImageFont.FreeTypeFont, str]]], list[tuple[ImageFont.FreeTypeFont, str]]]:
    """
    Vyhledá lokální, systémové a CAD fonty a ověří vykreslitelné GD&T/CAD znaky.
    Vrací (glyphs_by_class, sys_negative_glyphs), kde sys_negative_glyphs jsou
    běžné znaky (a-z, A-Z, 2-9, interpunkce) VÝHRADNĚ ze systémových fontů.
    """
    font_map = load_font_map(font_map_path)
    fonts_table: dict[str, dict] = font_map["fonts"] if font_map else {}

    extra_paths: list[Path] = []
    for entry in fonts_table.values():
        hint = entry.get("font_path")
        if isinstance(hint, str) and hint:
            hp = Path(hint)
            if hp.is_file():
                extra_paths.append(hp)

    discovered = discover_font_files(
        allow_download=allow_download,
        extra_font_paths=extra_paths,
        extra_filenames=set(fonts_table.keys()),
    )

    win_fonts_dir = (Path(os.environ.get("WINDIR", "")) / "Fonts").resolve() if os.environ.get("WINDIR") else None

    def _is_system_font_path(p: Path) -> bool:
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        if win_fonts_dir is not None and (rp.parent == win_fonts_dir or win_fonts_dir in rp.parents):
            return True
        s = str(rp).replace("\\", "/").lower()
        return "/usr/share/fonts" in s or "/system/library/fonts" in s

    def _render_test_char(fnt: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
        im = Image.new("L", (96, 96), 0)
        d = ImageDraw.Draw(im)
        d.text((48, 48), ch, fill=255, font=fnt, anchor="mm")
        return np.asarray(im, dtype=np.uint8)

    glyphs_by_class: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]] = {
        i: [] for i in range(len(GDT_CLASSES))
    }
    sys_neg_glyphs: list[tuple[ImageFont.FreeTypeFont, str]] = []
    sizes = [46, 54, 64]

    mapped_names: list[str] = []
    skipped_names: list[str] = []
    fallback_names: list[str] = []
    sys_neg_fonts: list[str] = []

    for fpath, source_kind in discovered:
        font_key = fpath.name.lower()
        map_entry = fonts_table.get(font_key)
        is_sys_font = source_kind == "unicode" and _is_system_font_path(fpath)

        # Sbíráme běžné negativní znaky (a-z, A-Z, 2-9, interpunkce) VÝHRADNĚ ze systémových fontů
        if is_sys_font and font_key not in ("seguisym.ttf",):
            added_neg = False
            for sz in sizes:
                try:
                    fnt = ImageFont.truetype(str(fpath), sz)
                    notdef_ref = _render_test_char(fnt, "\uffff")
                except Exception:
                    continue
                for ch in _SYSTEM_NEGATIVE_CHARS:
                    try:
                        arr = _render_test_char(fnt, ch)
                        if arr.max() > 40 and not np.array_equal(arr, notdef_ref):
                            sys_neg_glyphs.append((fnt, ch))
                            added_neg = True
                    except Exception:
                        pass
            if added_neg:
                sys_neg_fonts.append(fpath.name)

        if map_entry is not None:
            if not map_entry.get("enabled", True):
                skipped_names.append(fpath.name)
                continue
            raw_mappings = map_entry.get("mappings", [])
            char_class_pairs: list[tuple[str, int]] = []
            if isinstance(raw_mappings, list):
                for item in raw_mappings:
                    if not isinstance(item, dict):
                        continue
                    ch = item.get("char")
                    cname = item.get("class")
                    if isinstance(ch, str) and len(ch) == 1 and cname in GDT_CLASS_TO_INDEX:
                        char_class_pairs.append((ch, GDT_CLASS_TO_INDEX[cname]))
            # CAD znakové třídy (15..27) bereme jen ze systémových fontů (ne stažené / speciální CAD fonty)
            if is_sys_font:
                existing_pairs = set(char_class_pairs)
                for cname, chs in _CAD_SYMBOL_FONT_CHARS.items():
                    cidx = GDT_CLASS_TO_INDEX[cname]
                    for ch in chs:
                        if (ch, cidx) not in existing_pairs:
                            char_class_pairs.append((ch, cidx))
                            existing_pairs.add((ch, cidx))
            mapped_names.append(fpath.name)
            for sz in sizes:
                try:
                    fnt = ImageFont.truetype(str(fpath), sz)
                    notdef_ref = _render_test_char(fnt, "\uffff")
                except Exception:
                    continue
                for ch, cls_idx in char_class_pairs:
                    try:
                        arr = _render_test_char(fnt, ch)
                        if arr.max() > 40 and not np.array_equal(arr, notdef_ref):
                            glyphs_by_class[cls_idx].append((fnt, ch))
                    except Exception:
                        pass
            continue

        # Fallback pro systémové fonty, které zatím nejsou v gdt_font_map.json
        fallback_names.append(fpath.name)
        expected = get_expected_mappings_for_font(source_kind)
        for sz in sizes:
            try:
                fnt = ImageFont.truetype(str(fpath), sz)
                notdef_ref = _render_test_char(fnt, "\uffff")
            except Exception:
                continue
            for ch, cname in expected.items():
                cls_idx = GDT_CLASS_TO_INDEX.get(cname)
                if cls_idx is None:
                    continue
                if cls_idx >= GDT_ONLY_COUNT and not is_sys_font:
                    continue
                try:
                    arr = _render_test_char(fnt, ch)
                    if arr.max() > 40 and not np.array_equal(arr, notdef_ref):
                        glyphs_by_class[cls_idx].append((fnt, ch))
                except Exception:
                    pass

    if font_map:
        print(f"Mapa fontů načtena: {font_map['path']}")
        print(
            f"  Ověřené mapované fonty ({len(mapped_names)}): {mapped_names}"
            + (f" | Přeskočené ({len(skipped_names)}): {skipped_names}" if skipped_names else "")
            + (f" | Výchozí fallback ({len(fallback_names)}): {fallback_names}" if fallback_names else "")
        )
        if glyphs_by_class[NON_GDT_INDEX]:
            print(f"  Negativní fontové glyfy z mapy (non_gdt): {len(glyphs_by_class[NON_GDT_INDEX])} variant")
    else:
        print(f"Použité fonty ({len(fallback_names)}): {fallback_names}")
    print(f"  Systémové negativní znaky (a-z, A-Z, 2-9): {len(sys_neg_glyphs)} variant z {len(sys_neg_fonts)} fontů")
    return glyphs_by_class, sys_neg_glyphs


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    tip: tuple[float, float],
    angle_rad: float,
    length: float,
    width: float,
    th: int,
    filled: bool = True,
):
    tx, ty = tip
    bx = tx - length * math.cos(angle_rad)
    by = ty - length * math.sin(angle_rad)
    nx = -math.sin(angle_rad) * (width * 0.5)
    ny = math.cos(angle_rad) * (width * 0.5)
    p1 = (bx + nx, by + ny)
    p2 = (bx - nx, by - ny)
    if filled:
        draw.polygon([(tx, ty), p1, p2], fill=255)
    else:
        draw.line([p1, (tx, ty), p2], fill=255, width=th)


def _draw_parametric_symbol(
    draw: ImageDraw.ImageDraw,
    name: str,
    cx: float,
    cy: float,
    sc: float,
    th: int,
    rng: random.Random,
):
    """Vykreslí parametrický ISO 1101 / ASME Y14.5 symbol na plátně 96×96 px."""
    if name == "straightness":
        hw = rng.uniform(25.0, 35.0) * sc
        draw.line([(cx - hw, cy), (cx + hw, cy)], fill=255, width=th)

    elif name == "flatness":
        w = rng.uniform(22.0, 30.0) * sc
        h = rng.uniform(13.0, 19.5) * sc
        skew = rng.uniform(7.5, 14.0) * sc
        pts = [
            (cx - w + skew, cy - h),
            (cx + w + skew, cy - h),
            (cx + w - skew, cy + h),
            (cx - w - skew, cy + h),
        ]
        draw.polygon(pts, outline=255, width=th)

    elif name == "circularity":
        r = rng.uniform(21.5, 29.5) * sc
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=th)

    elif name == "cylindricity":
        r = rng.uniform(14.0, 20.0) * sc
        L = rng.uniform(26.0, 33.0) * sc
        ang = math.radians(rng.uniform(55.0, 68.0))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=th)
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        off_x = (r + rng.uniform(3.0, 6.5) * sc) / math.sin(ang)
        draw.line([(cx - off_x - dx, cy + dy), (cx - off_x + dx, cy - dy)], fill=255, width=th)
        draw.line([(cx + off_x - dx, cy + dy), (cx + off_x + dx, cy - dy)], fill=255, width=th)

    elif name == "profile_line":
        r = rng.uniform(22.5, 30.0) * sc
        cy_a = cy + rng.uniform(9.5, 14.0) * sc
        draw.arc([cx - r, cy_a - r, cx + r, cy_a + r], start=180, end=360, fill=255, width=th)

    elif name == "profile_surface":
        r = rng.uniform(22.5, 30.0) * sc
        cy_a = cy + rng.uniform(9.5, 14.0) * sc
        draw.arc([cx - r, cy_a - r, cx + r, cy_a + r], start=180, end=360, fill=255, width=th)
        draw.line([(cx - r, cy_a), (cx + r, cy_a)], fill=255, width=th)

    elif name == "parallelism":
        ang = math.radians(rng.uniform(55.0, 72.0))
        L = rng.uniform(25.5, 31.5) * sc
        sep = rng.uniform(8.0, 13.5) * sc
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        for sgn in (-1.0, 1.0):
            ox = sgn * sep
            draw.line([(cx + ox - dx, cy + dy), (cx + ox + dx, cy - dy)], fill=255, width=th)

    elif name == "perpendicularity":
        w = rng.uniform(22.5, 30.0) * sc
        h = rng.uniform(22.5, 29.0) * sc
        draw.line([(cx - w, cy + h), (cx + w, cy + h)], fill=255, width=th)
        draw.line([(cx, cy + h), (cx, cy - h)], fill=255, width=th)

    elif name == "angularity":
        w = rng.uniform(22.5, 30.0) * sc
        h = rng.uniform(19.5, 26.0) * sc
        top_x = cx + w * rng.uniform(0.55, 0.95)
        draw.line([(cx - w, cy + h), (cx + w, cy + h)], fill=255, width=th)
        draw.line([(cx - w, cy + h), (top_x, cy - h)], fill=255, width=th)

    elif name == "position":
        r = rng.uniform(15.5, 21.5) * sc
        arm = rng.uniform(26.0, 33.0) * sc
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=255, width=th)
        draw.line([(cx - arm, cy), (cx + arm, cy)], fill=255, width=th)
        draw.line([(cx, cy - arm), (cx, cy + arm)], fill=255, width=th)

    elif name == "concentricity":
        r_out = rng.uniform(22.5, 29.5) * sc
        r_in = r_out * rng.uniform(0.36, 0.58)
        draw.ellipse([cx - r_out, cy - r_out, cx + r_out, cy + r_out], outline=255, width=th)
        draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], outline=255, width=th)

    elif name == "symmetry":
        w_mid = rng.uniform(26.0, 33.0) * sc
        w_out = w_mid * rng.uniform(0.52, 0.72)
        gap = rng.uniform(9.0, 13.5) * sc
        draw.line([(cx - w_mid, cy), (cx + w_mid, cy)], fill=255, width=th)
        draw.line([(cx - w_out, cy - gap), (cx + w_out, cy - gap)], fill=255, width=th)
        draw.line([(cx - w_out, cy + gap), (cx + w_out, cy + gap)], fill=255, width=th)

    elif name == "circular_runout":
        ang = math.radians(rng.uniform(44.0, 66.0))
        L = rng.uniform(25.5, 31.5) * sc
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        p0 = (cx - dx, cy + dy)
        p1 = (cx + dx, cy - dy)
        draw.line([p0, p1], fill=255, width=th)
        _draw_arrow(
            draw,
            p1,
            -ang,
            rng.uniform(12.5, 17.5) * sc,
            rng.uniform(7.5, 10.8) * sc,
            th,
            filled=rng.random() < 0.75,
        )

    elif name == "total_runout":
        ang = math.radians(rng.uniform(46.0, 66.0))
        L = rng.uniform(23.0, 28.5) * sc
        sep = rng.uniform(9.0, 13.0) * sc
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        tips = []
        filled = rng.random() < 0.75
        for sgn in (-1.0, 1.0):
            ox = sgn * sep
            p0 = (cx + ox - dx, cy + dy)
            p1 = (cx + ox + dx, cy - dy)
            draw.line([p0, p1], fill=255, width=th)
            _draw_arrow(draw, p1, -ang, rng.uniform(12.0, 15.8) * sc, rng.uniform(7.2, 9.8) * sc, th, filled=filled)
            tips.append(p0)
        draw.line([tips[0], tips[1]], fill=255, width=th)

    elif name == "plus_minus":
        # Široká variabilita CAD SHX/ISOCP/Arial ± (včetně těsného odstupu mezi + a _ jako v OCR omylech '=' a '1')
        hw = rng.uniform(16.0, 26.0) * sc
        vh = rng.uniform(14.0, 24.0) * sc
        cy_plus = cy - rng.uniform(4.5, 11.0) * sc
        y_bar = cy_plus + vh + rng.uniform(5.5, 13.0) * sc
        y_bar = min(cy + 34.0 * sc, y_bar)
        draw.line([(cx - hw, cy_plus), (cx + hw, cy_plus)], fill=255, width=th)
        draw.line([(cx, cy_plus - vh), (cx, cy_plus + vh)], fill=255, width=th)
        draw.line([(cx - hw, y_bar), (cx + hw, y_bar)], fill=255, width=th)

    elif name == "plus":
        hw = rng.uniform(16.0, 26.0) * sc
        vh = rng.uniform(16.0, 26.0) * sc
        draw.line([(cx - hw, cy), (cx + hw, cy)], fill=255, width=th)
        draw.line([(cx, cy - vh), (cx, cy + vh)], fill=255, width=th)

    elif name == "minus":
        hw = rng.uniform(13.0, 22.0) * sc
        draw.line([(cx - hw, cy), (cx + hw, cy)], fill=255, width=th)

    elif name == "equals":
        hw = rng.uniform(16.0, 26.0) * sc
        sep = rng.uniform(6.5, 13.0) * sc
        draw.line([(cx - hw, cy - sep), (cx + hw, cy - sep)], fill=255, width=th)
        draw.line([(cx - hw, cy + sep), (cx + hw, cy + sep)], fill=255, width=th)

    elif name == "diameter":
        rx = rng.uniform(16.0, 24.0) * sc
        ry = rx * rng.uniform(0.95, 1.25)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=255, width=th)
        ang = math.radians(rng.uniform(48.0, 68.0))
        L = max(rx, ry) * rng.uniform(1.22, 1.52)
        dx = L * math.cos(ang)
        dy = L * math.sin(ang)
        draw.line([(cx - dx, cy + dy), (cx + dx, cy - dy)], fill=255, width=th)

    elif name == "zero":
        rx = rng.uniform(15.0, 22.0) * sc
        ry = rx * rng.uniform(1.15, 1.55)
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=255, width=th)

    elif name == "one":
        hh = rng.uniform(22.0, 31.0) * sc
        draw.line([(cx, cy - hh), (cx, cy + hh)], fill=255, width=th)
        # Horní šikmý praporek '1'
        if rng.random() < 0.85:
            fw = rng.uniform(10.0, 17.0) * sc
            fh = rng.uniform(8.0, 15.0) * sc
            draw.line([(cx, cy - hh), (cx - fw, cy - hh + fh)], fill=255, width=th)
        # Volitelná dolní patka '1'
        if rng.random() < 0.55:
            bw = rng.uniform(10.0, 17.0) * sc
            draw.line([(cx - bw, cy + hh), (cx + bw, cy + hh)], fill=255, width=th)

    elif name == "multiply":
        arm = rng.uniform(15.0, 26.0) * sc
        ang = math.radians(rng.uniform(38.0, 52.0))
        dx = arm * math.cos(ang)
        dy = arm * math.sin(ang)
        # Tenčí CAD tah i silnější písmo
        m_th = max(2, th - rng.choice([0, 1, 1]))
        draw.line([(cx - dx, cy - dy), (cx + dx, cy + dy)], fill=255, width=m_th)
        draw.line([(cx - dx, cy + dy), (cx + dx, cy - dy)], fill=255, width=m_th)

    elif name == "degree":
        r = rng.uniform(8.5, 15.0) * sc
        cy_d = cy - rng.uniform(0.0, 14.0) * sc
        draw.ellipse([cx - r, cy_d - r, cx + r, cy_d + r], outline=255, width=th)

    elif name == "radius_r":
        w = rng.uniform(15.0, 22.0) * sc
        h = rng.uniform(22.0, 30.0) * sc
        x_l = cx - w * 0.65
        y_t = cy - h
        y_b = cy + h
        y_m = cy + rng.uniform(-3.0, 3.0) * sc
        r_bowl = max(6.0, (y_m - y_t) * 0.5)
        draw.line([(x_l, y_b), (x_l, y_t)], fill=255, width=th)
        draw.line([(x_l, y_t), (x_l + w * 0.75, y_t)], fill=255, width=th)
        draw.line([(x_l, y_m), (x_l + w * 0.75, y_m)], fill=255, width=th)
        draw.arc(
            [x_l + w * 0.75 - r_bowl, y_t, x_l + w * 0.75 + r_bowl, y_m],
            start=270,
            end=90,
            fill=255,
            width=th,
        )
        draw.line([(x_l + w * 0.55, y_m), (x_l + w * 1.25, y_b)], fill=255, width=th)

    elif name == "counterbore":
        w = rng.uniform(18.0, 26.0) * sc
        h = rng.uniform(16.0, 25.0) * sc
        draw.line([(cx - w, cy - h), (cx - w, cy + h)], fill=255, width=th)
        draw.line([(cx - w, cy + h), (cx + w, cy + h)], fill=255, width=th)
        draw.line([(cx + w, cy + h), (cx + w, cy - h)], fill=255, width=th)

    elif name == "countersink":
        w = rng.uniform(18.0, 27.0) * sc
        h = rng.uniform(16.0, 25.0) * sc
        draw.line([(cx - w, cy - h), (cx, cy + h)], fill=255, width=th)
        draw.line([(cx, cy + h), (cx + w, cy - h)], fill=255, width=th)

    elif name == "depth":
        w = rng.uniform(16.0, 25.0) * sc
        h = rng.uniform(20.0, 28.0) * sc
        draw.line([(cx - w, cy - h), (cx + w, cy - h)], fill=255, width=th)
        draw.line([(cx, cy - h), (cx, cy + h)], fill=255, width=th)
        _draw_arrow(
            draw,
            (cx, cy + h),
            math.pi * 0.5,
            rng.uniform(11.0, 16.0) * sc,
            rng.uniform(9.0, 14.0) * sc,
            th,
            filled=rng.random() < 0.5,
        )

    else:  # non_gdt: šrafování, prázdná buňka, rámečky, nekolizní písmena/čísla, náhodné tahy
        mode = rng.randint(0, 5)
        if mode == 0:
            pass
        elif mode == 1:
            for k in range(-4, 5):
                off = k * rng.randint(12, 20)
                draw.line([(0, off), (96, 96 + off)], fill=255, width=rng.choice([2, 3]))
        elif mode == 2:
            draw.rectangle([18, 18, 78, 78], outline=255, width=th)
        elif mode == 3:
            draw.line([(24, 20), (24, 76), (70, 76)], fill=255, width=th)
        elif mode == 4:
            ch = rng.choice(list("ABHMNPSW23456789"))
            draw.text((cx, cy), ch, fill=255, anchor="mm")
        else:
            for _ in range(rng.randint(1, 3)):
                draw.line(
                    [(rng.randint(8, 88), rng.randint(8, 88)), (rng.randint(8, 88), rng.randint(8, 88))],
                    fill=255,
                    width=th,
                )


def _apply_profile_degradations(
    pil: Image.Image,
    draw: ImageDraw.ImageDraw,
    canvas_size: int,
    profile_name: str,
    rng: random.Random,
    allow_frame_border: bool = True,
) -> np.ndarray:
    """Aplikuje řízenou kombinaci vad podle zvoleného profilu obtížnosti."""
    cfg = SEVERITY_PROFILES[profile_name]
    S = canvas_size

    # 1. Okrajové linky rámečku buňky zasahující do výřezu (jen u GD&T buněk; u CAD znaků jen občasná kótovací čára)
    b_prob = cfg["border_prob"] if allow_frame_border else cfg["border_prob"] * 0.15
    if rng.random() < b_prob:
        b_th = rng.choice([2, 3, 4])
        if rng.random() < 0.55:
            y_b = rng.randint(0, 5)
            draw.line([(0, y_b), (S - 1, y_b)], fill=255, width=b_th)
        if rng.random() < 0.55:
            y_b = S - 1 - rng.randint(0, 5)
            draw.line([(0, y_b), (S - 1, y_b)], fill=255, width=b_th)
        if rng.random() < 0.55:
            x_b = rng.randint(0, 5)
            draw.line([(x_b, 0), (x_b, S - 1)], fill=255, width=b_th)
        if rng.random() < 0.55:
            x_b = S - 1 - rng.randint(0, 5)
            draw.line([(x_b, 0), (x_b, S - 1)], fill=255, width=b_th)

    # 2. Cizí čáry procházející buňkou (šrafování, osová čára nebo pomocná čára kóty)
    if rng.random() < cfg["cross_line_prob"]:
        num_lines = 2 if (profile_name == "extreme_combo" and rng.random() < 0.35) else 1
        for _ in range(num_lines):
            line_val = rng.randint(110, 220)
            if rng.random() < 0.65:
                offset = rng.randint(-S // 2, S // 2)
                if rng.random() < 0.5:
                    draw.line([(offset, 0), (S + offset, S)], fill=line_val, width=2)
                else:
                    draw.line([(offset, S), (S + offset, 0)], fill=line_val, width=2)
            else:
                pos = rng.choice([rng.randint(6, 18), rng.randint(S - 18, S - 6)])
                if rng.random() < 0.5:
                    draw.line([(0, pos), (S, pos)], fill=line_val, width=2)
                else:
                    draw.line([(pos, 0), (pos, S)], fill=line_val, width=2)

    # 3. Výpadky toneru / přerušené tahy (1–4 drobné mezery uvnitř znaku)
    if rng.random() < cfg["dropout_prob"]:
        max_gaps = 4 if profile_name == "extreme_combo" else 2
        for _ in range(rng.randint(1, max_gaps)):
            gx = rng.randint(16, S - 16)
            gy = rng.randint(16, S - 16)
            gw = rng.randint(2, 5)
            gh = rng.randint(2, 5)
            draw.rectangle([gx, gy, gx + gw, gy + gh], fill=0)

    # 4. Pootočení a afinní zkosení (shear)
    max_rot = cfg["rot_deg"]
    if max_rot > 0.0 and rng.random() < 0.75:
        pil = pil.rotate(rng.uniform(-max_rot, max_rot), resample=Image.Resampling.BILINEAR, fillcolor=0)
    max_sh = cfg["shear"]
    if max_sh > 0.0 and rng.random() < 0.45:
        sh_x = rng.uniform(-max_sh, max_sh)
        sh_y = rng.uniform(-max_sh, max_sh)
        half = S * 0.5
        pil = pil.transform(
            (S, S),
            Image.Transform.AFFINE,
            (1, sh_x, -sh_x * half, sh_y, 1, -sh_y * half),
            fillcolor=0,
        )

    # 5. Morfologie: zesílení (rozpitý toner) nebo zeslabení (tenké CAD pero)
    if rng.random() < cfg["morph_prob"]:
        if rng.random() < 0.5:
            pil = pil.filter(ImageFilter.MaxFilter(3))
        else:
            eroded = pil.filter(ImageFilter.MinFilter(3))
            # Nesmíme zcela vymazat tenké CAD fonty (ISOCP / SWGDT) — kontrolujeme střed bez rámečků
            m = S // 6
            pre_center = np.asarray(pil)[m : S - m, m : S - m]
            post_center = np.asarray(eroded)[m : S - m, m : S - m]
            pre_ink = int(np.count_nonzero(pre_center > 64))
            post_ink = int(np.count_nonzero(post_center > 64))
            if int(post_center.max()) >= 120 and (pre_ink == 0 or post_ink >= max(12, int(pre_ink * 0.25))):
                pil = eroded

    # 6. Simulace nízkého DPI skenu / PDF rasterizace
    if rng.random() < cfg["low_dpi_prob"]:
        min_sz = 16 if profile_name == "extreme_combo" else 22
        mid_sz = rng.randint(min_sz, 42)
        pil = pil.resize((mid_sz, mid_sz), resample=Image.Resampling.BILINEAR)

    if rng.random() < cfg["blur_prob"]:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.95)))

    pil_32 = pil.resize((32, 32), resample=Image.Resampling.BILINEAR)

    # 7. Ztrátová JPEG komprese v paměti
    if rng.random() < cfg["jpeg_prob"]:
        q_low = 30 if profile_name == "extreme_combo" else 55
        buf = io.BytesIO()
        pil_32.save(buf, format="JPEG", quality=rng.randint(q_low, 82))
        buf.seek(0)
        pil_32 = Image.open(buf).convert("L")

    small = np.asarray(pil_32, dtype=np.float32) / 255.0

    # 8. Náhodné binární prahování nebo aditivní Gaussův šum
    if rng.random() < cfg["thresh_prob"]:
        center_mx = float(small[5:27, 5:27].max())
        if center_mx >= 0.25:
            thr = min(rng.uniform(0.28, 0.50), center_mx * 0.55)
            small = (small >= thr).astype(np.float32)
    elif rng.random() < cfg["noise_prob"]:
        sigma = 0.055 if profile_name == "extreme_combo" else 0.03
        noise = np.random.normal(0.0, rng.uniform(0.008, sigma), small.shape).astype(np.float32)
        small = np.clip(small + noise, 0.0, 1.0)

    return np.clip(small * rng.uniform(0.75, 1.15), 0.0, 1.0)


def render_gdt_symbol_sample(
    class_idx: int,
    rng: random.Random,
    font_glyphs: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]],
    profile_name: str = "medium",
    sys_neg_glyphs: list[tuple[ImageFont.FreeTypeFont, str]] | None = None,
    return_meta: bool = False,
):
    S = 96
    pil = Image.new("L", (S, S), 0)
    draw = ImageDraw.Draw(pil)

    max_shift = SEVERITY_PROFILES[profile_name]["shift_px"]
    cx = S * 0.5 + rng.uniform(-max_shift, max_shift)
    cy = S * 0.5 + rng.uniform(-max_shift, max_shift)
    sc = rng.uniform(0.70, 1.08)
    is_cad_sym = class_idx >= GDT_ONLY_COUNT
    th = rng.choice([2, 2, 3, 3, 4, 5, 6]) if is_cad_sym else rng.choice([3, 3, 4, 4, 5, 6])

    meta: tuple[str, str, str] = ("parametric", "", "")
    candidates = font_glyphs.get(class_idx, [])
    if class_idx == NON_GDT_INDEX:
        # 50 % běžné systémové znaky (a-z, A-Z, 2-9, interpunkce), 20 % mapované CAD non_gdt, 30 % šrafy/rámečky/prázdné
        r = rng.random()
        if sys_neg_glyphs and r < 0.50:
            fnt, ch = rng.choice(sys_neg_glyphs)
            draw.text((cx, cy), ch, fill=255, font=fnt, anchor="mm")
            arr = _apply_profile_degradations(pil, draw, S, profile_name, rng, allow_frame_border=False)
            meta = ("sys_neg", Path(str(getattr(fnt, "path", ""))).name.lower(), ch)
            return (arr, meta) if return_meta else arr
        elif candidates and r < 0.70:
            fnt, ch = rng.choice(candidates)
            draw.text((cx, cy), ch, fill=255, font=fnt, anchor="mm")
            meta = ("map", Path(str(getattr(fnt, "path", ""))).name.lower(), ch)
        else:
            _draw_parametric_symbol(draw, GDT_CLASSES[class_idx][0], cx, cy, sc, th, rng)
        arr = _apply_profile_degradations(pil, draw, S, profile_name, rng, allow_frame_border=True)
        return (arr, meta) if return_meta else arr

    font_prob = 0.50
    if candidates and rng.random() < font_prob:
        fnt, ch = rng.choice(candidates)
        draw.text((cx, cy), ch, fill=255, font=fnt, anchor="mm")
        meta = ("map", Path(str(getattr(fnt, "path", ""))).name.lower(), ch)
    else:
        _draw_parametric_symbol(draw, GDT_CLASSES[class_idx][0], cx, cy, sc, th, rng)

    arr = _apply_profile_degradations(pil, draw, S, profile_name, rng, allow_frame_border=not is_cad_sym)
    return (arr, meta) if return_meta else arr


# ---------------------------------------------------------------------------
# Sample sheet visualization (no PyTorch required)
# ---------------------------------------------------------------------------

def _load_ui_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path(os.environ.get("WINDIR", "")) / "Fonts" / "segoeui.ttf",
        Path(os.environ.get("WINDIR", "")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                pass
    return ImageFont.load_default()


def generate_sample_sheet(
    set_name: str,
    out_path: Path,
    font_glyphs: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]],
    rows: int = 20,
    cols: int = 25,
    scale: int = 2,
    seed: int = 42,
    order: str = "by-class",
    paper_style: bool = False,
    sys_neg_glyphs: list[tuple[ImageFont.FreeTypeFont, str]] | None = None,
) -> Path:
    """
    Vygeneruje přehledový kontaktní list (výchozí 20 × 25 = 500 vzorků)
    pro vizuální kontrolu syntetických trénovacích dat bez spouštění trénování.
    """
    rng = random.Random(seed)
    np.random.seed(seed)

    total = rows * cols
    num_classes = len(GDT_CLASSES)

    # Rovnoměrné rozdělení všech 15 tříd napříč 20 × 25 = 500 dlaždicemi
    base_per_class, rem = divmod(total, num_classes)
    class_plan: list[int] = []
    for c_idx in range(num_classes):
        cnt = base_per_class + (1 if c_idx < rem else 0)
        class_plan.extend([c_idx] * cnt)
    if order == "random":
        rng.shuffle(class_plan)

    tile_px = max(32, int(32 * scale))
    label_h = 14
    cell_w = tile_px
    cell_h = tile_px + label_h
    gap = 4
    pad = 12
    header_h = 40

    img_w = pad * 2 + cols * cell_w + (cols - 1) * gap
    img_h = header_h + pad + rows * cell_h + (rows - 1) * gap + pad

    bg_color = (242, 244, 247) if paper_style else (24, 26, 30)
    hdr_color = (25, 29, 36) if paper_style else (238, 240, 244)
    sub_color = (90, 98, 110) if paper_style else (150, 158, 170)
    cap_bg = (226, 230, 236) if paper_style else (38, 41, 48)
    cap_fg = (35, 42, 54) if paper_style else (204, 210, 220)
    border_col = (195, 202, 212) if paper_style else (64, 69, 79)

    sheet = Image.new("RGB", (img_w, img_h), bg_color)
    draw = ImageDraw.Draw(sheet)

    title_font = _load_ui_font(16)
    sub_font = _load_ui_font(12)
    cap_font = _load_ui_font(10)

    mode_str = "paper view (black ink on white)" if paper_style else "raw 32x32 CNN input (white ink on black)"
    title_text = f"GD&T Synthetic Samples — [{set_name}]  ({rows} x {cols} = {total} tiles)"
    sub_text = f"order: {order}  |  tile: 32x32 @ {scale}x nearest  |  {mode_str}"
    draw.text((pad, 8), title_text, fill=hdr_color, font=title_font)
    draw.text((pad, 27), sub_text, fill=sub_color, font=sub_font)

    mixed_profiles = list(MIXED_PHASE2_WEIGHTS.keys())
    mixed_weights = [MIXED_PHASE2_WEIGHTS[p] for p in mixed_profiles]

    for idx, c_idx in enumerate(class_plan):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + gap)
        y0 = header_h + pad + r * (cell_h + gap)

        if set_name == "mixed":
            prof = rng.choices(mixed_profiles, weights=mixed_weights, k=1)[0]
        else:
            prof = set_name

        arr = render_gdt_symbol_sample(
            c_idx, rng, font_glyphs, profile_name=prof, sys_neg_glyphs=sys_neg_glyphs
        )
        if paper_style:
            arr_u8 = np.clip((1.0 - arr) * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr_u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)

        tile_img = Image.fromarray(arr_u8, mode="L").convert("RGB")
        if tile_px != 32:
            tile_img = tile_img.resize((tile_px, tile_px), resample=Image.Resampling.NEAREST)

        # Horní štítek buňky (krátký kód třídy, nikdy nepřekrývá samotný 32×32 symbol)
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + label_h - 1], fill=cap_bg)
        short_code = GDT_SHORT_CODES.get(GDT_CLASSES[c_idx][0], "?")
        label_txt = f"{short_code} · {prof[0].upper()}" if set_name == "mixed" else short_code
        draw.text((x0 + 3, y0 + 1), label_txt, fill=cap_fg, font=cap_font)

        sheet.paste(tile_img, (x0, y0 + label_h))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=border_col, width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path), format="PNG", optimize=True)
    return out_path


def generate_all_sample_sheets(
    sets: list[str],
    out_dir: Path,
    rows: int = 20,
    cols: int = 25,
    scale: int = 2,
    seed: int = 42,
    order: str = "by-class",
    paper_style: bool = False,
    allow_download_fonts: bool = True,
    font_map_path: Path | None = None,
) -> list[Path]:
    font_glyphs, sys_neg_glyphs = _discover_font_glyphs(
        allow_download=allow_download_fonts, font_map_path=font_map_path
    )
    total_font_variants = sum(len(v) for k, v in font_glyphs.items() if k != NON_GDT_INDEX)
    print(f"Nalezeno {total_font_variants} fontových variant glyfů ISO 1101 + CAD.")

    outputs: list[Path] = []
    for i, set_name in enumerate(sets):
        out_path = out_dir / f"gdt_samples_{set_name}_{rows}x{cols}.png"
        generate_sample_sheet(
            set_name=set_name,
            out_path=out_path,
            font_glyphs=font_glyphs,
            rows=rows,
            cols=cols,
            scale=scale,
            seed=seed + i * 100,
            order=order,
            paper_style=paper_style,
            sys_neg_glyphs=sys_neg_glyphs,
        )
        print(f"  Uložen sample sheet: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
        outputs.append(out_path)
    return outputs


def save_ok_nok_eval_sheet(
    out_path: Path,
    title: str,
    subtitle: str,
    tiles_arr: np.ndarray,
    true_labels: list[str],
    pred_labels: list[str],
    confs: list[float],
    is_ok_flags: list[bool],
    rows: int = 12,
    cols: int = 20,
    scale: int = 2,
    paper_style: bool = True,
) -> Path:
    """
    Vykreslí přehledový OK/NOK kontaktní list hodnocení modelu:
    - NOK chyby jsou řazeny jako první (červený štítek 'TRUE->PRED xx%' a červený rámeček),
    - následují OK nálezy (zelený štítek 'OK TRUE xx%' a zelený rámeček).
    """
    total_slots = max(1, rows * cols)
    n_avail = len(true_labels)
    if n_avail == 0:
        return out_path

    nok_indices = [i for i, ok in enumerate(is_ok_flags) if not ok]
    ok_indices = [i for i, ok in enumerate(is_ok_flags) if ok]

    # Zobrazíme všechny NOK chyby (až do 75 % plochy listu, aby zůstalo místo i na ukázku OK), zbytek doplníme OK
    max_nok_slots = min(len(nok_indices), max(1, int(total_slots * 0.75))) if ok_indices else min(len(nok_indices), total_slots)
    if len(nok_indices) > max_nok_slots:
        step = len(nok_indices) / float(max_nok_slots)
        picked_nok = [nok_indices[int(k * step)] for k in range(max_nok_slots)]
    else:
        picked_nok = list(nok_indices)

    rem = total_slots - len(picked_nok)
    if len(ok_indices) > rem and rem > 0:
        step = len(ok_indices) / float(rem)
        picked_ok = [ok_indices[int(k * step)] for k in range(rem)]
    else:
        picked_ok = ok_indices[:rem]

    chosen = picked_nok + picked_ok
    actual_rows = max(1, math.ceil(len(chosen) / cols))

    tile_px = 32 * max(1, scale)
    label_h = 16
    cell_w = max(tile_px, 82)
    cell_h = tile_px + label_h
    gap = 4
    pad = 12
    header_h = 54

    sheet_w = pad * 2 + cols * cell_w + (cols - 1) * gap
    sheet_h = header_h + pad * 2 + actual_rows * cell_h + (actual_rows - 1) * gap

    bg_color = (245, 247, 250) if paper_style else (22, 24, 29)
    hdr_color = (18, 22, 28) if paper_style else (238, 242, 248)
    sub_color = (80, 88, 102) if paper_style else (160, 168, 182)

    sheet = Image.new("RGB", (sheet_w, sheet_h), bg_color)
    draw = ImageDraw.Draw(sheet)
    title_font = _load_ui_font(15)
    sub_font = _load_ui_font(11)
    cap_font = _load_ui_font(9)

    draw.text((pad, 8), title, fill=hdr_color, font=title_font)
    draw.text((pad, 28), subtitle, fill=sub_color, font=sub_font)

    for slot_i, idx in enumerate(chosen):
        r = slot_i // cols
        c = slot_i % cols
        x0 = pad + c * (cell_w + gap)
        y0 = header_h + pad + r * (cell_h + gap)

        arr = tiles_arr[idx]
        if arr.ndim == 3:
            arr = arr[0]
        if paper_style:
            arr_u8 = np.clip((1.0 - arr) * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr_u8 = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        tile_img = Image.fromarray(arr_u8, mode="L").convert("RGB")
        if tile_px != 32:
            tile_img = tile_img.resize((tile_px, tile_px), resample=Image.Resampling.NEAREST)

        ok = is_ok_flags[idx]
        pct = int(round(confs[idx] * 100.0))
        if ok:
            banner_bg = (22, 138, 75)
            border_col = (22, 138, 75)
            cap_txt = f"OK {true_labels[idx]} {pct}%"
        else:
            banner_bg = (204, 41, 54)
            border_col = (204, 41, 54)
            cap_txt = f"{true_labels[idx]}>{pred_labels[idx]} {pct}%"

        tile_bg = (255, 255, 255) if paper_style else (0, 0, 0)
        draw.rectangle([x0, y0 + label_h, x0 + cell_w - 1, y0 + cell_h - 1], fill=tile_bg)
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + label_h - 1], fill=banner_bg)
        draw.text((x0 + 3, y0 + 2), cap_txt, fill=(255, 255, 255), font=cap_font)
        sheet.paste(tile_img, (x0 + (cell_w - tile_px) // 2, y0 + label_h))
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=border_col, width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(out_path), format="PNG", optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# Multi-core synthetic dataset generation workers (ProcessPoolExecutor)
# ---------------------------------------------------------------------------

_WORKER_FONT_GLYPHS: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]] = {}
_WORKER_SYS_NEG_GLYPHS: list[tuple[ImageFont.FreeTypeFont, str]] = []


def _glyphs_to_specs(
    font_glyphs: dict[int, list[tuple[ImageFont.FreeTypeFont, str]]],
    sys_neg_glyphs: list[tuple[ImageFont.FreeTypeFont, str]],
) -> tuple[dict[int, list[tuple[str, int, str]]], list[tuple[str, int, str]]]:
    spec_map: dict[int, list[tuple[str, int, str]]] = {}
    for c_idx, items in font_glyphs.items():
        spec_map[c_idx] = [(str(fnt.path), int(fnt.size), ch) for fnt, ch in items if getattr(fnt, "path", None)]
    neg_specs = [(str(fnt.path), int(fnt.size), ch) for fnt, ch in sys_neg_glyphs if getattr(fnt, "path", None)]
    return spec_map, neg_specs


def _init_sample_worker(
    font_spec_map: dict[int, list[tuple[str, int, str]]],
    sys_neg_specs: list[tuple[str, int, str]],
):
    global _WORKER_FONT_GLYPHS, _WORKER_SYS_NEG_GLYPHS
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _get_fnt(path_str: str, size: int) -> ImageFont.FreeTypeFont | None:
        key = (path_str, size)
        if key not in font_cache:
            try:
                font_cache[key] = ImageFont.truetype(path_str, size)
            except Exception:
                return None
        return font_cache[key]

    _WORKER_FONT_GLYPHS = {}
    for c_idx, specs in font_spec_map.items():
        loaded = []
        for path_str, size, ch in specs:
            fnt = _get_fnt(path_str, size)
            if fnt is not None:
                loaded.append((fnt, ch))
        _WORKER_FONT_GLYPHS[c_idx] = loaded

    _WORKER_SYS_NEG_GLYPHS = []
    for path_str, size, ch in sys_neg_specs:
        fnt = _get_fnt(path_str, size)
        if fnt is not None:
            _WORKER_SYS_NEG_GLYPHS.append((fnt, ch))


def _worker_render_class_batch(
    task: tuple[int, int, int, list[str], list[float]],
) -> tuple[int, np.ndarray]:
    c_idx, count, task_seed, profiles, probs = task
    rng = random.Random(task_seed)
    np.random.seed(task_seed % (2**31 - 1))
    out = np.empty((count, 32, 32), dtype=np.float32)
    single_prof = len(profiles) == 1
    for i in range(count):
        prof = profiles[0] if single_prof else rng.choices(profiles, weights=probs, k=1)[0]
        out[i] = render_gdt_symbol_sample(
            c_idx, rng, _WORKER_FONT_GLYPHS, profile_name=prof, sys_neg_glyphs=_WORKER_SYS_NEG_GLYPHS
        )
    return c_idx, out


def _worker_render_class_batch_with_meta(
    task: tuple[int, int, int, list[str], list[float]],
) -> tuple[int, np.ndarray, list[tuple[str, str, str]]]:
    c_idx, count, task_seed, profiles, probs = task
    rng = random.Random(task_seed)
    np.random.seed(task_seed % (2**31 - 1))
    out = np.empty((count, 32, 32), dtype=np.float32)
    metas: list[tuple[str, str, str]] = []
    single_prof = len(profiles) == 1
    for i in range(count):
        prof = profiles[0] if single_prof else rng.choices(profiles, weights=probs, k=1)[0]
        arr, meta = render_gdt_symbol_sample(
            c_idx,
            rng,
            _WORKER_FONT_GLYPHS,
            profile_name=prof,
            sys_neg_glyphs=_WORKER_SYS_NEG_GLYPHS,
            return_meta=True,
        )
        out[i] = arr
        metas.append(meta)
    return c_idx, out, metas


def _worker_render_sys_neg_batch(task: tuple[int, int]) -> tuple[np.ndarray, list[str]]:
    count, task_seed = task
    rng = random.Random(task_seed)
    np.random.seed(task_seed % (2**31 - 1))
    profiles = ["clean", "medium", "hard"]
    weights = [0.35, 0.45, 0.20]
    out = np.empty((count, 32, 32), dtype=np.float32)
    chars_used: list[str] = []
    S = 96
    for i in range(count):
        prof = rng.choices(profiles, weights=weights, k=1)[0]
        pil = Image.new("L", (S, S), 0)
        draw = ImageDraw.Draw(pil)
        max_shift = SEVERITY_PROFILES[prof]["shift_px"]
        cx = S * 0.5 + rng.uniform(-max_shift, max_shift)
        cy = S * 0.5 + rng.uniform(-max_shift, max_shift)
        fnt, ch = rng.choice(_WORKER_SYS_NEG_GLYPHS)
        draw.text((cx, cy), ch, fill=255, font=fnt, anchor="mm")
        out[i] = _apply_profile_degradations(pil, draw, S, prof, rng, allow_frame_border=False)
        chars_used.append(ch)
    return out, chars_used


# ---------------------------------------------------------------------------
# ONNX serializer & CNN training (PyTorch imported lazily only when training)
# ---------------------------------------------------------------------------

def _varint(val: int) -> bytes:
    if val < 0:
        val = (1 << 64) + val
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tag(field_no: int, wire_type: int) -> bytes:
    return _varint((field_no << 3) | wire_type)


def _bytes_field(field_no: int, data: bytes) -> bytes:
    return _tag(field_no, 2) + _varint(len(data)) + data


def _str_field(field_no: int, text: str) -> bytes:
    return _bytes_field(field_no, text.encode("utf-8"))


def _int_field(field_no: int, val: int) -> bytes:
    return _tag(field_no, 0) + _varint(val)


def _float_field(field_no: int, val: float) -> bytes:
    return _tag(field_no, 5) + struct.pack("<f", float(val))


def _packed_ints_field(field_no: int, vals: list[int]) -> bytes:
    return _bytes_field(field_no, b"".join(_varint(v) for v in vals))


def _attr_int(name: str, val: int) -> bytes:
    return _str_field(1, name) + _int_field(3, val) + _int_field(20, 2)


def _attr_float(name: str, val: float) -> bytes:
    return _str_field(1, name) + _float_field(2, val) + _int_field(20, 1)


def _attr_ints(name: str, vals: list[int]) -> bytes:
    return _str_field(1, name) + _packed_ints_field(8, vals) + _int_field(20, 7)


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return (
        _packed_ints_field(1, list(arr_f32.shape))
        + _int_field(2, 1)
        + _str_field(8, name)
        + _bytes_field(9, arr_f32.tobytes())
    )


def _value_info_proto(name: str, dims: list[int | str]) -> bytes:
    dim_msgs = [
        _bytes_field(1, _int_field(1, d) if isinstance(d, int) else _str_field(2, str(d)))
        for d in dims
    ]
    tensor_type = _int_field(1, 1) + _bytes_field(2, b"".join(dim_msgs))
    return _str_field(1, name) + _bytes_field(2, _bytes_field(1, tensor_type))


def _node_proto(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] | None = None) -> bytes:
    msg = bytearray()
    for inp in inputs:
        msg += _str_field(1, inp)
    for out in outputs:
        msg += _str_field(2, out)
    msg += _str_field(3, name)
    msg += _str_field(4, op_type)
    if attrs:
        for a in attrs:
            msg += _bytes_field(5, a)
    return bytes(msg)


def _load_real_samples(real_dir: Path) -> tuple[list[np.ndarray], list[int]]:
    """
    Volitelně načte reálné výřezy OK/NOK z tools/real_samples/<class_name>/*.png
    (černý inkoust na bílém pozadí -> převede na 32×32 bílý inkoust na černém [0..1]).
    """
    if not real_dir.is_dir():
        return [], []
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for sub in sorted(real_dir.iterdir()):
        if not sub.is_dir() or sub.name not in GDT_CLASS_TO_INDEX:
            continue
        c_idx = GDT_CLASS_TO_INDEX[sub.name]
        for p in sorted(sub.glob("*.png")):
            try:
                im = Image.open(p).convert("L")
                arr = np.asarray(im, dtype=np.float32)
                # Pokud je pozadí světlé (černý inkoust na papíře), invertujeme
                if float(np.median(arr)) > 127.0:
                    arr = 255.0 - arr
                h, w = arr.shape
                side = max(h, w) + 4
                sq = np.zeros((side, side), dtype=np.float32)
                sq[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = arr
                pil32 = Image.fromarray(np.clip(sq, 0, 255).astype(np.uint8), mode="L").resize(
                    (32, 32), Image.Resampling.BILINEAR
                )
                a32 = np.asarray(pil32, dtype=np.float32) / 255.0
                mx = float(a32.max())
                if mx > 0.08:
                    xs.append(np.clip(a32 / mx, 0.0, 1.0))
                    ys.append(c_idx)
            except Exception:
                continue
    return xs, ys


DEFAULT_AUDIT_FILE_NAME = "font_audit.json"


def _encode_tile_png_b64(arr_32: np.ndarray, paper_style: bool = True) -> str:
    a = arr_32[0] if arr_32.ndim == 3 else arr_32
    if paper_style:
        u8 = np.clip((1.0 - a) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        u8 = np.clip(a * 255.0, 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(u8, mode="L")
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.maximum(exps.sum(axis=1, keepdims=True), 1e-12)


def _resolve_active_font_map_path(font_map_path: Path | None) -> Path:
    if font_map_path is not None:
        return Path(font_map_path).resolve()
    return get_default_font_map_path().resolve()


def build_font_map_audit(
    predict_logits_fn,
    font_map_path: Path,
    model_path: Path,
    out_audit_path: Path,
    eval_nok_buckets: dict[tuple[str, str], dict] | None = None,
    include_verified: bool = False,
) -> dict:
    """
    Sestaví audit mapování fontů v gdt_font_map.json:
    - sloučí nejčastější NOK chyby ze závěrečné evaluace podle (font_key, char),
    - projde čisté glyfy všech aktivních položek v gdt_font_map.json a porovná je s predikcí CNN,
    - seřadí podezřelé položky od nejčastějších NOK (případně od nejvyšší jistoty nesouladu),
    - uloží JSON report pro interaktivní potvrzení uživatelem.
    """
    fmap_path = Path(font_map_path).resolve()
    if not fmap_path.is_file():
        payload = {
            "version": 1,
            "font_map_path": str(fmap_path),
            "model_path": str(model_path),
            "items": [],
        }
        return payload

    try:
        raw_map = json.loads(fmap_path.read_text(encoding="utf-8"))
    except Exception:
        raw_map = {}
    fonts_dict = raw_map.get("fonts", {}) if isinstance(raw_map, dict) else {}

    # 1. Čistý sken všech aktivních položek v gdt_font_map.json
    clean_entries: list[dict] = []
    clean_tiles: list[np.ndarray] = []
    font_cache: dict[str, ImageFont.FreeTypeFont] = {}

    for fk, fobj in fonts_dict.items():
        if not isinstance(fobj, dict) or not fobj.get("enabled", True):
            continue
        fk_low = fk.lower()
        fpath_str = str(fobj.get("font_path", "") or "")
        fpath = Path(fpath_str) if fpath_str else None
        if fpath is None or not fpath.is_file():
            # Fallback do Windows Fonts / ./fonts
            for cand_dir in (Path(os.environ.get("WINDIR", "")) / "Fonts", Path(__file__).resolve().parent / "fonts"):
                cand = cand_dir / fk
                if cand.is_file():
                    fpath = cand
                    break
        if fpath is None or not fpath.is_file():
            continue
        fnt = font_cache.get(str(fpath))
        if fnt is None:
            try:
                fnt = ImageFont.truetype(str(fpath), 54)
                font_cache[str(fpath)] = fnt
            except Exception:
                continue

        src_kind = str(fobj.get("source_kind", "unicode"))
        for m in fobj.get("mappings", []):
            if not isinstance(m, dict):
                continue
            ch = m.get("char")
            cname = m.get("class")
            if not isinstance(ch, str) or len(ch) != 1 or cname not in GDT_CLASS_TO_INDEX:
                continue
            im = Image.new("L", (96, 96), 0)
            ImageDraw.Draw(im).text((48, 48), ch, fill=255, font=fnt, anchor="mm")
            arr = np.asarray(im.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            mx = float(arr.max())
            if mx < 0.05:
                continue
            arr = np.clip(arr / mx, 0.0, 1.0)
            clean_entries.append(
                {
                    "font_key": fk_low,
                    "font_path": str(fpath),
                    "source_kind": src_kind,
                    "char": ch,
                    "codepoint": str(m.get("codepoint") or f"U+{ord(ch):04X}"),
                    "map_class": cname,
                    "verified": bool(m.get("verified", False)),
                }
            )
            clean_tiles.append(arr)

    clean_preds_map: dict[tuple[str, str], tuple[str, float, dict]] = {}
    if clean_tiles:
        batch = np.stack(clean_tiles, axis=0)[:, None, :, :].astype(np.float32)
        logits_parts = []
        for start in range(0, batch.shape[0], 256):
            logits_parts.append(predict_logits_fn(batch[start : start + 256]))
        all_logits = np.concatenate(logits_parts, axis=0)
        all_probs = _softmax_np(all_logits)
        for entry, probs in zip(clean_entries, all_probs):
            p_idx = int(probs.argmax())
            p_cls = GDT_CLASSES[p_idx][0]
            p_conf = float(probs[p_idx])
            clean_preds_map[(entry["font_key"], entry["char"])] = (p_cls, p_conf, entry)

    buckets = eval_nok_buckets or {}
    items: list[dict] = []
    for key, (clean_pred, clean_conf, entry) in clean_preds_map.items():
        if entry["verified"] and not include_verified:
            continue
        map_cls = entry["map_class"]
        b = buckets.get(key)
        nok_total = int(b["nok_total"]) if b else 0
        nok_by_level = dict(b["nok_by_level"]) if b else {"clean": 0, "medium": 0, "hard": 0, "extreme_combo": 0}
        clean_disagree = (clean_pred != map_cls) and (clean_conf >= 0.55)
        eval_flag = (nok_by_level.get("clean", 0) >= 1) or (nok_total >= 3)
        if not clean_disagree and not eval_flag:
            continue

        # Navržená třída: prioritně čistý CNN nesoulad, jinak nejčastější NOK predikce
        pred_counts: dict[str, int] = dict(b["pred_counts"]) if b else {}
        if clean_disagree:
            suggested = clean_pred
        elif pred_counts:
            suggested = max(pred_counts.items(), key=lambda kv: kv[1])[0]
        else:
            suggested = clean_pred
        if suggested == map_cls:
            continue

        avg_nok_conf = (float(b["conf_sum"]) / max(1, nok_total)) if (b and nok_total > 0) else clean_conf
        sample_tiles = list(b.get("samples", [])) if b else []

        items.append(
            {
                "font_key": entry["font_key"],
                "font_path": entry["font_path"],
                "source_kind": entry["source_kind"],
                "char": entry["char"],
                "codepoint": entry["codepoint"],
                "map_class": map_cls,
                "suggested_class": suggested,
                "clean_pred_class": clean_pred,
                "clean_conf": round(clean_conf, 4),
                "nok_total": nok_total,
                "nok_by_level": nok_by_level,
                "avg_nok_conf": round(avg_nok_conf, 4),
                "pred_counts": pred_counts,
                "verified": entry["verified"],
                "sample_tiles_b64": sample_tiles,
            }
        )

    # Řazení: od nejčastějších NOK chyb (a při shodě podle jistoty čistého CNN nesouladu)
    items.sort(
        key=lambda it: (
            -int(it["nok_total"]),
            -int(it["nok_by_level"].get("clean", 0)),
            -float(it["clean_conf"]),
            it["font_key"],
            ord(it["char"]),
        )
    )

    payload = {
        "version": 1,
        "font_map_path": str(fmap_path),
        "model_path": str(model_path),
        "items": items,
    }
    out_audit_path.parent.mkdir(parents=True, exist_ok=True)
    out_audit_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def print_font_map_audit(payload: dict, out_audit_path: Path, max_rows: int = 20):
    items = payload.get("items", [])
    print(f"\n=== Font Map Audit ({len(items)} podezřelých položek v mapě) ===")
    if not items:
        print("  Žádné podezřelé nesoulady v gdt_font_map.json nebyly nalezeny.")
        return
    print("   # | NOK (c/m/h/e)  | Clean CNN | Font              | Znak (Unicode) | Mapa -> Návrh CNN")
    for idx, it in enumerate(items[:max_rows], start=1):
        lv = it.get("nok_by_level", {})
        nok_str = f"{it['nok_total']:3d} ({lv.get('clean',0)}/{lv.get('medium',0)}/{lv.get('hard',0)}/{lv.get('extreme_combo',0)})"
        ch = it["char"]
        ch_disp = repr(ch) if ch.isascii() else f"'{ch}'"
        mc = it["map_class"]
        sc = it["suggested_class"]
        sym = GDT_CLASSES[GDT_CLASS_TO_INDEX[sc]][1] if sc in GDT_CLASS_TO_INDEX else ""
        sc_disp = f"{sc} ({sym})" if sym else sc
        print(
            f"  {idx:2d} | {nok_str:14s} | {it['clean_conf']*100:6.1f} %  | {it['font_key']:17s} "
            f"| {ch_disp:4s} ({it['codepoint']:6s}) | {mc} -> {sc_disp}"
        )
    if len(items) > max_rows:
        print(f"  ... a dalších {len(items) - max_rows} položek.")
    print(f"  -> Audit uložen: {out_audit_path}")


def run_onnx_font_map_audit(
    onnx_path: Path | None = None,
    font_map_path: Path | None = None,
    out_audit_path: Path | None = None,
    include_verified: bool = False,
) -> tuple[dict, Path]:
    """Spustí čistý audit gdt_font_map.json proti existujícímu ONNX modelu (bez přetrénování)."""
    import onnxruntime as ort

    model_file = onnx_path or (Path(__file__).resolve().parent.parent / "assets" / "gdt_classifier.onnx")
    if not model_file.is_file():
        raise FileNotFoundError(f"ONNX model nenalezen: {model_file}")
    fmap_file = _resolve_active_font_map_path(font_map_path)
    audit_file = out_audit_path or (Path(__file__).resolve().parent / "gdt_samples" / DEFAULT_AUDIT_FILE_NAME)

    # Pokud už existuje dřívější font_audit.json se stejnou mapou, převezmeme z něj statistiky eval NOK
    prev_buckets: dict[tuple[str, str], dict] = {}
    if audit_file.is_file():
        try:
            prev = json.loads(audit_file.read_text(encoding="utf-8"))
            for it in prev.get("items", []):
                key = (str(it.get("font_key", "")).lower(), str(it.get("char", "")))
                if key[0] and len(key[1]) == 1 and int(it.get("nok_total", 0)) > 0:
                    prev_buckets[key] = {
                        "nok_total": int(it.get("nok_total", 0)),
                        "nok_by_level": dict(it.get("nok_by_level", {})),
                        "conf_sum": float(it.get("avg_nok_conf", 0.0)) * int(it.get("nok_total", 0)),
                        "pred_counts": dict(it.get("pred_counts", {})),
                        "samples": list(it.get("sample_tiles_b64", [])),
                    }
        except Exception:
            prev_buckets = {}

    sess = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    def _predict_onnx(batch_nchw: np.ndarray) -> np.ndarray:
        return sess.run(None, {inp_name: batch_nchw.astype(np.float32)})[0]

    payload = build_font_map_audit(
        predict_logits_fn=_predict_onnx,
        font_map_path=fmap_file,
        model_path=model_file,
        out_audit_path=audit_file,
        eval_nok_buckets=prev_buckets,
        include_verified=include_verified,
    )
    print_font_map_audit(payload, audit_file)
    return payload, audit_file


def _launch_review_ui(audit_path: Path, font_map_path: Path) -> bool:
    """Otevře interaktivní PySide6 okno pro revizi nalezených podezřelých fontových glyfů."""
    try:
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import map_gdt_fonts  # noqa: E402

        return bool(map_gdt_fonts.launch_font_audit_review(audit_path=audit_path, font_map_path=font_map_path))
    except Exception as exc:
        print(f"  [Info] Nelze otevřít GUI okno revize ({exc}). Spusť později: python tools/train_gdt_cnn.py --review-only")
        return False


def train_and_export(
    allow_download_fonts: bool = True,
    font_map_path: Path | None = None,
    seed: int = 42,
    rounds: int = 3,
    workers: int | None = None,
    eval_sheets_dir: Path | None = None,
    save_eval_sheets: bool = True,
    open_review: bool = True,
    include_verified: bool = False,
):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    from torch.utils.data import DataLoader, TensorDataset

    t_total0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_workers = workers if workers is not None else min(os.cpu_count() or 4, 8)
    n_workers = max(1, int(n_workers))
    sheets_dir = eval_sheets_dir if eval_sheets_dir is not None else (Path(__file__).resolve().parent / "gdt_samples")
    print(f"Zařízení: {device} | Paralelní generování dat: {n_workers} jader | Base salt: {seed} | Kola: {rounds}")

    class GdtCnn(nn.Module):
        """Rozšířená 3vrstvá CNN (24 -> 48 -> 96 kanálů, ~215 KB ONNX) odolná vůči kombinacím vad."""

        def __init__(self, num_classes: int = 15):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 24, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(24)
            self.conv2 = nn.Conv2d(24, 48, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(48)
            self.conv3 = nn.Conv2d(48, 96, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(96)
            self.drop = nn.Dropout(0.15)
            self.fc = nn.Linear(96, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
            x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
            x = F.relu(self.bn3(self.conv3(x)))
            x = x.mean(dim=(-2, -1))
            x = self.drop(x)
            return self.fc(x)

    def export_to_onnx(model: GdtCnn, out_path: Path):
        model.eval()
        c1 = fuse_conv_bn_eval(model.conv1, model.bn1)
        c2 = fuse_conv_bn_eval(model.conv2, model.bn2)
        c3 = fuse_conv_bn_eval(model.conv3, model.bn3)
        fc = model.fc

        initializers = [
            _tensor_proto("c1.weight", c1.weight.detach().cpu().numpy()),
            _tensor_proto("c1.bias", c1.bias.detach().cpu().numpy()),
            _tensor_proto("c2.weight", c2.weight.detach().cpu().numpy()),
            _tensor_proto("c2.bias", c2.bias.detach().cpu().numpy()),
            _tensor_proto("c3.weight", c3.weight.detach().cpu().numpy()),
            _tensor_proto("c3.bias", c3.bias.detach().cpu().numpy()),
            _tensor_proto("fc.weight", fc.weight.detach().cpu().numpy()),
            _tensor_proto("fc.bias", fc.bias.detach().cpu().numpy()),
        ]
        conv_attrs = [_attr_ints("kernel_shape", [3, 3]), _attr_ints("pads", [1, 1, 1, 1]), _attr_ints("strides", [1, 1])]
        pool_attrs = [_attr_ints("kernel_shape", [2, 2]), _attr_ints("strides", [2, 2])]
        nodes = [
            _node_proto("Conv", ["input", "c1.weight", "c1.bias"], ["c1_out"], "Conv_1", conv_attrs),
            _node_proto("Relu", ["c1_out"], ["r1_out"], "Relu_1"),
            _node_proto("MaxPool", ["r1_out"], ["p1_out"], "MaxPool_1", pool_attrs),
            _node_proto("Conv", ["p1_out", "c2.weight", "c2.bias"], ["c2_out"], "Conv_2", conv_attrs),
            _node_proto("Relu", ["c2_out"], ["r2_out"], "Relu_2"),
            _node_proto("MaxPool", ["r2_out"], ["p2_out"], "MaxPool_2", pool_attrs),
            _node_proto("Conv", ["p2_out", "c3.weight", "c3.bias"], ["c3_out"], "Conv_3", conv_attrs),
            _node_proto("Relu", ["c3_out"], ["r3_out"], "Relu_3"),
            _node_proto("GlobalAveragePool", ["r3_out"], ["gap_out"], "GlobalAveragePool_1"),
            _node_proto("Flatten", ["gap_out"], ["flat_out"], "Flatten_1", [_attr_int("axis", 1)]),
            _node_proto("Gemm", ["flat_out", "fc.weight", "fc.bias"], ["logits"], "Gemm_1", [_attr_float("alpha", 1.0), _attr_float("beta", 1.0), _attr_int("transB", 1)]),
        ]
        graph_msg = bytearray()
        for n in nodes:
            graph_msg += _bytes_field(1, n)
        graph_msg += _str_field(2, "gdt_iso1101_cnn")
        for init in initializers:
            graph_msg += _bytes_field(5, init)
        graph_msg += _bytes_field(11, _value_info_proto("input", ["batch", 1, 32, 32]))
        graph_msg += _bytes_field(12, _value_info_proto("logits", ["batch", len(GDT_CLASSES)]))

        model_msg = bytearray()
        model_msg += _int_field(1, 8)
        model_msg += _str_field(2, "drw_balloon")
        model_msg += _str_field(3, "1.4")
        model_msg += _int_field(5, 1)
        model_msg += _bytes_field(7, bytes(graph_msg))
        model_msg += _bytes_field(8, _int_field(2, 13))

        out_path.write_bytes(bytes(model_msg))

    def _infer_logits(model: GdtCnn, x_cpu: torch.Tensor) -> torch.Tensor:
        model.eval()
        outs = []
        with torch.no_grad():
            for start in range(0, x_cpu.shape[0], 512):
                outs.append(model(x_cpu[start : start + 512].to(device)).cpu())
        return torch.cat(outs, dim=0)

    def _run_level_eval_table(
        model: GdtCnn,
        val_sets: dict[str, tuple[torch.Tensor, torch.Tensor]],
        neg_eval: tuple[torch.Tensor, list[str]] | None,
        phase_tag: str,
        export_levels: tuple[str, ...] = (),
        export_neg: bool = False,
    ):
        print(f"\n--- Vyhodnocení OK/NOK [{phase_tag}] ---")
        for prof_name, (vx, vy) in val_sets.items():
            logits = _infer_logits(model, vx)
            probs = F.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            ok_mask = preds == vy
            n_tot = int(vy.shape[0])
            n_ok = int(ok_mask.sum().item())
            n_nok = n_tot - n_ok

            gdt_mask = vy < GDT_ONLY_COUNT
            cad_mask = vy >= GDT_ONLY_COUNT
            gdt_preds = logits[gdt_mask, :GDT_ONLY_COUNT].argmax(dim=1)
            acc_gdt = (gdt_preds == vy[gdt_mask]).float().mean().item()
            acc_cad = (preds[cad_mask] == vy[cad_mask]).float().mean().item()
            print(
                f"  [{prof_name:13s}] OK={n_ok:4d} | NOK={n_nok:4d} ({n_ok / max(1, n_tot) * 100:6.2f} %) "
                f"| GD&T: {acc_gdt * 100:6.2f} % | CAD: {acc_cad * 100:6.2f} %"
            )

            if n_nok > 0 and prof_name in ("medium", "hard", "extreme_combo"):
                pair_counts: dict[tuple[int, int], int] = {}
                for t_idx, p_idx in zip(vy.tolist(), preds.tolist()):
                    if t_idx != p_idx:
                        pair_counts[(t_idx, p_idx)] = pair_counts.get((t_idx, p_idx), 0) + 1
                top_pairs = sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True)[:4]
                desc = ", ".join(
                    f"{GDT_CLASSES[t][1] or GDT_CLASSES[t][0]}->{GDT_CLASSES[p][1] or GDT_CLASSES[p][0]} ({cnt}x)"
                    for (t, p), cnt in top_pairs
                )
                print(f"    Top NOK záměny: {desc}")

            if save_eval_sheets and prof_name in export_levels:
                slug = phase_tag.lower().replace(" ", "_").replace("/", "_")
                out_png = sheets_dir / f"ok_nok_{slug}_{prof_name}.png"
                true_lbls = [GDT_SHORT_CODES.get(GDT_CLASSES[t][0], "?") for t in vy.tolist()]
                pred_lbls = [GDT_SHORT_CODES.get(GDT_CLASSES[p][0], "?") for p in preds.tolist()]
                save_ok_nok_eval_sheet(
                    out_path=out_png,
                    title=f"OK/NOK Eval — {phase_tag} [{prof_name}]",
                    subtitle=f"OK={n_ok} ({n_ok / max(1, n_tot) * 100:.1f}%) | NOK={n_nok} ({n_nok / max(1, n_tot) * 100:.1f}%) | GD&T={acc_gdt * 100:.1f}% | CAD={acc_cad * 100:.1f}%",
                    tiles_arr=vx.numpy(),
                    true_labels=true_lbls,
                    pred_labels=pred_lbls,
                    confs=confs.tolist(),
                    is_ok_flags=ok_mask.tolist(),
                )
                print(f"    -> Sample sheet: {out_png}")

        if neg_eval is not None:
            nx, nchars = neg_eval
            logits = _infer_logits(model, nx)
            probs = F.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            preds_l = preds.tolist()
            ok_flags = [p == NON_GDT_INDEX for p in preds_l]
            ok_cnt = sum(1 for ok in ok_flags if ok)
            fp_cnt = len(ok_flags) - ok_cnt
            print(
                f"  [sys_negatives] OK={ok_cnt:4d} | NOK(FP)={fp_cnt:4d} "
                f"({ok_cnt / max(1, len(ok_flags)) * 100:6.2f} % OK | FP: {fp_cnt / max(1, len(ok_flags)) * 100:.2f} %)"
            )
            fp_pairs: dict[tuple[str, int], int] = {}
            for ch, p in zip(nchars, preds_l):
                if p != NON_GDT_INDEX:
                    fp_pairs[(ch, p)] = fp_pairs.get((ch, p), 0) + 1
            top_fp = sorted(fp_pairs.items(), key=lambda kv: kv[1], reverse=True)[:5]
            if top_fp:
                desc = ", ".join(
                    f"'{ch}'->{GDT_CLASSES[p][1] or GDT_CLASSES[p][0]} ({cnt}x)"
                    for (ch, p), cnt in top_fp
                )
                print(f"    Top FP: {desc}")
            if save_eval_sheets and export_neg:
                slug = phase_tag.lower().replace(" ", "_").replace("/", "_")
                out_png = sheets_dir / f"ok_nok_{slug}_sys_negatives.png"
                true_lbls = [f"'{ch}'" for ch in nchars]
                pred_lbls = [GDT_SHORT_CODES.get(GDT_CLASSES[p][0], "?") for p in preds_l]
                save_ok_nok_eval_sheet(
                    out_path=out_png,
                    title=f"OK/NOK System Negatives — {phase_tag} (a-z, A-Z, 2-9)",
                    subtitle=f"OK={ok_cnt} ({ok_cnt / max(1, len(ok_flags)) * 100:.1f}%) | FP={fp_cnt} ({fp_cnt / max(1, len(ok_flags)) * 100:.1f}%)",
                    tiles_arr=nx.numpy(),
                    true_labels=true_lbls,
                    pred_labels=pred_lbls,
                    confs=confs.tolist(),
                    is_ok_flags=ok_flags,
                )
                print(f"    -> Sample sheet: {out_png}")

    font_glyphs, sys_neg_glyphs = _discover_font_glyphs(
        allow_download=allow_download_fonts, font_map_path=font_map_path
    )
    total_font_variants = sum(len(v) for k, v in font_glyphs.items() if k != NON_GDT_INDEX)
    print(f"Nalezeno {total_font_variants} fontových variant glyfů ISO 1101 + CAD.")

    real_dir = Path(__file__).resolve().parent / "real_samples"
    real_xs, real_ys = _load_real_samples(real_dir)
    if real_xs:
        print(f"Načteno {len(real_xs)} reálných OK/NOK vzorků z {real_dir}")
    real_t_x = torch.from_numpy(np.stack(real_xs)[:, None, :, :]) if real_xs else None
    real_t_y = torch.tensor(real_ys, dtype=torch.long) if real_ys else None

    font_specs, sys_neg_specs = _glyphs_to_specs(font_glyphs, sys_neg_glyphs)
    pool: ProcessPoolExecutor | None = (
        ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_sample_worker,
            initargs=(font_specs, sys_neg_specs),
        )
        if n_workers > 1
        else None
    )

    def build_dataset_parallel(
        samples_per_class: int,
        seed_val: int,
        weights: dict[str, float],
        with_meta: bool = False,
    ):
        profiles = list(weights.keys())
        probs = [weights[p] for p in profiles]
        tasks = [
            (c_idx, samples_per_class, seed_val * 1009 + c_idx * 37, profiles, probs)
            for c_idx in range(len(GDT_CLASSES))
        ]
        worker_fn = _worker_render_class_batch_with_meta if with_meta else _worker_render_class_batch
        if pool is not None:
            results = list(pool.map(worker_fn, tasks))
        else:
            _init_sample_worker(font_specs, sys_neg_specs)
            results = [worker_fn(t) for t in tasks]
        xs_parts = [r[1] for r in results]
        ys_parts = [np.full((r[1].shape[0],), r[0], dtype=np.int64) for r in results]
        X = torch.from_numpy(np.concatenate(xs_parts, axis=0)[:, None, :, :])
        Y = torch.from_numpy(np.concatenate(ys_parts, axis=0))
        if with_meta:
            metas: list[tuple[str, str, str]] = []
            for r in results:
                metas.extend(r[2])
            return X, Y, metas
        return X, Y

    def build_sys_neg_parallel(count: int, seed_val: int) -> tuple[torch.Tensor, list[str]]:
        n_chunks = min(n_workers, max(1, count // 64))
        base = count // n_chunks
        rem = count % n_chunks
        tasks = [
            (base + (1 if k < rem else 0), seed_val * 1009 + k * 97)
            for k in range(n_chunks)
        ]
        if pool is not None and n_chunks > 1:
            results = list(pool.map(_worker_render_sys_neg_batch, tasks))
        else:
            _init_sample_worker(font_specs, sys_neg_specs)
            results = [_worker_render_sys_neg_batch(t) for t in tasks]
        X = torch.from_numpy(np.concatenate([arr for arr, _ in results], axis=0)[:, None, :, :])
        chars_all: list[str] = []
        for _, chs in results:
            chars_all.extend(chs)
        return X, chars_all

    audit_payload: dict = {}
    active_fmap: Path = _resolve_active_font_map_path(font_map_path)
    audit_path: Path = sheets_dir / DEFAULT_AUDIT_FILE_NAME
    try:
        # Neviděná validační sada (holdout salt daleko od trénovacích saltů; ukládáme i původ font/znak pro audit)
        t_gen0 = time.perf_counter()
        val_sets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        val_metas: dict[str, list[tuple[str, str, str]]] = {}
        for idx, prof in enumerate(SEVERITY_PROFILES.keys()):
            vx, vy, vmeta = build_dataset_parallel(180, seed + 9000 + idx, {prof: 1.0}, with_meta=True)
            val_sets[prof] = (vx, vy)
            val_metas[prof] = vmeta
        neg_eval = build_sys_neg_parallel(700, seed + 9500) if sys_neg_specs else None
        print(f"Validační holdout sady vygenerovány za {time.perf_counter() - t_gen0:.1f} s.")

        # --- Kolo 1: Základní kurikulum (Salt 1a -> Salt 1b) ---
        print(f"\n=== Kolo 1/{max(1, rounds)} — Základní kurikulum (salt={seed + 100} / {seed + 200}) ===")
        t0 = time.perf_counter()
        X_tr1, Y_tr1 = build_dataset_parallel(
            1100, seed + 100, {"clean": 0.45, "medium": 0.40, "hard": 0.15}
        )
        X_tr2, Y_tr2 = build_dataset_parallel(
            1500, seed + 200, MIXED_PHASE2_WEIGHTS
        )
        print(f"  Data kola 1 ({X_tr1.shape[0]} + {X_tr2.shape[0]} vzorků) vygenerována za {time.perf_counter() - t0:.1f} s.")

        model = GdtCnn(num_classes=len(GDT_CLASSES)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24, eta_min=3e-4)

        loader1 = DataLoader(TensorDataset(X_tr1, Y_tr1), batch_size=256, shuffle=True)
        loader2 = DataLoader(TensorDataset(X_tr2, Y_tr2), batch_size=256, shuffle=True)

        t_tr = time.perf_counter()
        for epoch in range(1, 25):
            model.train()
            active_loader = loader1 if epoch <= 10 else loader2
            for bx, by in active_loader:
                bx = bx.to(device)
                by = by.to(device)
                opt.zero_grad()
                loss = F.cross_entropy(model(bx), by)
                loss.backward()
                opt.step()
            sched.step()
            if epoch in (10, 18, 24):
                acc_med = (_infer_logits(model, val_sets["medium"][0]).argmax(dim=1) == val_sets["medium"][1]).float().mean().item()
                acc_hard = (_infer_logits(model, val_sets["hard"][0]).argmax(dim=1) == val_sets["hard"][1]).float().mean().item()
                print(f"  Epocha {epoch:2d}/24 — medium: {acc_med * 100:.2f} % | hard: {acc_hard * 100:.2f} % ({time.perf_counter() - t_tr:.1f} s)")

        _run_level_eval_table(
            model, val_sets, neg_eval, phase_tag="Round 1",
            export_levels=("medium", "hard"), export_neg=False,
        )

        # --- Kola 2..N: Čerstvé salty + OK/NOK Hard-Example Mining dotrénování ---
        for rnd in range(2, max(1, rounds) + 1):
            mine_salt = seed + rnd * 1000
            anchor_salt = mine_salt + 500
            lr_round = 6e-4 if rnd == 2 else max(1.5e-4, 6e-4 / (2.0 ** (rnd - 2)))
            print(f"\n=== Kolo {rnd}/{rounds} — OK/NOK Hard-Example Mining (salt={mine_salt}, lr={lr_round:.1e}) ===")

            t0 = time.perf_counter()
            X_mine, Y_mine = build_dataset_parallel(380, mine_salt, MIXED_PHASE2_WEIGHTS)
            if sys_neg_specs:
                X_neg_m, _ = build_sys_neg_parallel(800, mine_salt + 77)
                Y_neg_m = torch.full((X_neg_m.shape[0],), NON_GDT_INDEX, dtype=torch.long)
                X_mine = torch.cat([X_mine, X_neg_m], dim=0)
                Y_mine = torch.cat([Y_mine, Y_neg_m], dim=0)
            print(f"  Těžební sada ({X_mine.shape[0]} vzorků) vygenerována za {time.perf_counter() - t0:.1f} s.")

            mine_logits = _infer_logits(model, X_mine)
            mine_probs = F.softmax(mine_logits, dim=1)
            mine_confs, mine_preds_t = mine_probs.max(dim=1)
            nok_mask = mine_preds_t != Y_mine
            n_total = int(Y_mine.shape[0])
            n_nok = int(nok_mask.sum().item())
            n_ok = n_total - n_nok
            print(f"  Těžba z čerstvého saltu: OK={n_ok} | NOK={n_nok} ({n_nok / max(1, n_total) * 100:.2f} % chyb)")

            if save_eval_sheets:
                out_mine_png = sheets_dir / f"ok_nok_round{rnd}_mined_salt{mine_salt}.png"
                save_ok_nok_eval_sheet(
                    out_path=out_mine_png,
                    title=f"Round {rnd} Mined OK/NOK (salt={mine_salt})",
                    subtitle=f"OK={n_ok} ({n_ok / max(1, n_total) * 100:.1f}%) | NOK={n_nok} ({n_nok / max(1, n_total) * 100:.1f}%) — červené NOK vzorky jdou 4× do dotrénování",
                    tiles_arr=X_mine.numpy(),
                    true_labels=[GDT_SHORT_CODES.get(GDT_CLASSES[t][0], "?") for t in Y_mine.tolist()],
                    pred_labels=[GDT_SHORT_CODES.get(GDT_CLASSES[p][0], "?") for p in mine_preds_t.tolist()],
                    confs=mine_confs.tolist(),
                    is_ok_flags=(~nok_mask).tolist(),
                )
                print(f"  -> Mined OK/NOK sheet: {out_mine_png}")

            # Sestavíme vyváženou dotrénovací sadu: NOK chyby (4×) + čerstvé OK kotvy + reálné vzorky
            X_anc, Y_anc = build_dataset_parallel(350, anchor_salt, MIXED_PHASE2_WEIGHTS)
            parts_x = [X_anc]
            parts_y = [Y_anc]
            if n_nok > 0:
                X_nok = X_mine[nok_mask]
                Y_nok = Y_mine[nok_mask]
                for _ in range(4):
                    parts_x.append(X_nok)
                    parts_y.append(Y_nok)
            if real_t_x is not None and real_t_y is not None:
                for _ in range(6):
                    parts_x.append(real_t_x)
                    parts_y.append(real_t_y)

            X_ft = torch.cat(parts_x, dim=0)
            Y_ft = torch.cat(parts_y, dim=0)
            ft_loader = DataLoader(TensorDataset(X_ft, Y_ft), batch_size=256, shuffle=True)

            opt_ft = torch.optim.AdamW(model.parameters(), lr=lr_round, weight_decay=1e-4)
            sched_ft = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=6, eta_min=lr_round * 0.2)
            t_ft = time.perf_counter()
            for ep in range(1, 7):
                model.train()
                for bx, by in ft_loader:
                    bx = bx.to(device)
                    by = by.to(device)
                    opt_ft.zero_grad()
                    loss = F.cross_entropy(model(bx), by)
                    loss.backward()
                    opt_ft.step()
                sched_ft.step()
            print(f"  Dotrénování kola {rnd} ({X_ft.shape[0]} vzorků × 6 epoch) hotovo za {time.perf_counter() - t_ft:.1f} s.")

            is_last = rnd == rounds
            _run_level_eval_table(
                model,
                val_sets,
                neg_eval,
                phase_tag=f"Round {rnd}" if not is_last else "Final",
                export_levels=("clean", "medium", "hard", "extreme_combo") if is_last else ("hard",),
                export_neg=is_last,
            )

        if rounds <= 1:
            _run_level_eval_table(
                model,
                val_sets,
                neg_eval,
                phase_tag="Final",
                export_levels=("clean", "medium", "hard", "extreme_combo"),
                export_neg=True,
            )

        model_cpu = model.cpu()
        out_file = Path(__file__).resolve().parent.parent / "assets" / "gdt_classifier.onnx"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        export_to_onnx(model_cpu, out_file)
        print(
            f"\nNový model uložen: {out_file} ({out_file.stat().st_size / 1024:.1f} KB) "
            f"| Celkový čas: {time.perf_counter() - t_total0:.1f} s"
        )

        # --- Font Map Audit (seskupení NOK chyb podle fontu + čistý sken gdt_font_map.json) ---
        active_fmap = _resolve_active_font_map_path(font_map_path)
        audit_path = sheets_dir / DEFAULT_AUDIT_FILE_NAME
        eval_nok_buckets: dict[tuple[str, str], dict] = {}
        model_cpu.eval()
        for prof_name in ("clean", "medium", "hard", "extreme_combo"):
            if prof_name not in val_sets:
                continue
            vx, vy = val_sets[prof_name]
            vmeta = val_metas.get(prof_name, [])
            with torch.no_grad():
                logits_list = []
                for st in range(0, vx.shape[0], 512):
                    logits_list.append(model_cpu(vx[st : st + 512]))
                logits_all = torch.cat(logits_list, dim=0)
                probs_all = F.softmax(logits_all, dim=1)
                confs_all, preds_all = probs_all.max(dim=1)
            vy_l = vy.tolist()
            pr_l = preds_all.tolist()
            cf_l = confs_all.tolist()
            vx_np = vx.numpy()
            for i, (t_idx, p_idx, cf) in enumerate(zip(vy_l, pr_l, cf_l)):
                if t_idx == p_idx or i >= len(vmeta):
                    continue
                src_kind, fkey, ch = vmeta[i]
                if src_kind != "map" or not fkey or len(ch) != 1:
                    continue
                key = (fkey, ch)
                b = eval_nok_buckets.get(key)
                if b is None:
                    b = {
                        "nok_total": 0,
                        "nok_by_level": {"clean": 0, "medium": 0, "hard": 0, "extreme_combo": 0},
                        "conf_sum": 0.0,
                        "pred_counts": {},
                        "samples": [],
                    }
                    eval_nok_buckets[key] = b
                b["nok_total"] += 1
                b["nok_by_level"][prof_name] = b["nok_by_level"].get(prof_name, 0) + 1
                b["conf_sum"] += float(cf)
                p_name = GDT_CLASSES[p_idx][0]
                b["pred_counts"][p_name] = b["pred_counts"].get(p_name, 0) + 1
                if len(b["samples"]) < 6:
                    b["samples"].append(
                        {
                            "level": prof_name,
                            "pred": p_name,
                            "conf": round(float(cf), 3),
                            "png_b64": _encode_tile_png_b64(vx_np[i], paper_style=True),
                        }
                    )

        def _predict_torch(batch_nchw: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return model_cpu(torch.from_numpy(batch_nchw)).numpy()

        audit_payload = build_font_map_audit(
            predict_logits_fn=_predict_torch,
            font_map_path=active_fmap,
            model_path=out_file,
            out_audit_path=audit_path,
            eval_nok_buckets=eval_nok_buckets,
            include_verified=include_verified,
        )
        print_font_map_audit(audit_payload, audit_path)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    if open_review and audit_payload.get("items"):
        print("\nOtevírám interaktivní okno pro potvrzení podezřelých glyfů...")
        _launch_review_ui(audit_path, active_fmap)


def main():
    parser = argparse.ArgumentParser(
        description="Train GD&T CNN classifier or export 20x25 synthetic sample sheets for visual inspection."
    )
    parser.add_argument(
        "--sample-sheet",
        action="store_true",
        help="Generate visual sample-sheet PNGs (skip training; does not require PyTorch).",
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        choices=["clean", "medium", "hard", "extreme_combo", "mixed"],
        default=["clean", "medium", "hard", "extreme_combo", "mixed"],
        help="Which degradation sets to render as sample sheets.",
    )
    parser.add_argument("--rows", type=int, default=20, help="Number of grid rows (default: 20).")
    parser.add_argument("--cols", type=int, default=25, help="Number of grid columns (default: 25).")
    parser.add_argument(
        "--scale",
        type=int,
        default=2,
        help="Nearest-neighbor upscale factor for 32x32 tiles (default: 2 -> 64x64 px per tile).",
    )
    parser.add_argument(
        "--order",
        choices=["by-class", "random"],
        default="by-class",
        help="Arrange tiles grouped by class or shuffled randomly (default: by-class).",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Render black ink on white paper instead of raw white-on-black CNN input.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "gdt_samples",
        help="Output folder for generated sample sheets (default: ./gdt_samples).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base deterministic salt/seed for synthetic generation and training.")
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="Total training rounds (Round 1 base curriculum + Rounds 2..N fresh-salt OK/NOK hard-example mining; default: 3).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of CPU worker processes for parallel synthetic generation (default: min(cpu_count, 8)).",
    )
    parser.add_argument(
        "--no-eval-sheets",
        action="store_true",
        help="Skip saving OK/NOK evaluation sample sheet PNGs during training.",
    )
    parser.add_argument(
        "--no-review",
        action="store_true",
        help="Do not auto-open the interactive Font Audit review dialog after training.",
    )
    parser.add_argument(
        "--review-only",
        action="store_true",
        help="Run Font Map Audit against the existing ONNX model and open the interactive review dialog (no training).",
    )
    parser.add_argument(
        "--include-verified",
        action="store_true",
        help="Include previously verified font mappings in the Font Map Audit.",
    )
    parser.add_argument(
        "--no-download-fonts",
        action="store_true",
        help="Skip downloading open TTF fonts (use locally installed fonts + parametric drawings only).",
    )
    parser.add_argument(
        "--font-map",
        type=Path,
        default=None,
        help=f"Optional path to a JSON font mapping table (default: ./{DEFAULT_FONT_MAP_NAME} if present).",
    )
    args = parser.parse_args()

    if args.review_only:
        audit_file = args.out_dir / DEFAULT_AUDIT_FILE_NAME
        payload, audit_path = run_onnx_font_map_audit(
            font_map_path=args.font_map,
            out_audit_path=audit_file,
            include_verified=args.include_verified,
        )
        if payload.get("items"):
            _launch_review_ui(audit_path, _resolve_active_font_map_path(args.font_map))
        else:
            print("Všechny podezřelé položky jsou již čisté / ověřené.")
    elif args.sample_sheet:
        generate_all_sample_sheets(
            sets=args.sets,
            out_dir=args.out_dir,
            rows=max(1, args.rows),
            cols=max(1, args.cols),
            scale=max(1, args.scale),
            seed=args.seed,
            order=args.order,
            paper_style=args.paper,
            allow_download_fonts=not args.no_download_fonts,
            font_map_path=args.font_map,
        )
    else:
        train_and_export(
            allow_download_fonts=not args.no_download_fonts,
            font_map_path=args.font_map,
            seed=args.seed,
            rounds=max(1, args.rounds),
            workers=args.workers,
            eval_sheets_dir=args.out_dir,
            save_eval_sheets=not args.no_eval_sheets,
            open_review=not args.no_review,
            include_verified=args.include_verified,
        )


if __name__ == "__main__":
    main()
