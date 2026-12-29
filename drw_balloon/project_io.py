from contextlib import closing, contextmanager
import csv
import ctypes
import io
import json
import math
from pathlib import Path
from typing import Callable
from xml.sax.saxutils import escape as xml_escape
import zipfile

from PIL import Image
import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QMarginsF, QRect, QRectF, QSizeF, Qt
from PySide6.QtGui import QImage, QPageSize, QPainter, QPdfWriter, QPixmap
from PySide6.QtWidgets import QDialog, QGraphicsItem, QGraphicsScene, QWidget

from .dimension_detector import spec_to_shortcodes
from .locales import LocaleManager
from .widgets import PageImportDialog

# Typ callbacku pro hlášení postupu do frameless progress dialogu:
# progress_cb(stage_key: str, start_pct: float, ceiling_pct: float, est_seconds: float)
ProgressCallback = Callable[[str, float, float, float], None]


def _emit_progress(
    cb: ProgressCallback | None,
    stage_key: str,
    start_pct: float,
    ceiling_pct: float,
    est_seconds: float,
):
    if cb is not None:
        cb(stage_key, start_pct, ceiling_pct, est_seconds)


def _apply_min_stroke_width(page, min_line_width_mm: float) -> int:
    """
    Zvýší v paměti tloušťku vektorových tahů (FPDF_PAGEOBJ_PATH s tahem) pod zadanou minimální
    šířkou (v mm) přímo v PDFium DOM před rasterizací. Text a čisté výplně zůstávají netknuté.
    """
    if min_line_width_mm <= 0.0:
        return 0
    min_pt = float(min_line_width_mm) * 72.0 / 25.4
    modified = 0

    def _clamp_obj(obj, parent_scale: float = 1.0):
        nonlocal modified
        obj_type = pdfium_c.FPDFPageObj_GetType(obj)
        if obj_type == pdfium_c.FPDF_PAGEOBJ_PATH:
            fill_mode = ctypes.c_int()
            is_stroke = ctypes.c_int()
            if not pdfium_c.FPDFPath_GetDrawMode(obj, ctypes.byref(fill_mode), ctypes.byref(is_stroke)):
                return
            if not is_stroke.value:
                return
            w = ctypes.c_float()
            if not pdfium_c.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(w)):
                return
            m = pdfium_c.FS_MATRIX()
            pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(m))
            sx = math.hypot(m.a, m.b)
            sy = math.hypot(m.c, m.d)
            obj_scale = math.sqrt(max(sx * sy, 1e-12))
            total_scale = max(obj_scale * parent_scale, 1e-6)
            eff_pt = float(w.value) * total_scale
            if eff_pt < min_pt:
                pdfium_c.FPDFPageObj_SetStrokeWidth(obj, ctypes.c_float(min_pt / total_scale))
                modified += 1
        elif obj_type == pdfium_c.FPDF_PAGEOBJ_FORM:
            m = pdfium_c.FS_MATRIX()
            pdfium_c.FPDFPageObj_GetMatrix(obj, ctypes.byref(m))
            sx = math.hypot(m.a, m.b)
            sy = math.hypot(m.c, m.d)
            form_scale = math.sqrt(max(sx * sy, 1e-12)) * parent_scale
            cnt = pdfium_c.FPDFFormObj_CountObjects(obj)
            for j in range(cnt):
                _clamp_obj(pdfium_c.FPDFFormObj_GetObject(obj, j), form_scale)

    top_count = pdfium_c.FPDFPage_CountObjects(page.raw)
    for i in range(top_count):
        _clamp_obj(pdfium_c.FPDFPage_GetObject(page.raw, i), 1.0)

    if modified > 0:
        pdfium_c.FPDFPage_GenerateContent(page.raw)
    return modified


def render_pdf_page_image(
    pdf_bytes: bytes,
    page_idx: int,
    dpi: int,
    rotation: int,
    crop_norm: tuple | None,
    min_line_width_mm: float = 0.0,
    progress_cb: ProgressCallback | None = None,
) -> QImage:
    """Vláknově bezpečné vyrenderování PDF stránky do QImage (Format_RGB888)."""
    _emit_progress(progress_cb, "prog.opening_pdf", 4.0, 12.0, 0.15)
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        page = doc[page_idx]
        w_pt, h_pt = page.get_size()
        est_mpix = (w_pt * dpi / 72.0) * (h_pt * dpi / 72.0) / 1_000_000.0
        # Empirický odhad doby rasterizace PDFia (~45 ms / MPix na CPU)
        est_render_s = max(0.25, est_mpix * 0.045)

        if min_line_width_mm > 0.0:
            _emit_progress(progress_cb, "prog.applying_lines", 12.0, 18.0, 0.08)
            _apply_min_stroke_width(page, min_line_width_mm)

        _emit_progress(progress_cb, "prog.rendering_pdf", 18.0, 82.0, est_render_s)
        # PDFium already applies /Rotate. Only pass the user's additional turn.
        bitmap = page.render(scale=dpi / 72.0, rotation=rotation % 360)

        _emit_progress(progress_cb, "prog.preparing_image", 84.0, 95.0, max(0.12, est_mpix * 0.012))
        pil_img = bitmap.to_pil().convert("RGB")
        raw = pil_img.tobytes("raw", "RGB")
        qimg = QImage(
            raw, pil_img.width, pil_img.height, pil_img.width * 3, QImage.Format.Format_RGB888
        ).copy()
        pil_img.close()

        if crop_norm is not None:
            nx, ny, nw, nh = crop_norm
            w, h = qimg.width(), qimg.height()
            rect = QRect(
                max(0, int(round(nx * w))),
                max(0, int(round(ny * h))),
                max(1, int(round(nw * w))),
                max(1, int(round(nh * h))),
            ).intersected(QRect(0, 0, w, h))
            if rect.width() >= 1 and rect.height() >= 1:
                qimg = qimg.copy(rect)

        _emit_progress(progress_cb, "prog.finishing", 96.0, 99.0, 0.05)
        return qimg
    finally:
        doc.close()


def render_pdf_page(
    pdf_bytes: bytes,
    page_idx: int,
    dpi: int,
    rotation: int,
    crop_norm: tuple | None,
    min_line_width_mm: float = 0.0,
) -> QPixmap:
    return QPixmap.fromImage(
        render_pdf_page_image(
            pdf_bytes, page_idx, dpi, rotation, crop_norm, min_line_width_mm=min_line_width_mm
        )
    )


def prompt_import_options(
    path: str,
    loc: LocaleManager,
    parent: QWidget | None = None,
    default_min_line_width_mm: float = 0.0,
) -> dict | None:
    """
    Zobrazí dialog nastavení importu (stránka, DPI, min. šířka čáry) na hlavním vlákně,
    aniž by blokoval UI samotnou rasterizací.
    """
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".pdf":
        pdf_bytes = p.read_bytes()
        doc = pdfium.PdfDocument(pdf_bytes)
        total = len(doc)
        doc.close()
        dlg = PageImportDialog(
            loc,
            total,
            is_pdf=True,
            default_min_line_width_mm=default_min_line_width_mm,
            parent=parent,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return {
            "path": path,
            "is_pdf": True,
            "pdf_bytes": pdf_bytes,
            "page_idx": dlg.selected_page_index(),
            "dpi": dlg.selected_dpi(),
            "min_line_width_mm": dlg.selected_min_line_width_mm(),
        }

    with Image.open(path) as img:
        total = getattr(img, "n_frames", 1)
    page_idx = 0
    if total > 1:
        dlg = PageImportDialog(loc, total, is_pdf=False, parent=parent)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        page_idx = dlg.selected_page_index()
    return {
        "path": path,
        "is_pdf": False,
        "pdf_bytes": None,
        "page_idx": page_idx,
        "dpi": 150,
        "min_line_width_mm": 0.0,
    }


def load_source_image(spec: dict, progress_cb: ProgressCallback | None = None) -> dict:
    """Vláknově bezpečné načtení PDF nebo rastrového obrázku podle výsledku prompt_import_options."""
    p = Path(spec["path"])
    if spec["is_pdf"]:
        pdf_bytes = spec["pdf_bytes"]
        page_idx = int(spec["page_idx"])
        dpi = int(spec["dpi"])
        min_lw = float(spec.get("min_line_width_mm", 0.0))
        qimg = render_pdf_page_image(
            pdf_bytes,
            page_idx,
            dpi,
            0,
            None,
            min_line_width_mm=min_lw,
            progress_cb=progress_cb,
        )
        rgb_img = qimg if qimg.format() == QImage.Format.Format_RGB888 else qimg.convertToFormat(QImage.Format.Format_RGB888)
        return {
            "qimage": qimg,
            "rgb_bytes": bytes(rgb_img.constBits()),
            "rgb_bpl": rgb_img.bytesPerLine(),
            "dpi": dpi,
            "pdf_bytes": pdf_bytes,
            "pdf_page_index": page_idx,
            "pdf_rotation": 0,
            "pdf_crop_norm": None,
            "pdf_min_line_width_mm": min_lw,
            "source_filename": p.name,
            "source_stem": p.stem,
            "source_dir": str(p.parent),
        }

    _emit_progress(progress_cb, "prog.loading_image", 12.0, 70.0, 0.35)
    dpi = 150
    img = Image.open(spec["path"])
    try:
        img.seek(int(spec.get("page_idx", 0)))
        dpi_info = img.info.get("dpi")
        if isinstance(dpi_info, tuple) and len(dpi_info) >= 1 and dpi_info[0] > 10:
            dpi = int(round(dpi_info[0]))
        _emit_progress(progress_cb, "prog.preparing_image", 72.0, 94.0, 0.18)
        rgba = img.convert("RGBA")
        data = rgba.tobytes("raw", "RGBA")
        qimg = QImage(
            data, rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888
        ).copy()
        rgb_img = qimg.convertToFormat(QImage.Format.Format_RGB888)
        rgb_bytes = bytes(rgb_img.constBits())
        rgb_bpl = rgb_img.bytesPerLine()
    finally:
        img.close()

    _emit_progress(progress_cb, "prog.finishing", 95.0, 99.0, 0.05)
    return {
        "qimage": qimg,
        "rgb_bytes": rgb_bytes,
        "rgb_bpl": rgb_bpl,
        "dpi": dpi,
        "pdf_bytes": None,
        "pdf_page_index": 0,
        "pdf_rotation": 0,
        "pdf_crop_norm": None,
        "pdf_min_line_width_mm": 0.0,
        "source_filename": p.name,
        "source_stem": p.stem,
        "source_dir": str(p.parent),
    }


def load_raster_or_pdf_file(
    path: str,
    loc: LocaleManager,
    parent: QWidget | None = None,
    default_min_line_width_mm: float = 0.0,
) -> dict | None:
    spec = prompt_import_options(
        path, loc, parent=parent, default_min_line_width_mm=default_min_line_width_mm
    )
    if spec is None:
        return None
    loaded = load_source_image(spec)
    loaded["pixmap"] = QPixmap.fromImage(loaded.pop("qimage"))
    return loaded


def save_bproj_archive(path: str, bg_pixmap: QPixmap, pdf_bytes: bytes | None, meta: dict):
    qimg = bg_pixmap.toImage()
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    ok = qimg.save(buf, "PNG")
    buf.close()
    png_bytes = bytes(buf.data())
    if not ok or not png_bytes:
        raise RuntimeError("Failed to encode background image to PNG.")

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("background.png", png_bytes)
        if pdf_bytes is not None:
            zf.writestr("source.pdf", pdf_bytes)
        # v5 stores only the additional turn, including when re-saving a v4 drawing.
        annotations = {**meta, "version": 5}
        zf.writestr("annotations.json", json.dumps(annotations, ensure_ascii=False, indent=2))


def _restore_pdf_rotation(meta: dict, pdf_bytes: bytes) -> None:
    # v1.0 and the PDFium releases both wrote v4. Only the latter applied
    # /Rotate twice. Preserve the orientation of their saved PNG and markers
    # when re-rendering at a different DPI, without rotating the markers.
    if meta.get("version") != 4:
        return
    if "pdf_min_line_width_mm" not in meta and not any(
        "dim_kind" in marker for marker in meta.get("markers", [])
    ):
        return
    try:
        with closing(pdfium.PdfDocument(pdf_bytes)) as doc:
            embedded = doc[int(meta.get("pdf_page_index", 0))].get_rotation()
    except (pdfium.PdfiumError, IndexError):
        # A saved PNG can still be used if the original PDF cannot be opened.
        return
    meta["pdf_rotation"] = (int(meta.get("pdf_rotation", 0)) + embedded) % 360


def load_bproj_archive_image(
    path: str, progress_cb: ProgressCallback | None = None
) -> tuple[QImage, bytes, int, dict, bytes | None]:
    """Vláknově bezpečné načtení .bproj archivu do QImage + předpřipravených RGB bajtů pro OCR."""
    _emit_progress(progress_cb, "prog.loading_project", 8.0, 32.0, 0.25)
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        png_bytes = zf.read("background.png") if "background.png" in names else b""
        meta = json.loads(zf.read("annotations.json").decode("utf-8"))
        pdf_bytes = zf.read("source.pdf") if "source.pdf" in names else None

    if pdf_bytes is not None:
        _restore_pdf_rotation(meta, pdf_bytes)

    _emit_progress(progress_cb, "prog.preparing_image", 35.0, 82.0, max(0.25, len(png_bytes) / 4_000_000.0))
    qimg = QImage.fromData(QByteArray(png_bytes)) if png_bytes else QImage()
    if qimg.isNull() and png_bytes:
        pil_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        raw = pil_img.tobytes("raw", "RGBA")
        qimg = QImage(
            raw, pil_img.width, pil_img.height, pil_img.width * 4, QImage.Format.Format_RGBA8888
        ).copy()
        pil_img.close()

    if qimg.isNull() and pdf_bytes is not None:
        raw_crop = meta.get("pdf_crop_norm")
        qimg = render_pdf_page_image(
            pdf_bytes,
            int(meta.get("pdf_page_index", 0)),
            int(meta.get("bg_dpi", 300)),
            int(meta.get("pdf_rotation", 0)),
            tuple(raw_crop) if raw_crop else None,
            min_line_width_mm=float(meta.get("pdf_min_line_width_mm", 0.0)),
            progress_cb=progress_cb,
        )
    if qimg.isNull():
        raise RuntimeError("Background image in .bproj archive is empty or invalid.")

    _emit_progress(progress_cb, "prog.finishing", 86.0, 98.0, 0.12)
    rgb_img = qimg if qimg.format() == QImage.Format.Format_RGB888 else qimg.convertToFormat(QImage.Format.Format_RGB888)
    return qimg, bytes(rgb_img.constBits()), rgb_img.bytesPerLine(), meta, pdf_bytes


def load_bproj_archive(path: str) -> tuple[QPixmap, dict, bytes | None]:
    qimg, _, _, meta, pdf_bytes = load_bproj_archive_image(path)
    return QPixmap.fromImage(qimg), meta, pdf_bytes


@contextmanager
def _clean_scene_for_render(
    scene: QGraphicsScene,
    ghost_item: QGraphicsItem,
    crop_item: QGraphicsItem | None,
    debug_item: QGraphicsItem | None = None,
    aware_item: QGraphicsItem | None = None,
    extra_overlays: tuple[QGraphicsItem | None, ...] = (),
):
    selected_backup = scene.selectedItems()
    scene.clearSelection()
    overlays = [
        item
        for item in (ghost_item, crop_item, debug_item, aware_item, *extra_overlays)
        if item is not None
    ]
    visibility_backup = [(item, item.isVisible()) for item in overlays]
    for item in overlays:
        item.setVisible(False)

    try:
        yield
    finally:
        for item in selected_backup:
            item.setSelected(True)
        for item, was_visible in visibility_backup:
            item.setVisible(was_visible)


def render_scene_to_image(
    scene: QGraphicsScene,
    bg_pixmap: QPixmap,
    ghost_item: QGraphicsItem,
    crop_item: QGraphicsItem | None,
    debug_item: QGraphicsItem | None = None,
    aware_item: QGraphicsItem | None = None,
    extra_overlays: tuple[QGraphicsItem | None, ...] = (),
) -> QImage:
    w = bg_pixmap.width()
    h = bg_pixmap.height()
    source_rect = QRectF(0.0, 0.0, float(w), float(h))

    with _clean_scene_for_render(
        scene, ghost_item, crop_item, debug_item, aware_item, extra_overlays=extra_overlays
    ):
        image = QImage(w, h, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        scene.render(painter, source_rect, source_rect)
        painter.end()
        return image


def export_scene_to_file(
    scene: QGraphicsScene,
    bg_pixmap: QPixmap,
    bg_dpi: int,
    path: str,
    ext: str,
    ghost_item: QGraphicsItem,
    crop_item: QGraphicsItem | None,
    debug_item: QGraphicsItem | None = None,
    aware_item: QGraphicsItem | None = None,
    extra_overlays: tuple[QGraphicsItem | None, ...] = (),
):
    w = bg_pixmap.width()
    h = bg_pixmap.height()
    source_rect = QRectF(0.0, 0.0, float(w), float(h))

    with _clean_scene_for_render(
        scene, ghost_item, crop_item, debug_item, aware_item, extra_overlays=extra_overlays
    ):
        if ext == ".pdf":
            writer = QPdfWriter(path)
            writer.setResolution(bg_dpi)
            w_pt = float(w) * 72.0 / float(bg_dpi)
            h_pt = float(h) * 72.0 / float(bg_dpi)
            writer.setPageSize(QPageSize(QSizeF(w_pt, h_pt), QPageSize.Unit.Point))
            writer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0))
            painter = QPainter(writer)
            target_rect = QRectF(0.0, 0.0, float(writer.width()), float(writer.height()))
            scene.render(painter, target_rect, source_rect)
            painter.end()
        else:
            image = QImage(w, h, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.white)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            scene.render(painter, source_rect, source_rect)
            painter.end()

            if ext in (".tif", ".tiff"):
                buf = QBuffer()
                buf.open(QIODevice.OpenModeFlag.WriteOnly)
                image.save(buf, "PNG")
                buf.close()
                pil_img = Image.open(io.BytesIO(bytes(buf.data()))).convert("RGB")
                pil_img.save(path, format="TIFF", compression="tiff_lzw", dpi=(bg_dpi, bg_dpi))
            elif ext in (".jpg", ".jpeg"):
                image.save(path, "JPEG", 95)
            else:
                image.save(path, "PNG")


_DIM_EXPORT_HEADERS = [
    "Index",
    "Balloon",
    "Specification",
    "Nom",
    "Tol+",
    "Tol-",
    "Zone",
    "Kind",
    "Source",
    "Confidence (%)",
    "X (px)",
    "Y (px)",
    "Layer",
]


def export_dimensions_csv(path: str, rows: list[dict]):
    """
    Exportuje seřazený seznam zakótovaných značek do UTF-8 CSV (s BOM pro Excel).
    Sloupec Specification transkribuje symboly na standardní ASCII krátké kódy
    (POS, FLAT, DIA, RA, PM, DEG...), volné ruční specifikace zapisuje doslovně.
    """
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_DIM_EXPORT_HEADERS)
        for seq_idx, r in enumerate(rows, start=1):
            conf_val = f"{r['confidence'] * 100.0:.1f}" if r.get("confidence", 0.0) > 0.0 else ""
            spec_csv = spec_to_shortcodes(
                str(r.get("spec", "")),
                str(r.get("kind", "")),
                is_custom=bool(r.get("is_custom", False)),
            )
            writer.writerow(
                [
                    seq_idx,
                    r.get("balloon", ""),
                    spec_csv,
                    r.get("nominal", ""),
                    r.get("tol_upper", ""),
                    r.get("tol_lower", ""),
                    r.get("zone", ""),
                    r.get("kind", ""),
                    r.get("source", ""),
                    conf_val,
                    f"{float(r.get('x', 0.0)):.1f}",
                    f"{float(r.get('y', 0.0)):.1f}",
                    r.get("layer", ""),
                ]
            )


def _col_letter(col_idx_1based: int) -> str:
    letters = []
    n = col_idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters))


def _xlsx_inline_cell(ref: str, value: str, style_idx: int = 0) -> str:
    s_attr = f' s="{style_idx}"' if style_idx else ""
    return f'<c r="{ref}" t="inlineStr"{s_attr}><is><t xml:space="preserve">{xml_escape(str(value))}</t></is></c>'


def _xlsx_int_cell(ref: str, value: int, style_idx: int = 0) -> str:
    s_attr = f' s="{style_idx}"' if style_idx else ""
    return f'<c r="{ref}"{s_attr}><v>{int(value)}</v></c>'


def _xlsx_num_cell(ref: str, value: float, style_idx: int = 0) -> str:
    s_attr = f' s="{style_idx}"' if style_idx else ""
    return f'<c r="{ref}"{s_attr}><v>{value:.2f}</v></c>'


def export_dimensions_xlsx(path: str, rows: list[dict]):
    """
    Exportuje seřazený seznam zakótovaných značek do nativního Excel sešitu (.xlsx)
    bez nutnosti externích knihoven (čisté OOXML přes zipfile).
    Sloupec Specification používá písmo Segoe UI Symbol pro GD&T a strojírenské symboly,
    volné ručně zapsané specifikace jsou zvýrazněny jemným žlutým podbarvením.
    """
    col_widths = [8, 10, 28, 13, 11, 11, 8, 12, 10, 14, 10, 10, 15]
    cols_xml = "".join(
        f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>'
        for i, w in enumerate(col_widths, start=1)
    )

    row_xml_parts: list[str] = []
    header_cells = "".join(
        _xlsx_inline_cell(f"{_col_letter(c)}1", title, style_idx=1)
        for c, title in enumerate(_DIM_EXPORT_HEADERS, start=1)
    )
    row_xml_parts.append(f'<row r="1" ht="22" customHeight="1">{header_cells}</row>')

    for idx, r in enumerate(rows, start=2):
        seq_idx = idx - 1
        conf = float(r.get("confidence", 0.0))
        is_custom = bool(r.get("is_custom", False))
        row_style = 3 if is_custom else 0
        spec_style = 3 if is_custom else 2
        cells = [
            _xlsx_int_cell(f"A{idx}", seq_idx, style_idx=row_style),
            _xlsx_inline_cell(f"B{idx}", r.get("balloon", ""), style_idx=row_style),
            _xlsx_inline_cell(f"C{idx}", r.get("spec", ""), style_idx=spec_style),
            _xlsx_inline_cell(f"D{idx}", r.get("nominal", ""), style_idx=row_style),
            _xlsx_inline_cell(f"E{idx}", r.get("tol_upper", ""), style_idx=row_style),
            _xlsx_inline_cell(f"F{idx}", r.get("tol_lower", ""), style_idx=row_style),
            _xlsx_inline_cell(f"G{idx}", r.get("zone", ""), style_idx=row_style),
            _xlsx_inline_cell(f"H{idx}", r.get("kind", ""), style_idx=row_style),
            _xlsx_inline_cell(f"I{idx}", r.get("source", ""), style_idx=row_style),
            (
                _xlsx_num_cell(f"J{idx}", round(conf * 100.0, 1), style_idx=row_style)
                if conf > 0.0
                else _xlsx_inline_cell(f"J{idx}", "", style_idx=row_style)
            ),
            _xlsx_num_cell(f"K{idx}", round(float(r.get("x", 0.0)), 1), style_idx=row_style),
            _xlsx_num_cell(f"L{idx}", round(float(r.get("y", 0.0)), 1), style_idx=row_style),
            _xlsx_inline_cell(f"M{idx}", r.get("layer", ""), style_idx=row_style),
        ]
        row_xml_parts.append(f'<row r="{idx}">{"".join(cells)}</row>')

    last_row = max(1, len(rows) + 1)
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetViews><sheetView workbookViewId=\"0\">"
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        "</sheetView></sheetViews>"
        f"<cols>{cols_xml}</cols>"
        f"<sheetData>{''.join(row_xml_parts)}</sheetData>"
        f'<autoFilter ref="A1:M{last_row}"/>'
        "</worksheet>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="3">'
        '<font><sz val="10"/><name val="Calibri"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF0F172A"/><name val="Calibri"/></font>'
        '<font><sz val="10"/><name val="Segoe UI Symbol"/></font>'
        "</fonts>"
        '<fills count="4">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE2E8F0"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFFEF9C3"/><bgColor indexed="64"/></patternFill></fill>'
        "</fills>"
        '<borders count="2">'
        "<border><left/><right/><top/><bottom/><diagonal/></border>"
        '<border><left/><right/><top/><bottom style="thin"><color rgb="FF94A3B8"/></bottom><diagonal/></border>'
        "</borders>"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="4">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        '<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        '<xf numFmtId="0" fontId="0" fillId="3" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        "</Types>"
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Ballooned Dimensions" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )

    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
