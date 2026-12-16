"""
Standalone PySide6 utility for visually mapping GD&T glyphs across Unicode and CAD fonts,
saving gdt_font_map.json, generating 20x25 sample sheets, and running CNN training.

Usage:
    python tools/map_gdt_fonts.py
    python tools/map_gdt_fonts.py --no-download-fonts
    python tools/map_gdt_fonts.py --font-map path/to/gdt_font_map.json
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QImage, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

# Ensure sibling train_gdt_cnn.py is importable regardless of working directory
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import train_gdt_cnn as trainer  # noqa: E402

GDT_SYMBOLS: list[tuple[str, str, str, str]] = [
    (name, sym, trainer.GDT_SHORT_CODES.get(name, name.upper()), cz_label)
    for name, sym, cz_label in trainer.GDT_CLASSES
    if name != "non_gdt"
]
VALID_CLASS_NAMES: set[str] = {name for name, _, _ in trainer.GDT_CLASSES}
NON_GDT_CLASS: str = "non_gdt"

# Extra engineering Unicode characters often present in GD&T / CAD fonts (useful for NON negatives or inspection)
_EXTRA_ENGINEERING_UNICODE: list[str] = [
    "⌀",
    "Ø",
    "±",
    "°",
    "Ⓜ",
    "Ⓛ",
    "Ⓢ",
    "Ⓟ",
    "Ⓕ",
    "Ⓣ",
    "Ⓤ",
    "⌴",
    "⌵",
    "↧",
    "⏢",
    "⏣",
    "⌮",
    "⌱",
    "⏀",
    "⏁",
    "⟂",
    "△",
    "□",
]

_ISO_UNICODE_CHARS: list[str] = [sym for _, sym, _, _ in GDT_SYMBOLS if sym]
_ASCII_LOWER: list[str] = [chr(c) for c in range(ord("a"), ord("z") + 1)]
_ASCII_UPPER: list[str] = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
_ASCII_DIGITS: list[str] = [chr(c) for c in range(ord("0"), ord("9") + 1)]
_ASCII_PUNCT: list[str] = [
    chr(c)
    for c in range(33, 127)
    if not (ord("a") <= c <= ord("z") or ord("A") <= c <= ord("Z") or ord("0") <= c <= ord("9"))
]

PREVIEW_PX = 44
RENDER_CANVAS_PX = 96
RENDER_FONT_PT = 54

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #1E2025;
    color: #E5E7EB;
}
QWidget {
    color: #E5E7EB;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}
QFrame#TopBar, QFrame#CoverageBar, QFrame#RunnerBar {
    background-color: #252830;
    border-bottom: 1px solid #343844;
}
QFrame#CoverageBar {
    background-color: #20232A;
}
QFrame#RunnerPanel {
    background-color: #1A1C21;
    border-top: 1px solid #343844;
}
QScrollArea {
    background-color: #1E2025;
    border: none;
}
QComboBox, QLineEdit, QSpinBox {
    background-color: #2B2F38;
    border: 1px solid #3D4352;
    border-radius: 4px;
    padding: 4px 8px;
    color: #F3F4F6;
}
QComboBox:hover, QLineEdit:hover, QSpinBox:hover {
    border-color: #555E72;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QPushButton {
    background-color: #2E323C;
    border: 1px solid #404656;
    border-radius: 4px;
    padding: 5px 10px;
    color: #E5E7EB;
}
QPushButton:hover {
    background-color: #383D4A;
    border-color: #555E72;
}
QPushButton:pressed {
    background-color: #252830;
}
QPushButton:disabled {
    background-color: #24272F;
    color: #6B7280;
    border-color: #313540;
}
QPushButton#PrimaryTrainBtn {
    background-color: #2563EB;
    border: 1px solid #3B82F6;
    color: #FFFFFF;
    font-weight: 600;
    padding: 5px 12px;
}
QPushButton#PrimaryTrainBtn:hover {
    background-color: #1D4ED8;
}
QPushButton#PrimaryTrainBtn:disabled {
    background-color: #1E3A5F;
    border-color: #27446B;
    color: #93A8C7;
}
QPushButton#SampleSheetBtn {
    background-color: #1F3A30;
    border: 1px solid #2E6F54;
    color: #D1FAE5;
    font-weight: 600;
    padding: 5px 12px;
}
QPushButton#SampleSheetBtn:hover {
    background-color: #264A3D;
    border-color: #3B8F6C;
}
QPushButton#SampleSheetBtn:disabled {
    background-color: #222B28;
    border-color: #2F3B37;
    color: #6B7280;
}
QPushButton#SaveBtn {
    background-color: #333846;
    border: 1px solid #4E566A;
    font-weight: 600;
    padding: 5px 12px;
}
QPushButton#StopBtn {
    background-color: #7F1D1D;
    border: 1px solid #B91C1C;
    color: #FEE2E2;
    font-weight: 600;
}
QPushButton#StopBtn:hover {
    background-color: #991B1B;
}
QPushButton#StopBtn:disabled {
    background-color: #2A2426;
    border-color: #3C3034;
    color: #6B7280;
}
QPushButton#FilterBtn {
    padding: 4px 10px;
    border-radius: 4px;
}
QPushButton#FilterBtn:checked {
    background-color: #3B4254;
    border-color: #64748B;
    color: #FFFFFF;
    font-weight: 600;
}
QPushButton#SymBtn {
    background-color: #262932;
    border: 1px solid #393E4D;
    border-radius: 4px;
    padding: 0px;
    color: #D1D5DB;
}
QPushButton#SymBtn:hover {
    background-color: #343946;
    border-color: #5C657C;
    color: #FFFFFF;
}
QPushButton#SymBtn:checked {
    background-color: #15803D;
    border: 2px solid #22C55E;
    color: #FFFFFF;
}
QPushButton#NonBtn {
    background-color: #262932;
    border: 1px solid #393E4D;
    border-radius: 4px;
    padding: 0px 4px;
    color: #9CA3AF;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#NonBtn:hover {
    background-color: #3A3224;
    border-color: #B45309;
    color: #FDE68A;
}
QPushButton#NonBtn:checked {
    background-color: #B45309;
    border: 2px solid #F59E0B;
    color: #FFFFFF;
}
QPushButton#CovBtn {
    background-color: #242730;
    border: 1px solid #353A47;
    border-radius: 4px;
    color: #6B7280;
    padding: 2px 4px;
}
QPushButton#CovBtn[covered="true"] {
    background-color: #163325;
    border: 1px solid #22C55E;
    color: #BBF7D0;
}
QPushButton#CovBtn[multi="true"] {
    background-color: #1A3D2C;
    border: 2px solid #4ADE80;
    color: #DCFCE7;
}
QPlainTextEdit#RunnerLog {
    background-color: #121418;
    color: #D1D5DB;
    border: 1px solid #2C303B;
    border-radius: 4px;
    font-family: "Cascadia Code", "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
QStatusBar {
    background-color: #181A1F;
    color: #9CA3AF;
    border-top: 1px solid #2D313B;
}
"""


@dataclass
class FontRecord:
    path: Path
    source_kind: str  # "unicode" | "cad" | "custom"

    @property
    def key(self) -> str:
        return self.path.name.lower()


@dataclass
class GlyphEntry:
    char: str
    codepoint: str
    preview_raw: np.ndarray  # 44x44 uint8 grayscale (white ink on black)


def format_codepoint(ch: str) -> str:
    return f"U+{ord(ch):04X}"


def build_candidate_chars(source_kind: str, extra_chars: list[str] | None = None) -> list[str]:
    """Return deduplicated candidate characters ordered for fast visual inspection."""
    if source_kind == "cad":
        ordered = (
            _ASCII_LOWER
            + _ASCII_UPPER
            + _ASCII_DIGITS
            + _ASCII_PUNCT
            + _ISO_UNICODE_CHARS
            + _EXTRA_ENGINEERING_UNICODE
        )
    else:
        ordered = (
            _ISO_UNICODE_CHARS
            + _EXTRA_ENGINEERING_UNICODE
            + _ASCII_LOWER
            + _ASCII_UPPER
            + _ASCII_DIGITS
            + _ASCII_PUNCT
        )
    if extra_chars:
        ordered = list(extra_chars) + ordered

    seen: set[str] = set()
    result: list[str] = []
    for ch in ordered:
        if isinstance(ch, str) and len(ch) == 1 and ch not in seen:
            seen.add(ch)
            result.append(ch)
    return result


def _render_canvas_pil(fnt: ImageFont.FreeTypeFont, ch: str) -> np.ndarray:
    im = Image.new("L", (RENDER_CANVAS_PX, RENDER_CANVAS_PX), 0)
    draw = ImageDraw.Draw(im)
    draw.text((RENDER_CANVAS_PX // 2, RENDER_CANVAS_PX // 2), ch, fill=255, font=fnt, anchor="mm")
    return np.asarray(im, dtype=np.uint8)


def scan_font_glyphs(
    font_path: Path,
    source_kind: str,
    extra_chars: list[str] | None = None,
) -> list[GlyphEntry]:
    """
    Rasterize candidate characters through Pillow (matching train_gdt_cnn.py 1:1)
    and return only non-blank, non-.notdef glyphs with 44x44 preview bitmaps.
    """
    try:
        fnt = ImageFont.truetype(str(font_path), RENDER_FONT_PT)
    except Exception:
        return []

    try:
        notdef_ffff = _render_canvas_pil(fnt, "\uffff")
    except Exception:
        notdef_ffff = np.zeros((RENDER_CANVAS_PX, RENDER_CANVAS_PX), dtype=np.uint8)

    try:
        notdef_0000 = _render_canvas_pil(fnt, "\u0000")
    except Exception:
        notdef_0000 = np.zeros((RENDER_CANVAS_PX, RENDER_CANVAS_PX), dtype=np.uint8)
    has_notdef_0000 = int(notdef_0000.max()) > 40

    entries: list[GlyphEntry] = []
    for ch in build_candidate_chars(source_kind, extra_chars=extra_chars):
        try:
            arr = _render_canvas_pil(fnt, ch)
        except Exception:
            continue
        if int(arr.max()) <= 40:
            continue
        if np.array_equal(arr, notdef_ffff):
            continue
        if has_notdef_0000 and np.array_equal(arr, notdef_0000):
            continue

        pil_small = Image.fromarray(arr, mode="L").resize(
            (PREVIEW_PX, PREVIEW_PX), resample=Image.Resampling.LANCZOS
        )
        preview_arr = np.asarray(pil_small, dtype=np.uint8)
        entries.append(GlyphEntry(char=ch, codepoint=format_codepoint(ch), preview_raw=preview_arr))

    return entries


def array_to_qpixmap(arr_raw: np.ndarray, paper_view: bool) -> QPixmap:
    data = (255 - arr_raw) if paper_view else arr_raw
    contiguous = np.ascontiguousarray(data, dtype=np.uint8)
    h, w = contiguous.shape
    qimg = QImage(contiguous.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    return QPixmap.fromImage(qimg)


def serialize_font_map(draft_map: dict[str, dict]) -> dict:
    """Produce a clean, deterministic JSON payload for gdt_font_map.json (omitting unmapped chars)."""
    fonts_out: dict[str, dict] = {}
    for font_key in sorted(draft_map.keys()):
        entry = draft_map[font_key]
        raw_map: dict[str, str] = entry.get("char_to_class", {})
        verified_chars: set[str] = set(entry.get("verified_chars", set()))
        mappings = []
        for ch, cname in sorted(raw_map.items(), key=lambda kv: ord(kv[0])):
            if cname in VALID_CLASS_NAMES and len(ch) == 1:
                m_obj: dict = {
                    "char": ch,
                    "codepoint": format_codepoint(ch),
                    "class": cname,
                }
                if ch in verified_chars:
                    m_obj["verified"] = True
                mappings.append(m_obj)
        font_payload: dict = {
            "enabled": bool(entry.get("enabled", True)),
            "source_kind": str(entry.get("source_kind", "unicode")),
            "mappings": mappings,
        }
        font_path_str = entry.get("font_path")
        if isinstance(font_path_str, str) and font_path_str:
            font_payload["font_path"] = font_path_str
        fonts_out[font_key] = font_payload
    return {
        "version": 1,
        "fonts": fonts_out,
    }


def parse_saved_font_map_to_draft(saved: dict | None) -> dict[str, dict]:
    """Convert loaded gdt_font_map.json into mutable in-memory draft state."""
    draft: dict[str, dict] = {}
    if not saved or not isinstance(saved.get("fonts"), dict):
        return draft
    for font_key, entry in saved["fonts"].items():
        if not isinstance(font_key, str) or not isinstance(entry, dict):
            continue
        char_to_class: dict[str, str] = {}
        verified_chars: set[str] = set()
        raw_mappings = entry.get("mappings", [])
        if isinstance(raw_mappings, list):
            for item in raw_mappings:
                if not isinstance(item, dict):
                    continue
                ch = item.get("char")
                cname = item.get("class")
                if isinstance(ch, str) and len(ch) == 1 and cname in VALID_CLASS_NAMES:
                    char_to_class[ch] = cname
                    if item.get("verified"):
                        verified_chars.add(ch)
        draft[font_key.lower()] = {
            "enabled": bool(entry.get("enabled", True)),
            "source_kind": str(entry.get("source_kind", "unicode")),
            "font_path": str(entry.get("font_path", "")) if entry.get("font_path") else "",
            "char_to_class": char_to_class,
            "verified_chars": verified_chars,
        }
    return draft


class GlyphRowWidget(QFrame):
    """Single glyph row: 44x44 Pillow preview, char/codepoint, 14 GD&T buttons + NON button."""

    mappingChanged = Signal(str, object)  # (char, class_name or None)

    def __init__(
        self,
        glyph: GlyphEntry,
        assigned_class: str | None,
        paper_view: bool,
        symbol_font: QFont,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.glyph = glyph
        self._assigned_class: str | None = assigned_class if assigned_class in VALID_CLASS_NAMES else None
        self._paper_view = paper_view
        self._buttons: dict[str, QPushButton] = {}

        self.setObjectName("GlyphRow")
        self.setFrameShape(QFrame.Shape.NoFrame)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(6)

        # 44x44 Pillow preview tile
        self.preview_label = QLabel()
        self.preview_label.setFixedSize(PREVIEW_PX + 4, PREVIEW_PX + 4)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.preview_label)

        # Character + Unicode codepoint column
        meta_col = QVBoxLayout()
        meta_col.setContentsMargins(4, 0, 6, 0)
        meta_col.setSpacing(1)
        char_disp = repr(glyph.char) if glyph.char.isascii() else f"{glyph.char}"
        lbl_char = QLabel(char_disp)
        lbl_char.setFixedWidth(74)
        lbl_char.setStyleSheet("font-weight: 600; font-size: 13px; color: #F3F4F6;")
        lbl_cp = QLabel(glyph.codepoint)
        lbl_cp.setFixedWidth(74)
        lbl_cp.setStyleSheet(
            'font-family: "Cascadia Code", "Consolas", monospace; font-size: 10px; color: #9CA3AF;'
        )
        meta_col.addWidget(lbl_char)
        meta_col.addWidget(lbl_cp)
        layout.addLayout(meta_col)

        # 14 ISO 1101 Unicode GD&T symbol toggle buttons
        for cname, sym, short_code, cz_label in GDT_SYMBOLS:
            btn = QPushButton(sym)
            btn.setObjectName("SymBtn")
            btn.setFont(symbol_font)
            btn.setFixedSize(34, 34)
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            nice_name = cname.replace("_", " ").title()
            btn.setToolTip(f"{sym}  {nice_name} ({short_code})\n{cz_label}")
            btn.clicked.connect(lambda checked, c=cname: self._on_button_clicked(c, checked))
            self._buttons[cname] = btn
            layout.addWidget(btn)

        # Separator before NON button
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #3A3F4E;")
        sep.setFixedHeight(26)
        layout.addWidget(sep)

        # Optional NON (non_gdt) toggle button
        non_btn = QPushButton("NON")
        non_btn.setObjectName("NonBtn")
        non_btn.setFixedSize(46, 34)
        non_btn.setCheckable(True)
        non_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        non_btn.setToolTip("Mark as non_gdt negative training sample (e.g. confusing lookalike letter/symbol)")
        non_btn.clicked.connect(lambda checked: self._on_button_clicked(NON_GDT_CLASS, checked))
        self._buttons[NON_GDT_CLASS] = non_btn
        layout.addWidget(non_btn)

        layout.addStretch(1)

        self.set_paper_view(paper_view)
        self.set_assigned_class(self._assigned_class, emit=False)

    @property
    def assigned_class(self) -> str | None:
        return self._assigned_class

    def set_paper_view(self, paper_view: bool):
        self._paper_view = paper_view
        self.preview_label.setPixmap(array_to_qpixmap(self.glyph.preview_raw, paper_view))
        if paper_view:
            self.preview_label.setStyleSheet(
                "background-color: #FFFFFF; border: 1px solid #9CA3AF; border-radius: 3px;"
            )
        else:
            self.preview_label.setStyleSheet(
                "background-color: #000000; border: 1px solid #4B5563; border-radius: 3px;"
            )

    def set_assigned_class(self, cname: str | None, emit: bool = False):
        self._assigned_class = cname if cname in VALID_CLASS_NAMES else None
        for key, btn in self._buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == self._assigned_class)
            btn.blockSignals(False)
        self._refresh_row_style()
        if emit:
            self.mappingChanged.emit(self.glyph.char, self._assigned_class)

    def _on_button_clicked(self, cname: str, checked: bool):
        new_val = cname if checked else None
        self.set_assigned_class(new_val, emit=True)

    def _refresh_row_style(self):
        if self._assigned_class == NON_GDT_CLASS:
            self.setStyleSheet(
                "QFrame#GlyphRow { background-color: #27241E; border-left: 3px solid #D97706; "
                "border-bottom: 1px solid #2D313B; }"
            )
        elif self._assigned_class is not None:
            self.setStyleSheet(
                "QFrame#GlyphRow { background-color: #1F2824; border-left: 3px solid #16A34A; "
                "border-bottom: 1px solid #2D313B; }"
            )
        else:
            self.setStyleSheet(
                "QFrame#GlyphRow { background-color: #21242B; border-left: 3px solid transparent; "
                "border-bottom: 1px solid #2B2E38; }"
            )


class SampleSheetOptionsDialog(QDialog):
    """Compact options dialog launched by 'Save & Sample Sheets…'."""

    ALL_SETS = ["clean", "medium", "hard", "extreme_combo", "mixed"]

    def __init__(
        self,
        default_out_dir: Path,
        default_paper: bool,
        default_no_download: bool,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Generate Synthetic GD&T Sample Sheets")
        self.setMinimumWidth(460)

        root = QVBoxLayout(self)
        root.setSpacing(12)

        intro = QLabel(
            "Saves gdt_font_map.json first, then runs train_gdt_cnn.py --sample-sheet "
            "using your verified font mappings (no PyTorch required)."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #9CA3AF;")
        root.addWidget(intro)

        # Degradation sets checkboxes
        sets_box = QFrame()
        sets_box.setStyleSheet(
            "QFrame { background-color: #252830; border: 1px solid #353946; border-radius: 5px; }"
        )
        sets_lay = QVBoxLayout(sets_box)
        sets_hdr = QHBoxLayout()
        lbl_sets = QLabel("Degradation sets to generate:")
        lbl_sets.setStyleSheet("font-weight: 600; border: none;")
        sets_hdr.addWidget(lbl_sets)
        sets_hdr.addStretch(1)
        btn_clean_only = QPushButton("Clean Only")
        btn_clean_only.clicked.connect(lambda: self._select_sets(["clean"]))
        btn_all_sets = QPushButton("All 5 Sets")
        btn_all_sets.clicked.connect(lambda: self._select_sets(self.ALL_SETS))
        sets_hdr.addWidget(btn_clean_only)
        sets_hdr.addWidget(btn_all_sets)
        sets_lay.addLayout(sets_hdr)

        grid = QGridLayout()
        self.set_checks: dict[str, QCheckBox] = {}
        for i, sname in enumerate(self.ALL_SETS):
            cb = QCheckBox(sname)
            cb.setChecked(True)
            self.set_checks[sname] = cb
            grid.addWidget(cb, i // 3, i % 3)
        sets_lay.addLayout(grid)
        root.addWidget(sets_box)

        # Grid & style options
        form = QFormLayout()
        form.setSpacing(8)

        dim_row = QHBoxLayout()
        self.spin_rows = QSpinBox()
        self.spin_rows.setRange(1, 50)
        self.spin_rows.setValue(20)
        self.spin_cols = QSpinBox()
        self.spin_cols.setRange(1, 50)
        self.spin_cols.setValue(25)
        self.spin_scale = QSpinBox()
        self.spin_scale.setRange(1, 4)
        self.spin_scale.setValue(2)
        dim_row.addWidget(QLabel("Rows:"))
        dim_row.addWidget(self.spin_rows)
        dim_row.addWidget(QLabel("Cols:"))
        dim_row.addWidget(self.spin_cols)
        dim_row.addWidget(QLabel("Scale:"))
        dim_row.addWidget(self.spin_scale)
        dim_row.addStretch(1)
        form.addRow("Grid:", dim_row)

        self.order_combo = QComboBox()
        self.order_combo.addItems(["by-class", "random"])
        form.addRow("Tile order:", self.order_combo)

        self.cb_paper = QCheckBox("Paper view (black ink on white background)")
        self.cb_paper.setChecked(default_paper)
        form.addRow("Style:", self.cb_paper)

        self.cb_no_dl = QCheckBox("Skip downloading open fonts (--no-download-fonts)")
        self.cb_no_dl.setChecked(default_no_download)
        form.addRow("Network:", self.cb_no_dl)

        out_row = QHBoxLayout()
        self.out_edit = QLineEdit(str(default_out_dir))
        btn_browse = QPushButton("Browse…")
        btn_browse.clicked.connect(self._browse_out_dir)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(btn_browse)
        form.addRow("Output folder:", out_row)

        root.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("Save & Generate")
            ok_btn.setObjectName("SampleSheetBtn")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _select_sets(self, names: list[str]):
        wanted = set(names)
        for sname, cb in self.set_checks.items():
            cb.setChecked(sname in wanted)

    def _browse_out_dir(self):
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Output Folder for Sample Sheets", self.out_edit.text().strip() or str(_SCRIPT_DIR)
        )
        if chosen:
            self.out_edit.setText(chosen)

    def _validate_and_accept(self):
        if not self.selected_sets():
            QMessageBox.warning(self, "No Set Selected", "Please select at least one degradation set.")
            return
        self.accept()

    def selected_sets(self) -> list[str]:
        return [s for s in self.ALL_SETS if self.set_checks[s].isChecked()]

    def get_options(self) -> dict:
        return {
            "sets": self.selected_sets(),
            "rows": self.spin_rows.value(),
            "cols": self.spin_cols.value(),
            "scale": self.spin_scale.value(),
            "order": self.order_combo.currentText(),
            "paper": self.cb_paper.isChecked(),
            "no_download_fonts": self.cb_no_dl.isChecked(),
            "out_dir": Path(self.out_edit.text().strip() or str(_SCRIPT_DIR / "gdt_samples")),
        }


class GdtFontMapperWindow(QMainWindow):
    def __init__(self, font_map_path: Path, allow_download: bool = True):
        super().__init__()
        self.font_map_path = font_map_path
        self.allow_download = allow_download

        self.setWindowTitle("GD&T Font Mapper & Trainer — DRW Ballooning")
        self.resize(1180, 820)

        self.symbol_font = QFont("Segoe UI Symbol", 15)
        self.cov_symbol_font = QFont("Segoe UI Symbol", 13)

        # Load existing saved map if present
        saved = trainer.load_font_map(self.font_map_path)
        self.draft_map: dict[str, dict] = parse_saved_font_map_to_draft(saved)
        self._dirty: bool = False

        # Discover fonts (including any custom font paths already saved in gdt_font_map.json)
        extra_paths: list[Path] = []
        for entry in self.draft_map.values():
            hp = entry.get("font_path")
            if isinstance(hp, str) and hp and Path(hp).is_file():
                extra_paths.append(Path(hp))

        discovered = trainer.discover_font_files(
            allow_download=self.allow_download,
            extra_font_paths=extra_paths,
            extra_filenames=set(self.draft_map.keys()),
        )
        self.fonts: list[FontRecord] = [FontRecord(path=p, source_kind=kind) for p, kind in discovered]
        self._glyph_cache: dict[str, list[GlyphEntry]] = {}
        self._current_index: int = 0
        self._current_rows: list[GlyphRowWidget] = []
        self._active_filter: str = "all"  # "all" | "mapped" | "unmapped"
        self._paper_view: bool = False

        # Non-blocking QProcess runner state
        self._process: QProcess | None = None
        self._runner_mode: str = "idle"  # "idle" | "sample_sheet" | "training"
        self._sample_output_dir: Path = _SCRIPT_DIR / "gdt_samples"
        self._runner_output_dir: Path = self._sample_output_dir
        self._runner_saw_no_torch: bool = False

        self._build_ui()
        self._bind_shortcuts()

        if self.fonts:
            self._populate_font_dropdown()
            self._load_font_at(0)
        else:
            self._populate_font_dropdown()
            self._show_empty_state()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # --- Top Bar (2 compact rows) ---
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_lay = QVBoxLayout(top_bar)
        top_lay.setContentsMargins(10, 8, 10, 8)
        top_lay.setSpacing(6)

        # Row 1: Font navigation
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)

        self.btn_prev = QPushButton("◂ Prev")
        self.btn_prev.setToolTip("Previous font (Alt+Left)")
        self.btn_prev.clicked.connect(self._go_prev_font)
        nav_row.addWidget(self.btn_prev)

        self.font_combo = QComboBox()
        self.font_combo.setMinimumWidth(360)
        self.font_combo.currentIndexChanged.connect(self._on_font_combo_changed)
        nav_row.addWidget(self.font_combo, 1)

        self.btn_next = QPushButton("Next ▸")
        self.btn_next.setToolTip("Next font (Alt+Right)")
        self.btn_next.clicked.connect(self._go_next_font)
        nav_row.addWidget(self.btn_next)

        self.btn_add_font = QPushButton("Add Font…")
        self.btn_add_font.setToolTip("Inspect and map an additional .ttf / .ttc / .otf font file")
        self.btn_add_font.clicked.connect(self._on_add_font)
        nav_row.addWidget(self.btn_add_font)

        self.cb_skip_font = QCheckBox("Skip Font")
        self.cb_skip_font.setToolTip("Exclude this font from training & sample sheets without erasing its draft")
        self.cb_skip_font.toggled.connect(self._on_skip_font_toggled)
        nav_row.addWidget(self.cb_skip_font)

        self.btn_reset = QPushButton("Reset to Expected")
        self.btn_reset.setToolTip("Restore default expected Unicode or CAD mappings for the active font")
        self.btn_reset.clicked.connect(self._on_reset_font)
        nav_row.addWidget(self.btn_reset)

        top_lay.addLayout(nav_row)

        # Row 2: Filters, preview mode, and Save / Run actions
        act_row = QHBoxLayout()
        act_row.setSpacing(6)

        self.filter_group = QButtonGroup(self)
        self.filter_group.setExclusive(True)
        self.btn_filter_all = QPushButton("All")
        self.btn_filter_mapped = QPushButton("Mapped")
        self.btn_filter_unmapped = QPushButton("Unmapped")
        for key, btn in (
            ("all", self.btn_filter_all),
            ("mapped", self.btn_filter_mapped),
            ("unmapped", self.btn_filter_unmapped),
        ):
            btn.setObjectName("FilterBtn")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked, k=key: self._set_filter(k))
            self.filter_group.addButton(btn)
            act_row.addWidget(btn)
        self.btn_filter_all.setChecked(True)

        self.cb_paper = QCheckBox("Paper View")
        self.cb_paper.setToolTip("Toggle glyph thumbnails between raw white-on-black CNN input and black-on-white paper")
        self.cb_paper.toggled.connect(self._on_paper_view_toggled)
        act_row.addWidget(self.cb_paper)

        act_row.addStretch(1)

        self.btn_save = QPushButton("Save Table")
        self.btn_save.setObjectName("SaveBtn")
        self.btn_save.setToolTip("Write verified mappings to gdt_font_map.json (Ctrl+S)")
        self.btn_save.clicked.connect(self._save_table)
        act_row.addWidget(self.btn_save)

        self.btn_sample_sheets = QPushButton("Save & Sample Sheets…")
        self.btn_sample_sheets.setObjectName("SampleSheetBtn")
        self.btn_sample_sheets.setToolTip("Save gdt_font_map.json and generate 20×25 verification PNGs")
        self.btn_sample_sheets.clicked.connect(self._on_save_and_sample_sheets)
        act_row.addWidget(self.btn_sample_sheets)

        self.btn_run_train = QPushButton("Save & Run Training")
        self.btn_run_train.setObjectName("PrimaryTrainBtn")
        self.btn_run_train.setToolTip("Save gdt_font_map.json and run train_gdt_cnn.py to build gdt_classifier.onnx")
        self.btn_run_train.clicked.connect(self._on_save_and_train)
        act_row.addWidget(self.btn_run_train)

        self.btn_review_audit = QPushButton("Review Audit…")
        self.btn_review_audit.setToolTip(
            "Inspect and confirm suspected mislabeled font glyphs sorted by NOK frequency"
        )
        self.btn_review_audit.clicked.connect(self._on_open_audit_review)
        act_row.addWidget(self.btn_review_audit)

        top_lay.addLayout(act_row)
        main_lay.addWidget(top_bar)

        # --- 14-Symbol Coverage Strip ---
        cov_bar = QFrame()
        cov_bar.setObjectName("CoverageBar")
        cov_lay = QHBoxLayout(cov_bar)
        cov_lay.setContentsMargins(10, 6, 10, 6)
        cov_lay.setSpacing(4)

        cov_lbl = QLabel("Coverage:")
        cov_lbl.setStyleSheet("color: #9CA3AF; font-weight: 600; margin-right: 4px;")
        cov_lay.addWidget(cov_lbl)

        self._cov_buttons: dict[str, QPushButton] = {}
        for cname, sym, short_code, cz_label in GDT_SYMBOLS:
            btn = QPushButton(sym)
            btn.setObjectName("CovBtn")
            btn.setFont(self.cov_symbol_font)
            btn.setFixedHeight(30)
            btn.setMinimumWidth(34)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(f"{sym} {cname.replace('_', ' ').title()} ({short_code}) — not mapped yet")
            btn.clicked.connect(lambda _checked, c=cname: self._scroll_to_class(c))
            self._cov_buttons[cname] = btn
            cov_lay.addWidget(btn)

        cov_lay.addStretch(1)

        self.cov_summary_label = QLabel("0/14 GD&T")
        self.cov_summary_label.setStyleSheet("color: #D1D5DB; font-weight: 600;")
        cov_lay.addWidget(self.cov_summary_label)

        main_lay.addWidget(cov_bar)

        # --- Main Splitter: Glyph Scroll Area + Collapsible Runner Console ---
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setHandleWidth(5)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.rows_container = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_container)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(0)
        self.rows_layout.addStretch(1)
        self.scroll_area.setWidget(self.rows_container)
        self.splitter.addWidget(self.scroll_area)

        # Runner Console Panel
        self.runner_panel = QFrame()
        self.runner_panel.setObjectName("RunnerPanel")
        runner_lay = QVBoxLayout(self.runner_panel)
        runner_lay.setContentsMargins(10, 6, 10, 8)
        runner_lay.setSpacing(6)

        r_hdr = QHBoxLayout()
        r_hdr.setSpacing(8)
        self.runner_status_label = QLabel("Runner: Idle")
        self.runner_status_label.setStyleSheet("font-weight: 600; color: #9CA3AF;")
        r_hdr.addWidget(self.runner_status_label)
        r_hdr.addStretch(1)

        self.btn_stop_job = QPushButton("Stop")
        self.btn_stop_job.setObjectName("StopBtn")
        self.btn_stop_job.setEnabled(False)
        self.btn_stop_job.clicked.connect(self._stop_running_job)
        r_hdr.addWidget(self.btn_stop_job)

        self.btn_open_out = QPushButton("Open Output Folder")
        self.btn_open_out.setEnabled(False)
        self.btn_open_out.clicked.connect(self._open_runner_output_folder)
        r_hdr.addWidget(self.btn_open_out)

        btn_clear_log = QPushButton("Clear")
        btn_clear_log.clicked.connect(lambda: self.runner_log.clear())
        r_hdr.addWidget(btn_clear_log)

        btn_hide_log = QPushButton("Hide")
        btn_hide_log.clicked.connect(lambda: self._set_runner_panel_visible(False))
        r_hdr.addWidget(btn_hide_log)

        runner_lay.addLayout(r_hdr)

        self.runner_log = QPlainTextEdit()
        self.runner_log.setObjectName("RunnerLog")
        self.runner_log.setReadOnly(True)
        self.runner_log.setPlaceholderText(
            "Output from 'Save & Sample Sheets…' and 'Save & Run Training' streams here live."
        )
        runner_lay.addWidget(self.runner_log, 1)

        self.splitter.addWidget(self.runner_panel)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.runner_panel.setVisible(False)

        main_lay.addWidget(self.splitter, 1)

        # --- Status Bar ---
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.status_path_label = QLabel(f"Table: {self.font_map_path}")
        self.status_path_label.setStyleSheet("color: #9CA3AF; padding-right: 10px;")
        sb.addWidget(self.status_path_label, 1)

        self.btn_toggle_console = QPushButton("Show Runner Console")
        self.btn_toggle_console.setFlat(True)
        self.btn_toggle_console.setStyleSheet("color: #93C5FD; padding: 2px 8px; border: none;")
        self.btn_toggle_console.clicked.connect(
            lambda: self._set_runner_panel_visible(not self.runner_panel.isVisible())
        )
        sb.addPermanentWidget(self.btn_toggle_console)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save_table)
        QShortcut(QKeySequence("Alt+Left"), self, activated=self._go_prev_font)
        QShortcut(QKeySequence("Alt+Right"), self, activated=self._go_next_font)

    # ------------------------------------------------------------------
    # Font Discovery, Draft State & Preselection
    # ------------------------------------------------------------------
    def _ensure_draft_entry(self, rec: FontRecord, glyphs: list[GlyphEntry]) -> dict:
        """Return mutable draft entry for font, preselecting expected mappings on first visit."""
        existing = self.draft_map.get(rec.key)
        if existing is not None:
            if not existing.get("font_path"):
                existing["font_path"] = str(rec.path)
            return existing

        expected = trainer.get_expected_mappings_for_font(rec.source_kind)
        available_chars = {g.char for g in glyphs}
        preselected = {ch: cname for ch, cname in expected.items() if ch in available_chars}
        entry = {
            "enabled": True,
            "source_kind": rec.source_kind,
            "font_path": str(rec.path),
            "char_to_class": preselected,
        }
        self.draft_map[rec.key] = entry
        return entry

    def _get_glyphs_for_font(self, rec: FontRecord) -> list[GlyphEntry]:
        cached = self._glyph_cache.get(rec.key)
        if cached is not None:
            return cached
        extra_chars = list(self.draft_map.get(rec.key, {}).get("char_to_class", {}).keys())
        glyphs = scan_font_glyphs(rec.path, rec.source_kind, extra_chars=extra_chars)
        self._glyph_cache[rec.key] = glyphs
        return glyphs

    def _format_dropdown_item(self, idx: int, rec: FontRecord) -> str:
        total = len(self.fonts)
        kind_tag = rec.source_kind.upper()
        entry = self.draft_map.get(rec.key)
        if entry is None:
            status = "auto (unvisited)"
        elif not entry.get("enabled", True):
            status = "[Skipped]"
        else:
            c2c = entry.get("char_to_class", {})
            gdt_cnt = sum(1 for v in c2c.values() if v != NON_GDT_CLASS)
            non_cnt = sum(1 for v in c2c.values() if v == NON_GDT_CLASS)
            status = f"{gdt_cnt} mapped" + (f" · {non_cnt} NON" if non_cnt else "")
        return f"[{idx + 1}/{total}]  {rec.path.name}  ({kind_tag})  —  {status}"

    def _populate_font_dropdown(self):
        self.font_combo.blockSignals(True)
        self.font_combo.clear()
        for idx, rec in enumerate(self.fonts):
            self.font_combo.addItem(self._format_dropdown_item(idx, rec))
        if self.fonts:
            self.font_combo.setCurrentIndex(min(self._current_index, len(self.fonts) - 1))
        self.font_combo.blockSignals(False)
        self._update_nav_buttons()

    def _refresh_current_dropdown_label(self):
        if not self.fonts:
            return
        idx = self._current_index
        self.font_combo.setItemText(idx, self._format_dropdown_item(idx, self.fonts[idx]))

    def _update_nav_buttons(self):
        has_fonts = len(self.fonts) > 0
        self.btn_prev.setEnabled(has_fonts and self._current_index > 0)
        self.btn_next.setEnabled(has_fonts and self._current_index < len(self.fonts) - 1)
        self.cb_skip_font.setEnabled(has_fonts)
        self.btn_reset.setEnabled(has_fonts)

    def _show_empty_state(self):
        self._clear_rows()
        msg = QLabel("No GD&T fonts found automatically. Click 'Add Font…' to load a .ttf / .ttc / .otf file.")
        msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        msg.setStyleSheet("color: #9CA3AF; padding: 48px; font-size: 13px;")
        self.rows_layout.insertWidget(0, msg)

    def _clear_rows(self):
        self._current_rows.clear()
        while self.rows_layout.count() > 1:
            item = self.rows_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _load_font_at(self, idx: int):
        if not self.fonts:
            return
        idx = max(0, min(idx, len(self.fonts) - 1))
        self._current_index = idx
        rec = self.fonts[idx]

        self.font_combo.blockSignals(True)
        self.font_combo.setCurrentIndex(idx)
        self.font_combo.blockSignals(False)
        self._update_nav_buttons()

        glyphs = self._get_glyphs_for_font(rec)
        entry = self._ensure_draft_entry(rec, glyphs)
        char_to_class: dict[str, str] = entry["char_to_class"]

        self.cb_skip_font.blockSignals(True)
        self.cb_skip_font.setChecked(not entry.get("enabled", True))
        self.cb_skip_font.blockSignals(False)

        self._clear_rows()
        if not glyphs:
            empty = QLabel(f"Could not extract any non-blank ASCII or GD&T glyphs from '{rec.path.name}'.")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setStyleSheet("color: #F59E0B; padding: 40px;")
            self.rows_layout.insertWidget(0, empty)
        else:
            for glyph in glyphs:
                row = GlyphRowWidget(
                    glyph=glyph,
                    assigned_class=char_to_class.get(glyph.char),
                    paper_view=self._paper_view,
                    symbol_font=self.symbol_font,
                )
                row.mappingChanged.connect(self._on_row_mapping_changed)
                self._current_rows.append(row)
                self.rows_layout.insertWidget(self.rows_layout.count() - 1, row)

        self._apply_skip_visual_state(not entry.get("enabled", True))
        self._apply_filter_visibility()
        self._refresh_coverage_bar()
        self._refresh_current_dropdown_label()
        self.scroll_area.verticalScrollBar().setValue(0)
        self._update_window_title()
        self.status_path_label.setText(
            f"Font: {rec.path}  |  Table: {self.font_map_path}"
            + ("  (unsaved changes)" if self._dirty else "")
        )

    # ------------------------------------------------------------------
    # Row & Control Handlers
    # ------------------------------------------------------------------
    def _on_row_mapping_changed(self, ch: str, cname: object):
        if not self.fonts:
            return
        rec = self.fonts[self._current_index]
        entry = self.draft_map[rec.key]
        c2c: dict[str, str] = entry["char_to_class"]
        verified_chars: set[str] = entry.setdefault("verified_chars", set())
        if isinstance(cname, str) and cname in VALID_CLASS_NAMES:
            if c2c.get(ch) != cname:
                verified_chars.discard(ch)
            c2c[ch] = cname
        else:
            c2c.pop(ch, None)
            verified_chars.discard(ch)

        self._mark_dirty()
        self._apply_filter_visibility()
        self._refresh_coverage_bar()
        self._refresh_current_dropdown_label()

    def _on_skip_font_toggled(self, skipped: bool):
        if not self.fonts:
            return
        rec = self.fonts[self._current_index]
        entry = self.draft_map.get(rec.key)
        if entry is None:
            return
        entry["enabled"] = not skipped
        self._apply_skip_visual_state(skipped)
        self._mark_dirty()
        self._refresh_coverage_bar()
        self._refresh_current_dropdown_label()

    def _apply_skip_visual_state(self, skipped: bool):
        self.rows_container.setEnabled(not skipped)
        self.scroll_area.setStyleSheet(
            "QScrollArea { background-color: #17181C; }" if skipped else ""
        )

    def _on_reset_font(self):
        if not self.fonts:
            return
        rec = self.fonts[self._current_index]
        glyphs = self._get_glyphs_for_font(rec)
        expected = trainer.get_expected_mappings_for_font(rec.source_kind)
        avail = {g.char for g in glyphs}
        fresh_map = {ch: cname for ch, cname in expected.items() if ch in avail}

        entry = self.draft_map[rec.key]
        entry["char_to_class"] = fresh_map
        entry["enabled"] = True

        self.cb_skip_font.blockSignals(True)
        self.cb_skip_font.setChecked(False)
        self.cb_skip_font.blockSignals(False)
        self._apply_skip_visual_state(False)

        for row in self._current_rows:
            row.set_assigned_class(fresh_map.get(row.glyph.char), emit=False)

        self._mark_dirty()
        self._apply_filter_visibility()
        self._refresh_coverage_bar()
        self._refresh_current_dropdown_label()
        self.statusBar().showMessage(f"Reset '{rec.path.name}' to expected {rec.source_kind.upper()} defaults.", 3000)

    def _on_add_font(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Add Font File",
            str(_SCRIPT_DIR),
            "Fonts (*.ttf *.ttc *.otf);;All Files (*)",
        )
        if not file_path:
            return
        p = Path(file_path)
        low_key = p.name.lower()
        for i, existing in enumerate(self.fonts):
            if existing.key == low_key:
                self._load_font_at(i)
                return

        if low_key in trainer._CAD_GDT_FONT_CANDIDATES:
            kind = "cad"
        elif low_key in trainer._SYSTEM_FONT_CANDIDATES:
            kind = "unicode"
        else:
            kind = "custom"
        self.fonts.append(FontRecord(path=p, source_kind=kind))
        self._populate_font_dropdown()
        self._load_font_at(len(self.fonts) - 1)
        self._mark_dirty()

    def _go_prev_font(self):
        if self._current_index > 0:
            self._load_font_at(self._current_index - 1)

    def _go_next_font(self):
        if self._current_index < len(self.fonts) - 1:
            self._load_font_at(self._current_index + 1)

    def _on_font_combo_changed(self, idx: int):
        if 0 <= idx < len(self.fonts) and idx != self._current_index:
            self._load_font_at(idx)

    def _set_filter(self, mode: str):
        self._active_filter = mode
        self._apply_filter_visibility()

    def _apply_filter_visibility(self):
        mapped_cnt = 0
        total_cnt = len(self._current_rows)
        for row in self._current_rows:
            is_mapped = row.assigned_class is not None
            if is_mapped:
                mapped_cnt += 1
            if self._active_filter == "mapped":
                row.setVisible(is_mapped)
            elif self._active_filter == "unmapped":
                row.setVisible(not is_mapped)
            else:
                row.setVisible(True)

        unmapped_cnt = total_cnt - mapped_cnt
        self.btn_filter_all.setText(f"All ({total_cnt})")
        self.btn_filter_mapped.setText(f"Mapped ({mapped_cnt})")
        self.btn_filter_unmapped.setText(f"Unmapped ({unmapped_cnt})")

    def _on_paper_view_toggled(self, checked: bool):
        self._paper_view = checked
        for row in self._current_rows:
            row.set_paper_view(checked)

    def _refresh_coverage_bar(self):
        if not self.fonts:
            return
        rec = self.fonts[self._current_index]
        entry = self.draft_map.get(rec.key, {})
        c2c: dict[str, str] = entry.get("char_to_class", {})
        enabled = bool(entry.get("enabled", True))

        chars_by_class: dict[str, list[str]] = {cname: [] for cname, _, _, _ in GDT_SYMBOLS}
        non_chars: list[str] = []
        for ch, cname in c2c.items():
            if cname == NON_GDT_CLASS:
                non_chars.append(ch)
            elif cname in chars_by_class:
                chars_by_class[cname].append(ch)

        covered_symbols = 0
        for cname, sym, short_code, cz_label in GDT_SYMBOLS:
            mapped_list = chars_by_class[cname]
            cnt = len(mapped_list)
            if cnt > 0:
                covered_symbols += 1
            btn = self._cov_buttons[cname]
            btn.setText(f"{sym}×{cnt}" if cnt > 1 else sym)
            btn.setProperty("covered", "true" if cnt > 0 else "false")
            btn.setProperty("multi", "true" if cnt > 1 else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

            nice_name = cname.replace("_", " ").title()
            if cnt > 0:
                chars_preview = ", ".join(repr(c) if c.isascii() else c for c in mapped_list)
                btn.setToolTip(
                    f"{sym} {nice_name} ({short_code}) — {cnt} glyph(s): {chars_preview}\n"
                    f"{cz_label}  (Click to jump to row)"
                )
            else:
                btn.setToolTip(f"{sym} {nice_name} ({short_code}) — not mapped in this font\n{cz_label}")

        if not enabled:
            self.cov_summary_label.setText("Skipped (excluded from training)")
            self.cov_summary_label.setStyleSheet("color: #F59E0B; font-weight: 600;")
        else:
            extra = f" · {len(non_chars)} NON" if non_chars else ""
            self.cov_summary_label.setText(f"{covered_symbols}/14 GD&T{extra}")
            color = "#4ADE80" if covered_symbols == 14 else "#D1D5DB"
            self.cov_summary_label.setStyleSheet(f"color: {color}; font-weight: 600;")

    def _scroll_to_class(self, cname: str):
        for row in self._current_rows:
            if row.assigned_class == cname:
                if not row.isVisible():
                    self.btn_filter_all.setChecked(True)
                    self._set_filter("all")
                self.scroll_area.ensureWidgetVisible(row, 20, 60)
                return

    def _mark_dirty(self):
        self._dirty = True
        self._update_window_title()

    def _update_window_title(self):
        star = " *" if self._dirty else ""
        self.setWindowTitle(f"GD&T Font Mapper & Trainer — DRW Ballooning{star}")

    # ------------------------------------------------------------------
    # Save Mapping Table
    # ------------------------------------------------------------------
    def _save_table(self) -> bool:
        payload = serialize_font_map(self.draft_map)
        try:
            self.font_map_path.parent.mkdir(parents=True, exist_ok=True)
            self.font_map_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save Failed", f"Could not write '{self.font_map_path}':\n{exc}")
            return False

        self._dirty = False
        self._update_window_title()
        total_fonts = len(payload["fonts"])
        total_mappings = sum(len(v["mappings"]) for v in payload["fonts"].values() if v.get("enabled", True))
        self.statusBar().showMessage(
            f"Saved {self.font_map_path.name} ({total_fonts} font entries, {total_mappings} active mappings).",
            4500,
        )
        if self.fonts:
            rec = self.fonts[self._current_index]
            self.status_path_label.setText(f"Font: {rec.path}  |  Table: {self.font_map_path}")
        return True

    # ------------------------------------------------------------------
    # Save + Run Sample Sheets / Training (Non-Blocking QProcess)
    # ------------------------------------------------------------------
    def _set_runner_panel_visible(self, visible: bool):
        self.runner_panel.setVisible(visible)
        self.btn_toggle_console.setText("Hide Runner Console" if visible else "Show Runner Console")
        if visible:
            total_h = max(400, self.splitter.height())
            self.splitter.setSizes([int(total_h * 0.65), int(total_h * 0.35)])

    def _set_runner_busy(self, busy: bool):
        self.btn_sample_sheets.setEnabled(not busy)
        self.btn_run_train.setEnabled(not busy)
        self.btn_review_audit.setEnabled(not busy)
        self.btn_stop_job.setEnabled(busy)

    def _on_save_and_sample_sheets(self):
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(self, "Job Already Running", "Wait for or stop the current job first.")
            return
        dlg = SampleSheetOptionsDialog(
            default_out_dir=self._sample_output_dir,
            default_paper=self._paper_view,
            default_no_download=not self.allow_download,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if not self._save_table():
            return

        opts = dlg.get_options()
        self._sample_output_dir = opts["out_dir"]
        self._runner_output_dir = opts["out_dir"]
        train_script = _SCRIPT_DIR / "train_gdt_cnn.py"
        if not train_script.is_file():
            QMessageBox.critical(self, "Trainer Missing", f"Could not find '{train_script}'.")
            return

        args = [
            "-u",
            str(train_script),
            "--sample-sheet",
            "--font-map",
            str(self.font_map_path),
            "--sets",
            *opts["sets"],
            "--rows",
            str(opts["rows"]),
            "--cols",
            str(opts["cols"]),
            "--scale",
            str(opts["scale"]),
            "--order",
            opts["order"],
            "--out-dir",
            str(opts["out_dir"]),
        ]
        if opts["paper"]:
            args.append("--paper")
        if opts["no_download_fonts"]:
            args.append("--no-download-fonts")

        self._start_process(mode="sample_sheet", args=args, output_dir=opts["out_dir"])

    def _on_save_and_train(self):
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(self, "Job Already Running", "Wait for or stop the current job first.")
            return
        if not self._save_table():
            return

        train_script = _SCRIPT_DIR / "train_gdt_cnn.py"
        if not train_script.is_file():
            QMessageBox.critical(self, "Trainer Missing", f"Could not find '{train_script}'.")
            return

        args = ["-u", str(train_script), "--font-map", str(self.font_map_path), "--no-review"]
        if not self.allow_download:
            args.append("--no-download-fonts")

        assets_dir = _SCRIPT_DIR.parent / "assets"
        self._start_process(mode="training", args=args, output_dir=assets_dir)

    def _on_open_audit_review(self):
        if self._dirty:
            ans = QMessageBox.question(
                self,
                "Unsaved Font Mappings",
                "Save current changes to gdt_font_map.json before reviewing the Font Audit?",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if ans != QMessageBox.StandardButton.Save or not self._save_table():
                return

        audit_path = self._sample_output_dir / trainer.DEFAULT_AUDIT_FILE_NAME
        try:
            payload, audit_path = trainer.run_onnx_font_map_audit(
                font_map_path=self.font_map_path,
                out_audit_path=audit_path,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Font Audit Unavailable", f"Could not run font map audit:\n{exc}")
            return

        if not payload.get("items"):
            QMessageBox.information(
                self,
                "Font Audit Clean",
                "No suspected mislabeled font glyphs were found in gdt_font_map.json.",
            )
            return

        dlg = FontAuditReviewDialog(
            audit_payload=payload,
            font_map_path=self.font_map_path,
            audit_path=audit_path,
            parent=self,
        )
        dlg.exec()
        if dlg.saved_changes:
            saved = trainer.load_font_map(self.font_map_path)
            self.draft_map = parse_saved_font_map_to_draft(saved)
            self._dirty = False
            self._populate_font_dropdown()
            if self.fonts:
                self._load_font_at(min(self._current_index, len(self.fonts) - 1))
            self.statusBar().showMessage("Reloaded gdt_font_map.json after Font Audit review.", 4500)

    def _start_process(self, mode: str, args: list[str], output_dir: Path):
        self._runner_mode = mode
        self._runner_output_dir = output_dir
        self._runner_saw_no_torch = False
        self._set_runner_panel_visible(True)
        self.btn_open_out.setEnabled(False)
        self.runner_log.clear()

        title = "Generating Sample Sheets…" if mode == "sample_sheet" else "Training GD&T CNN…"
        self.runner_status_label.setText(f"Runner: {title}")
        self.runner_status_label.setStyleSheet("font-weight: 600; color: #60A5FA;")

        cmd_preview = " ".join([Path(sys.executable).name, *args])
        self._append_log(f"> {cmd_preview}\n")

        proc = QProcess(self)
        proc.setWorkingDirectory(str(_SCRIPT_DIR))
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        proc.setProcessEnvironment(env)

        proc.readyReadStandardOutput.connect(self._on_process_output)
        proc.finished.connect(self._on_process_finished)
        proc.errorOccurred.connect(self._on_process_error)

        self._process = proc
        self._set_runner_busy(True)
        proc.start(sys.executable, args)

    def _append_log(self, text: str):
        self.runner_log.moveCursor(self.runner_log.textCursor().MoveOperation.End)
        self.runner_log.insertPlainText(text)
        self.runner_log.ensureCursorVisible()

    def _on_process_output(self):
        if self._process is None:
            return
        raw = bytes(self._process.readAllStandardOutput())
        text = raw.decode("utf-8", errors="replace")
        if "No module named 'torch'" in text:
            self._runner_saw_no_torch = True
        self._append_log(text)

    def _on_process_error(self, err: QProcess.ProcessError):
        if err == QProcess.ProcessError.FailedToStart:
            self._append_log("\n[Error] Failed to launch Python subprocess.\n")
            self.runner_status_label.setText("Runner: Failed to start")
            self.runner_status_label.setStyleSheet("font-weight: 600; color: #F87171;")
            self._set_runner_busy(False)

    def _on_process_finished(self, exit_code: int, exit_status: QProcess.ExitStatus):
        self._set_runner_busy(False)
        was_sample = self._runner_mode == "sample_sheet"

        if exit_status == QProcess.ExitStatus.NormalExit and exit_code == 0:
            done_msg = (
                "Sample sheets generated!" if was_sample else "Training finished — gdt_classifier.onnx updated!"
            )
            self.runner_status_label.setText(f"Runner: {done_msg}")
            self.runner_status_label.setStyleSheet("font-weight: 600; color: #4ADE80;")
            self.btn_open_out.setEnabled(True)
            self.btn_open_out.setText("Open Samples Folder" if was_sample else "Open Model Folder")
            self._append_log(f"\n[Done] {done_msg}\n")
            if not was_sample:
                audit_path = self._sample_output_dir / trainer.DEFAULT_AUDIT_FILE_NAME
                if audit_path.is_file():
                    try:
                        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
                        n_items = len(audit_data.get("items", []))
                        if n_items > 0:
                            self._append_log(
                                f"[Audit] Found {n_items} suspected glyph(s) in gdt_font_map.json — opening review dialog...\n"
                            )
                            QTimer.singleShot(250, self._on_open_audit_review)
                    except Exception:
                        pass
        else:
            if self._runner_saw_no_torch:
                self._append_log(
                    "\n[Hint] PyTorch ('torch') is not installed in this Python environment. "
                    "Install PyTorch to train gdt_classifier.onnx (Sample Sheets work without PyTorch).\n"
                )
            self.runner_status_label.setText(f"Runner: Exited with code {exit_code}")
            self.runner_status_label.setStyleSheet("font-weight: 600; color: #F87171;")

        self._runner_mode = "idle"

    def _stop_running_job(self):
        if self._process is None or self._process.state() == QProcess.ProcessState.NotRunning:
            return
        self._append_log("\n[Stopping job...]\n")
        self._process.terminate()
        QTimer.singleShot(2500, self._force_kill_if_running)

    def _force_kill_if_running(self):
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()

    def _open_runner_output_folder(self):
        target = self._runner_output_dir
        if target.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    # ------------------------------------------------------------------
    # Close Guard
    # ------------------------------------------------------------------
    def closeEvent(self, event):
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            ans = QMessageBox.question(
                self,
                "Background Job Running",
                "A training or sample-sheet job is still running. Stop it and exit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._process.kill()
            self._process.waitForFinished(1500)

        if self._dirty:
            ans = QMessageBox.question(
                self,
                "Unsaved Font Mappings",
                f"Save changes to '{self.font_map_path.name}' before closing?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if ans == QMessageBox.StandardButton.Save:
                if not self._save_table():
                    event.ignore()
                    return

        event.accept()


def _format_class_label(cname: str) -> str:
    idx = trainer.GDT_CLASS_TO_INDEX.get(cname)
    if idx is None:
        return cname
    name, sym, cz = trainer.GDT_CLASSES[idx]
    short = trainer.GDT_SHORT_CODES.get(name, name.upper())
    if sym:
        return f"{sym}  {name} [{short}] — {cz}"
    return f"{name} [{short}] — {cz}"


def _render_large_glyph_pixmap(font_path: str, ch: str, box_px: int = 144) -> QPixmap:
    """Render a crisp black-on-white preview of `ch` from `font_path`."""
    canvas_px = 160
    pil = Image.new("L", (canvas_px, canvas_px), 255)
    try:
        fnt = ImageFont.truetype(font_path, 96)
        ImageDraw.Draw(pil).text((canvas_px * 0.5, canvas_px * 0.5), ch, fill=12, font=fnt, anchor="mm")
    except Exception:
        ImageDraw.Draw(pil).text((12, canvas_px // 2 - 8), "N/A", fill=120)
    pil = pil.resize((box_px, box_px), Image.Resampling.BILINEAR)
    arr = np.ascontiguousarray(np.asarray(pil, dtype=np.uint8))
    qimg = QImage(arr.data, box_px, box_px, box_px, QImage.Format.Format_Grayscale8).copy()
    return QPixmap.fromImage(qimg)


class FontAuditReviewDialog(QDialog):
    """
    Interaktivní revize podezřelých glyfů z Font Map Auditu (seřazeno od nejčastějších NOK chyb).
    Umožňuje jedním kliknutím nebo klávesou:
      - přijmout návrh CNN (A / Enter),
      - potvrdit původní třídu a označit jako ověřené (K -> verified=true),
      - vybrat jinou třídu z 28 tříd (C),
      - odebrat znak z gdt_font_map.json (Delete),
      - přeskočit (Space).
    """

    def __init__(
        self,
        audit_payload: dict,
        font_map_path: Path,
        audit_path: Path | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Font Map Audit — Potvrzení podezřelých glyfů (OK/NOK)")
        self.resize(980, 650)

        self.audit_payload = audit_payload
        self.font_map_path = Path(font_map_path).resolve()
        self.audit_path = audit_path
        self.items: list[dict] = list(audit_payload.get("items", []))
        self.decisions: dict[int, dict] = {}
        self._current_idx: int = 0
        self.saved_changes: bool = False
        self._dirty: bool = False

        self._build_ui()
        self._bind_shortcuts()
        self._populate_list()
        if self.items:
            self.list_widget.setCurrentRow(0)
            self._show_item(0)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header
        hdr = QHBoxLayout()
        title_lbl = QLabel("Font Map Audit — Podezřelé / nejčastější NOK glyfy")
        title_lbl.setStyleSheet("font-size: 15px; font-weight: 700; color: #F9FAFB;")
        hdr.addWidget(title_lbl)
        hdr.addStretch(1)
        self.progress_lbl = QLabel("0 / 0")
        self.progress_lbl.setStyleSheet(
            "background-color: #252830; border: 1px solid #3F4452; border-radius: 5px; "
            "padding: 3px 10px; font-weight: 600; color: #93C5FD;"
        )
        hdr.addWidget(self.progress_lbl)
        root.addLayout(hdr)

        # Main splitter: queue list on left, detail review card on right
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumWidth(290)
        self.list_widget.setStyleSheet(
            "QListWidget { background-color: #15171B; border: 1px solid #343844; border-radius: 6px; padding: 4px; }"
            "QListWidget::item { padding: 6px 8px; border-radius: 4px; }"
            "QListWidget::item:selected { background-color: #1D4ED8; color: #FFFFFF; }"
        )
        self.list_widget.currentRowChanged.connect(self._on_row_selected)
        splitter.addWidget(self.list_widget)

        # Right review panel
        right_card = QFrame()
        right_card.setStyleSheet(
            "QFrame#AuditCard { background-color: #23262E; border: 1px solid #343844; border-radius: 8px; }"
        )
        right_card.setObjectName("AuditCard")
        r_lay = QVBoxLayout(right_card)
        r_lay.setContentsMargins(16, 14, 16, 14)
        r_lay.setSpacing(12)

        # Identity row: Font + char + codepoint
        id_row = QHBoxLayout()
        self.lbl_font_badge = QLabel("")
        self.lbl_font_badge.setStyleSheet(
            "background-color: #1E3A5F; color: #BFDBFE; border: 1px solid #3B82F6; "
            "border-radius: 5px; padding: 4px 10px; font-weight: 700; font-size: 13px;"
        )
        id_row.addWidget(self.lbl_font_badge)

        self.lbl_char_badge = QLabel("")
        self.lbl_char_badge.setStyleSheet(
            'background-color: #2D313B; color: #F9FAFB; border: 1px solid #4B5563; '
            'border-radius: 5px; padding: 4px 10px; font-family: "Cascadia Code", "Consolas", monospace; '
            "font-size: 13px; font-weight: 600;"
        )
        id_row.addWidget(self.lbl_char_badge)

        self.lbl_status_badge = QLabel("")
        self.lbl_status_badge.setStyleSheet("font-weight: 600; padding: 3px 8px; border-radius: 4px;")
        id_row.addWidget(self.lbl_status_badge)
        id_row.addStretch(1)
        r_lay.addLayout(id_row)

        self.lbl_stats = QLabel("")
        self.lbl_stats.setStyleSheet("color: #D1D5DB; font-size: 12px;")
        self.lbl_stats.setWordWrap(True)
        r_lay.addWidget(self.lbl_stats)

        # Preview area: large clean font render + eval NOK tiles
        prev_row = QHBoxLayout()
        prev_row.setSpacing(14)

        left_prev_box = QVBoxLayout()
        left_prev_box.setSpacing(4)
        lbl_clean_hdr = QLabel("Čistý glyf přímo z fontu")
        lbl_clean_hdr.setStyleSheet("color: #9CA3AF; font-size: 11px; font-weight: 600;")
        lbl_clean_hdr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_prev_box.addWidget(lbl_clean_hdr)

        self.lbl_large_preview = QLabel()
        self.lbl_large_preview.setFixedSize(152, 152)
        self.lbl_large_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_large_preview.setStyleSheet(
            "background-color: #FFFFFF; border: 2px solid #4B5563; border-radius: 6px;"
        )
        left_prev_box.addWidget(self.lbl_large_preview)
        prev_row.addLayout(left_prev_box)

        nok_box_frame = QFrame()
        nok_box_frame.setStyleSheet(
            "QFrame { background-color: #181A20; border: 1px solid #343844; border-radius: 6px; }"
        )
        nok_vlay = QVBoxLayout(nok_box_frame)
        nok_vlay.setContentsMargins(10, 8, 10, 8)
        nok_vlay.setSpacing(6)
        self.lbl_nok_hdr = QLabel("Ukázky NOK dlaždic z evaluace:")
        self.lbl_nok_hdr.setStyleSheet("color: #FCA5A5; font-size: 11px; font-weight: 600; border: none;")
        nok_vlay.addWidget(self.lbl_nok_hdr)

        self.nok_tiles_grid = QHBoxLayout()
        self.nok_tiles_grid.setSpacing(8)
        nok_vlay.addLayout(self.nok_tiles_grid)
        nok_vlay.addStretch(1)
        prev_row.addWidget(nok_box_frame, 1)
        r_lay.addLayout(prev_row)

        # Comparison boxes: Current map vs CNN suggestion
        cmp_row = QHBoxLayout()
        cmp_row.setSpacing(10)

        cur_frame = QFrame()
        cur_frame.setStyleSheet(
            "QFrame { background-color: #2B1F22; border: 1px solid #991B1B; border-radius: 6px; }"
        )
        cur_lay = QVBoxLayout(cur_frame)
        cur_lay.setContentsMargins(10, 8, 10, 8)
        cur_lay.setSpacing(2)
        l_cur_t = QLabel("Aktuálně v gdt_font_map.json")
        l_cur_t.setStyleSheet("color: #FCA5A5; font-size: 11px; border: none;")
        cur_lay.addWidget(l_cur_t)
        self.lbl_current_class = QLabel("")
        self.lbl_current_class.setStyleSheet("color: #FFFFFF; font-size: 14px; font-weight: 700; border: none;")
        self.lbl_current_class.setWordWrap(True)
        cur_lay.addWidget(self.lbl_current_class)
        cmp_row.addWidget(cur_frame, 1)

        sug_frame = QFrame()
        sug_frame.setStyleSheet(
            "QFrame { background-color: #162B22; border: 1px solid #15803D; border-radius: 6px; }"
        )
        sug_lay = QVBoxLayout(sug_frame)
        sug_lay.setContentsMargins(10, 8, 10, 8)
        sug_lay.setSpacing(2)
        l_sug_t = QLabel("Návrh CNN modelu")
        l_sug_t.setStyleSheet("color: #86EFAC; font-size: 11px; border: none;")
        sug_lay.addWidget(l_sug_t)
        self.lbl_suggested_class = QLabel("")
        self.lbl_suggested_class.setStyleSheet("color: #FFFFFF; font-size: 14px; font-weight: 700; border: none;")
        self.lbl_suggested_class.setWordWrap(True)
        sug_lay.addWidget(self.lbl_suggested_class)
        cmp_row.addWidget(sug_frame, 1)
        r_lay.addLayout(cmp_row)

        # Primary action buttons
        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(8)

        self.btn_accept = QPushButton("✓ Přijmout návrh CNN  [Enter / A]")
        self.btn_accept.setStyleSheet(
            "QPushButton { background-color: #15803D; border: 1px solid #22C55E; color: #FFFFFF; "
            "font-weight: 700; padding: 8px 14px; border-radius: 6px; }"
            "QPushButton:hover { background-color: #16A34A; }"
        )
        self.btn_accept.clicked.connect(self._on_accept_cnn)
        btn_row1.addWidget(self.btn_accept, 2)

        self.btn_keep = QPushButton("🔒 Ponechat & ověřit  [K]")
        self.btn_keep.setStyleSheet(
            "QPushButton { background-color: #1E3A5F; border: 1px solid #3B82F6; color: #FFFFFF; "
            "font-weight: 600; padding: 8px 14px; border-radius: 6px; }"
            "QPushButton:hover { background-color: #2563EB; }"
        )
        self.btn_keep.clicked.connect(self._on_keep_verified)
        btn_row1.addWidget(self.btn_keep, 1)
        r_lay.addLayout(btn_row1)

        # Custom class picker row
        custom_row = QHBoxLayout()
        custom_row.setSpacing(8)
        lbl_pick = QLabel("Jiná třída:")
        lbl_pick.setStyleSheet("color: #D1D5DB; font-weight: 600;")
        custom_row.addWidget(lbl_pick)

        self.combo_custom = QComboBox()
        for cname, _, _ in trainer.GDT_CLASSES:
            self.combo_custom.addItem(_format_class_label(cname), cname)
        custom_row.addWidget(self.combo_custom, 1)

        self.btn_apply_custom = QPushButton("Použít zvolenou  [C]")
        self.btn_apply_custom.clicked.connect(self._on_apply_custom)
        custom_row.addWidget(self.btn_apply_custom)
        r_lay.addLayout(custom_row)

        # Secondary actions: Remove / Skip / Prev / Next
        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(8)

        self.btn_remove = QPushButton("✕ Odebrat znak z mapy  [Del]")
        self.btn_remove.setStyleSheet(
            "QPushButton { background-color: #7F1D1D; border: 1px solid #EF4444; color: #FFFFFF; "
            "font-weight: 600; padding: 6px 12px; border-radius: 5px; }"
            "QPushButton:hover { background-color: #B91C1C; }"
        )
        self.btn_remove.clicked.connect(self._on_remove_mapping)
        btn_row2.addWidget(self.btn_remove)

        self.btn_skip = QPushButton("Přeskočit  [Space]")
        self.btn_skip.clicked.connect(self._on_skip)
        btn_row2.addWidget(self.btn_skip)

        btn_row2.addStretch(1)

        self.btn_prev = QPushButton("◂ Předchozí")
        self.btn_prev.clicked.connect(lambda: self._step(-1))
        btn_row2.addWidget(self.btn_prev)

        self.btn_next = QPushButton("Další ▸")
        self.btn_next.clicked.connect(lambda: self._step(1))
        btn_row2.addWidget(self.btn_next)
        r_lay.addLayout(btn_row2)

        r_lay.addStretch(1)
        splitter.addWidget(right_card)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

        # Bottom footer
        footer = QHBoxLayout()
        hint = QLabel("Zkratky: Enter/A = přijmout CNN · K = ponechat & ověřit · C = jiná třída · Del = odebrat · Space = přeskočit")
        hint.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        footer.addWidget(hint, 1)

        self.btn_save = QPushButton("Uložit do gdt_font_map.json")
        self.btn_save.setObjectName("PrimaryTrainBtn")
        self.btn_save.setEnabled(False)
        self.btn_save.clicked.connect(self._on_save_and_close)
        footer.addWidget(self.btn_save)

        btn_close = QPushButton("Zavřít")
        btn_close.clicked.connect(self.close)
        footer.addWidget(btn_close)
        root.addLayout(footer)

    def _bind_shortcuts(self):
        QShortcut(QKeySequence("A"), self, activated=self._on_accept_cnn)
        QShortcut(QKeySequence("Return"), self, activated=self._on_accept_cnn)
        QShortcut(QKeySequence("Enter"), self, activated=self._on_accept_cnn)
        QShortcut(QKeySequence("K"), self, activated=self._on_keep_verified)
        QShortcut(QKeySequence("C"), self, activated=self._on_apply_custom)
        QShortcut(QKeySequence("Delete"), self, activated=self._on_remove_mapping)
        QShortcut(QKeySequence("Space"), self, activated=self._on_skip)

    def _populate_list(self):
        self.list_widget.clear()
        for idx, it in enumerate(self.items):
            item = QListWidgetItem(self._format_list_row(idx, it))
            self.list_widget.addItem(item)
        self._update_progress_header()

    def _format_list_row(self, idx: int, it: dict) -> str:
        dec = self.decisions.get(idx)
        if dec is None:
            icon = "●"
        elif dec["action"] == "relabel":
            icon = "✓"
        elif dec["action"] == "keep_verified":
            icon = "🔒"
        elif dec["action"] == "remove":
            icon = "✕"
        else:
            icon = "–"
        ch = it["char"]
        ch_disp = repr(ch) if ch.isascii() else f"'{ch}'"
        nok_n = int(it.get("nok_total", 0))
        freq = f"{nok_n}× NOK" if nok_n > 0 else f"clean {it.get('clean_conf', 0.0)*100:.0f}%"
        mc = trainer.GDT_SHORT_CODES.get(it["map_class"], it["map_class"])
        sc = trainer.GDT_SHORT_CODES.get(it["suggested_class"], it["suggested_class"])
        return f"{icon} {it['font_key']}  {ch_disp}  ({freq})  {mc}->{sc}"

    def _refresh_list_row(self, idx: int):
        if 0 <= idx < self.list_widget.count():
            self.list_widget.item(idx).setText(self._format_list_row(idx, self.items[idx]))

    def _update_progress_header(self):
        total = len(self.items)
        decided = sum(1 for d in self.decisions.values() if d["action"] != "skip")
        self.progress_lbl.setText(
            f"Položka {self._current_idx + 1 if total else 0} / {total}  |  Rozhodnuto: {decided}"
        )
        self.btn_save.setEnabled(decided > 0)
        self.btn_save.setText(
            f"Uložit změny ({decided}) do {self.font_map_path.name}" if decided > 0 else f"Uložit do {self.font_map_path.name}"
        )

    def _on_row_selected(self, row: int):
        if 0 <= row < len(self.items):
            self._current_idx = row
            self._show_item(row)

    def _show_item(self, idx: int):
        it = self.items[idx]
        ch = it["char"]
        ch_disp = repr(ch) if ch.isascii() else f"'{ch}'"
        self.lbl_font_badge.setText(f"{it['font_key']}  [{it.get('source_kind', 'font').upper()}]")
        self.lbl_font_badge.setToolTip(it.get("font_path", ""))
        self.lbl_char_badge.setText(f"znak: {ch_disp}   {it.get('codepoint', '')}")

        dec = self.decisions.get(idx)
        if dec is None:
            self.lbl_status_badge.setText("Čeká na potvrzení")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #78350F; color: #FDE68A; padding: 3px 8px; border-radius: 4px; font-weight: 600;"
            )
        elif dec["action"] == "relabel":
            self.lbl_status_badge.setText(f"✓ Změna -> {dec['new_class']}")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #14532D; color: #86EFAC; padding: 3px 8px; border-radius: 4px; font-weight: 600;"
            )
        elif dec["action"] == "keep_verified":
            self.lbl_status_badge.setText("🔒 Ponecháno & ověřeno")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #1E3A5F; color: #93C5FD; padding: 3px 8px; border-radius: 4px; font-weight: 600;"
            )
        elif dec["action"] == "remove":
            self.lbl_status_badge.setText("✕ Odebráno z mapy")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #7F1D1D; color: #FCA5A5; padding: 3px 8px; border-radius: 4px; font-weight: 600;"
            )
        else:
            self.lbl_status_badge.setText("– Přeskočeno")
            self.lbl_status_badge.setStyleSheet(
                "background-color: #374151; color: #D1D5DB; padding: 3px 8px; border-radius: 4px; font-weight: 600;"
            )

        lv = it.get("nok_by_level", {})
        nok_total = int(it.get("nok_total", 0))
        clean_pred = it.get("clean_pred_class", it["suggested_class"])
        clean_conf = float(it.get("clean_conf", 0.0)) * 100.0
        self.lbl_stats.setText(
            f"Eval NOK: {nok_total}× "
            f"(clean: {lv.get('clean', 0)} · medium: {lv.get('medium', 0)} · "
            f"hard: {lv.get('hard', 0)} · extreme: {lv.get('extreme_combo', 0)})   |   "
            f"Čistý glyf CNN: {clean_pred} ({clean_conf:.1f} %)"
        )

        # Render large clean glyph from the exact font file
        pm = _render_large_glyph_pixmap(it.get("font_path", ""), ch, box_px=144)
        self.lbl_large_preview.setPixmap(pm)

        # Populate eval NOK sample thumbnails
        while self.nok_tiles_grid.count():
            child = self.nok_tiles_grid.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        samples = it.get("sample_tiles_b64", [])
        if samples:
            self.lbl_nok_hdr.setText(f"Ukázky NOK dlaždic z evaluace ({len(samples)}):")
            for s in samples[:6]:
                cell = QWidget()
                c_lay = QVBoxLayout(cell)
                c_lay.setContentsMargins(0, 0, 0, 0)
                c_lay.setSpacing(2)
                tile_lbl = QLabel()
                tile_lbl.setFixedSize(64, 64)
                tile_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                tile_lbl.setStyleSheet("background-color: #FFFFFF; border: 1px solid #DC2626; border-radius: 3px;")
                try:
                    raw_png = base64.b64decode(s["png_b64"])
                    qpm = QPixmap()
                    qpm.loadFromData(raw_png, "PNG")
                    tile_lbl.setPixmap(
                        qpm.scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)
                    )
                except Exception:
                    pass
                c_lay.addWidget(tile_lbl)
                p_short = trainer.GDT_SHORT_CODES.get(s.get("pred", ""), s.get("pred", ""))
                cap = QLabel(f"{s.get('level', '')[:3]}:{p_short} {int(round(s.get('conf', 0)*100))}%")
                cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cap.setStyleSheet("color: #FCA5A5; font-size: 9px; border: none;")
                c_lay.addWidget(cap)
                self.nok_tiles_grid.addWidget(cell)
            self.nok_tiles_grid.addStretch(1)
        else:
            self.lbl_nok_hdr.setText("Ukázky NOK dlaždic z evaluace:")
            empty_lbl = QLabel(
                "Nalezeno čistým auditem gdt_font_map.json proti aktuálnímu ONNX modelu.\n"
                "(Po plném trénování se zde zobrazí i konkrétní degradované NOK dlaždice.)"
            )
            empty_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px; border: none;")
            empty_lbl.setWordWrap(True)
            self.nok_tiles_grid.addWidget(empty_lbl)

        self.lbl_current_class.setText(_format_class_label(it["map_class"]))
        self.lbl_suggested_class.setText(_format_class_label(it["suggested_class"]))

        sug_short = trainer.GDT_SHORT_CODES.get(it["suggested_class"], it["suggested_class"])
        self.btn_accept.setText(f"✓ Přijmout návrh CNN: {it['suggested_class']} [{sug_short}]  [Enter / A]")
        self.btn_keep.setText(f"🔒 Ponechat '{it['map_class']}' & ověřit  [K]")

        # Pre-select suggested class in custom dropdown
        cb_idx = self.combo_custom.findData(it["suggested_class"])
        if cb_idx >= 0:
            self.combo_custom.setCurrentIndex(cb_idx)

        self.btn_prev.setEnabled(idx > 0)
        self.btn_next.setEnabled(idx < len(self.items) - 1)
        self._update_progress_header()

    def _record_decision(self, decision: dict):
        if not self.items:
            return
        self.decisions[self._current_idx] = decision
        if decision["action"] != "skip":
            self._dirty = True
        self._refresh_list_row(self._current_idx)
        self._show_item(self._current_idx)
        self._advance_to_next_pending()

    def _advance_to_next_pending(self):
        n = len(self.items)
        if n == 0:
            return
        for offset in range(1, n + 1):
            cand = (self._current_idx + offset) % n
            if cand not in self.decisions:
                self.list_widget.setCurrentRow(cand)
                return
        # Všechno rozhodnuto — posun o +1 pokud nejsme na konci
        if self._current_idx < n - 1:
            self.list_widget.setCurrentRow(self._current_idx + 1)

    def _step(self, delta: int):
        nxt = max(0, min(len(self.items) - 1, self._current_idx + delta))
        if nxt != self._current_idx:
            self.list_widget.setCurrentRow(nxt)

    def _on_accept_cnn(self):
        if not self.items:
            return
        sug = self.items[self._current_idx]["suggested_class"]
        self._record_decision({"action": "relabel", "new_class": sug})

    def _on_keep_verified(self):
        if not self.items:
            return
        self._record_decision({"action": "keep_verified"})

    def _on_apply_custom(self):
        if not self.items:
            return
        chosen = self.combo_custom.currentData()
        if isinstance(chosen, str) and chosen in VALID_CLASS_NAMES:
            cur = self.items[self._current_idx]["map_class"]
            if chosen == cur:
                self._record_decision({"action": "keep_verified"})
            else:
                self._record_decision({"action": "relabel", "new_class": chosen})

    def _on_remove_mapping(self):
        if not self.items:
            return
        self._record_decision({"action": "remove"})

    def _on_skip(self):
        if not self.items:
            return
        self._record_decision({"action": "skip"})

    def _apply_and_save_changes(self) -> bool:
        try:
            raw = json.loads(self.font_map_path.read_text(encoding="utf-8"))
        except Exception as exc:
            QMessageBox.critical(self, "Chyba čtení mapy", f"Nelze načíst '{self.font_map_path}':\n{exc}")
            return False

        fonts_dict = raw.get("fonts", {})
        key_lookup = {k.lower(): k for k in fonts_dict.keys()}

        changed_cnt = 0
        resolved_keys: set[tuple[str, str]] = set()
        for idx, dec in self.decisions.items():
            act = dec["action"]
            if act == "skip":
                continue
            it = self.items[idx]
            fk_actual = key_lookup.get(it["font_key"].lower())
            if fk_actual is None:
                continue
            fobj = fonts_dict[fk_actual]
            mappings = fobj.get("mappings", [])
            ch = it["char"]

            if act == "remove":
                new_m = [m for m in mappings if m.get("char") != ch]
                if len(new_m) != len(mappings):
                    fobj["mappings"] = new_m
                    changed_cnt += 1
                    resolved_keys.add((it["font_key"].lower(), ch))
            elif act == "relabel":
                new_cls = dec["new_class"]
                for m in mappings:
                    if m.get("char") == ch:
                        m["class"] = new_cls
                        m["verified"] = True
                        changed_cnt += 1
                        resolved_keys.add((it["font_key"].lower(), ch))
                        break
            elif act == "keep_verified":
                for m in mappings:
                    if m.get("char") == ch:
                        m["verified"] = True
                        changed_cnt += 1
                        resolved_keys.add((it["font_key"].lower(), ch))
                        break

        try:
            self.font_map_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Chyba ukládání", f"Nelze uložit '{self.font_map_path}':\n{exc}")
            return False

        # Aktualizujeme i font_audit.json, aby vyřešené položky zmizely
        if self.audit_path is not None and self.audit_path.is_file():
            try:
                remaining = [
                    it for it in self.items if (it["font_key"].lower(), it["char"]) not in resolved_keys
                ]
                updated_audit = dict(self.audit_payload)
                updated_audit["items"] = remaining
                self.audit_path.write_text(
                    json.dumps(updated_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            except Exception:
                pass

        self.saved_changes = changed_cnt > 0
        self._dirty = False
        QMessageBox.information(
            self,
            "Uloženo",
            f"Uloženo {changed_cnt} úprav do '{self.font_map_path.name}'.\n"
            "Pro projevení změn v modelu spusť znovu trénování:\n"
            "python tools/train_gdt_cnn.py --no-download-fonts --rounds 3 --seed 42",
        )
        return True

    def _on_save_and_close(self):
        if self._apply_and_save_changes():
            self.accept()

    def closeEvent(self, event):
        if self._dirty:
            ans = QMessageBox.question(
                self,
                "Neuložené změny",
                f"Uložit potvrzené úpravy do '{self.font_map_path.name}' před zavřením?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if ans == QMessageBox.StandardButton.Save:
                if not self._apply_and_save_changes():
                    event.ignore()
                    return
        event.accept()


def launch_font_audit_review(audit_path: Path, font_map_path: Path) -> bool:
    """Spustí samostatné okno revize Font Map Auditu (volatelné z train_gdt_cnn.py)."""
    if not audit_path.is_file():
        return False
    payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if not payload.get("items"):
        return False
    app = QApplication.instance()
    created_app = app is None
    if created_app:
        app = QApplication(sys.argv)
        _apply_dark_fusion_palette(app)
    dlg = FontAuditReviewDialog(audit_payload=payload, font_map_path=font_map_path, audit_path=audit_path)
    dlg.exec()
    return dlg.saved_changes


def _apply_dark_fusion_palette(app: QApplication):
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#1E2025"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#E5E7EB"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#15171B"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#252830"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#E5E7EB"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#2E323C"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#E5E7EB"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#2563EB"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(pal)
    app.setStyleSheet(DARK_STYLESHEET)


def main():
    parser = argparse.ArgumentParser(
        description="Visual PySide6 GD&T font glyph mapper with built-in sample-sheet & training runner."
    )
    parser.add_argument(
        "--font-map",
        type=Path,
        default=trainer.get_default_font_map_path(),
        help=f"Path to mapping JSON file (default: ./{trainer.DEFAULT_FONT_MAP_NAME}).",
    )
    parser.add_argument(
        "--no-download-fonts",
        action="store_true",
        help="Skip downloading open TTF fonts into ./fonts on startup.",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    _apply_dark_fusion_palette(app)

    win = GdtFontMapperWindow(
        font_map_path=args.font_map,
        allow_download=not args.no_download_fonts,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
