from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QVBoxLayout,
    QWidget,
)

from config import natural_sort_key
from dimension_detector import spec_needs_symbol_font, spec_to_shortcodes
from locales import LocaleManager

DIMENSION_KINDS = ("dimension", "gdt", "thread", "surface", "chamfer", "manual")


class PageImportDialog(QDialog):
    def __init__(self, loc: LocaleManager, total_pages: int, is_pdf: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle(loc.tr("dlg.import.title"))
        layout = QFormLayout(self)

        self.page_spin = QSpinBox()
        self.page_spin.setRange(1, max(1, total_pages))
        self.page_spin.setValue(1)
        layout.addRow(loc.tr("dlg.import.page", total=total_pages), self.page_spin)

        self.dpi_combo = None
        if is_pdf:
            self.dpi_combo = QComboBox()
            for dpi in [100, 150, 200, 300, 400]:
                self.dpi_combo.addItem(f"{dpi} DPI", dpi)
            self.dpi_combo.setCurrentIndex(1)  # Výchozí 150 DPI
            layout.addRow(loc.tr("dlg.import.dpi"), self.dpi_combo)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def selected_page_index(self) -> int:
        return self.page_spin.value() - 1

    def selected_dpi(self) -> int:
        return self.dpi_combo.currentData() if self.dpi_combo else 150


class ChangeDpiDialog(QDialog):
    def __init__(self, loc: LocaleManager, current_w: int, current_h: int, current_dpi: int, is_pdf: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle(loc.tr("dlg.dpi.title"))
        self.current_w = current_w
        self.current_h = current_h
        self.current_dpi = current_dpi

        layout = QFormLayout(self)

        src_type = loc.tr("dlg.dpi.type_pdf") if is_pdf else loc.tr("dlg.dpi.type_raster")
        layout.addRow(loc.tr("dlg.dpi.type"), QLabel(src_type))
        layout.addRow(loc.tr("dlg.dpi.cur_size"), QLabel(f"{current_w} × {current_h} px ({current_dpi} DPI)"))

        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(36, 1200)
        self.dpi_spin.setValue(current_dpi)
        self.dpi_spin.setSuffix(" DPI")
        layout.addRow(loc.tr("dlg.dpi.new_dpi"), self.dpi_spin)

        self.new_size_lbl = QLabel(f"{current_w} × {current_h} px")
        layout.addRow(loc.tr("dlg.dpi.new_size"), self.new_size_lbl)

        self.scale_markers_cb = QCheckBox(loc.tr("dlg.dpi.scale_markers"))
        self.scale_markers_cb.setChecked(True)
        layout.addRow(self.scale_markers_cb)

        self.dpi_spin.valueChanged.connect(self._update_preview)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _update_preview(self, new_dpi: int):
        ratio = new_dpi / float(self.current_dpi)
        nw = max(1, int(round(self.current_w * ratio)))
        nh = max(1, int(round(self.current_h * ratio)))
        self.new_size_lbl.setText(f"{nw} × {nh} px")


class LayerTreeWidget(QTreeWidget):
    """Strom vrstev podporující přetahování značek mezi vrstvami."""

    markersDroppedToLayer = Signal(list, str)  # ([MarkerItem, ...], target_layer_id)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setExpandsOnDoubleClick(False)

    def dragMoveEvent(self, event):
        target = self.itemAt(event.position().toPoint())
        if target is None:
            event.ignore()
            return
        data = target.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            event.ignore()
            return
        if data[0] in ("layer", "marker"):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        target = self.itemAt(event.position().toPoint())
        if target is None:
            event.ignore()
            return
        data = target.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            event.ignore()
            return

        if data[0] == "layer":
            target_layer_id = data[1]
        elif data[0] == "marker" and target.parent() is not None:
            pdata = target.parent().data(0, Qt.ItemDataRole.UserRole)
            target_layer_id = pdata[1] if isinstance(pdata, tuple) and pdata[0] == "layer" else ""
        else:
            event.ignore()
            return

        dropped_markers = []
        for sel_item in self.selectedItems():
            sdata = sel_item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(sdata, tuple) and sdata[0] == "marker":
                dropped_markers.append(sdata[1])

        event.ignore()
        if dropped_markers and target_layer_id:
            self.markersDroppedToLayer.emit(dropped_markers, target_layer_id)


class SpecItemDelegate(QStyledItemDelegate):
    """
    Editor buňky Specification: při dvojkliku přepne z Unicode symbolů (Segoe UI Symbol)
    do čitelných krátkých kódů (POS, FLAT, DIA, RA, PM, DEG...) v běžném písmu.
    """

    def createEditor(self, parent, option, index):
        editor = QLineEdit(parent)
        editor.setFont(parent.font())
        return editor

    def setEditorData(self, editor, index):
        marker = index.data(Qt.ItemDataRole.UserRole)
        if marker is not None:
            raw = spec_to_shortcodes(
                marker.effective_spec(),
                marker.dim_kind,
                is_custom=bool(marker.dim_spec_custom),
            )
        else:
            raw = str(index.data(Qt.ItemDataRole.EditRole) or "")
        editor.setText(raw)
        editor.selectAll()

    def setModelData(self, editor, model, index):
        model.setData(index, editor.text().strip(), Qt.ItemDataRole.EditRole)


class DimensionsTableWidget(QWidget):
    """
    Synchronizovaná editovatelná tabulka zakótovaných značek (levý panel)
    s obousměrným výběrem, inteligentní editací specifikace (krátké kódy <-> Unicode symboly),
    žlutým zvýrazněním volných textových specifikací, mazáním a exportem do XLSX / CSV.
    """

    COL_BALLOON = 0
    COL_SPEC = 1
    COL_NOMINAL = 2
    COL_TOL_UP = 3
    COL_TOL_LO = 4

    TABLE_COLUMN_HEADERS = ["Balloon", "Specification", "Nom", "Tol+", "Tol-"]
    SHORTCODES_PANEL_WIDTH = 230

    SHORTCODE_REFERENCE: list[tuple[str, str, str]] = [
        ("POS", "⌖", "Position"),
        ("FLAT", "⏥", "Flatness"),
        ("STR", "⏤", "Straightness"),
        ("CIRC", "○", "Circularity"),
        ("CYL", "⌭", "Cylindricity"),
        ("PERP", "⊥", "Perpendicularity"),
        ("PAR", "∥", "Parallelism"),
        ("ANG", "∠", "Angularity"),
        ("PROFS", "⌓", "Profile Surface"),
        ("PROFL", "⌒", "Profile Line"),
        ("CONC", "◎", "Concentricity"),
        ("SYM", "⌯", "Symmetry"),
        ("RUN", "↗", "Circular Runout"),
        ("TRUN", "⌰", "Total Runout"),
        ("DIA", "Ø", "Diameter"),
        ("SDIA", "SØ", "Spherical Ø"),
        ("RAD", "R", "Radius"),
        ("SR", "SR", "Spherical R"),
        ("SQ", "□", "Square"),
        ("PM", "±", "Plus / Minus"),
        ("DEG", "°", "Degrees"),
        ("MMC", "Ⓜ", "Max Material"),
        ("LMC", "Ⓛ", "Least Material"),
        ("RFS", "Ⓢ", "Regardless"),
        ("RA/RZ/RQ", "Ra", "Roughness"),
        ("THD", "M×", "Thread"),
        ("CH", "C / ×45°", "Chamfer"),
        ("CBORE", "⌴", "Counterbore"),
        ("CSINK", "⌵", "Countersink"),
        ("DEPTH", "↧", "Depth"),
    ]

    _EDITABLE_COL_TO_FIELD: dict[int, str] = {
        COL_BALLOON: "text",
        COL_NOMINAL: "dim_nominal",
        COL_TOL_UP: "dim_tol_upper",
        COL_TOL_LO: "dim_tol_lower",
    }

    markersSelected = Signal(list)  # list[MarkerItem]
    markerFieldEdited = Signal(object, str, str)  # (MarkerItem, field_name, new_value)
    markerSpecEdited = Signal(object, str)  # (MarkerItem, raw_input_text)
    deleteRequested = Signal(list)  # list[MarkerItem]
    exportRequested = Signal()
    shortcodesToggled = Signal(bool, int)  # (is_open, panel_width_px)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._updating = False
        self._row_markers: list = []
        self._loc: LocaleManager | None = None

        self._root_layout = QHBoxLayout(self)
        self._root_layout.setContentsMargins(6, 6, 6, 6)
        self._root_layout.setSpacing(6)

        left_pane = QWidget()
        layout = QVBoxLayout(left_pane)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.search_edit = QLineEdit()
        self.search_edit.setClearButtonEnabled(True)
        top_row.addWidget(self.search_edit, stretch=1)

        self.lbl_shortcodes = QLabel("Short Codes")
        top_row.addWidget(self.lbl_shortcodes)

        self.btn_shortcodes = QPushButton("▸")
        self.btn_shortcodes.setFixedSize(24, 24)
        self.btn_shortcodes.setToolTip("Show short codes")
        top_row.addWidget(self.btn_shortcodes)

        layout.addLayout(top_row)

        bar = QHBoxLayout()
        bar.setSpacing(6)

        self.summary_label = QLabel("")
        bar.addWidget(self.summary_label)
        bar.addStretch()

        self.btn_remove = QPushButton()
        self.btn_remove.setEnabled(False)
        bar.addWidget(self.btn_remove)

        self.btn_export = QPushButton()
        bar.addWidget(self.btn_export)

        layout.addLayout(bar)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(self.TABLE_COLUMN_HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.setItemDelegateForColumn(self.COL_SPEC, SpecItemDelegate(self.table))

        base_pt = self.table.font().pointSize()
        self._symbol_font = QFont("Segoe UI Symbol", base_pt if base_pt > 0 else 10)

        hdr = self.table.horizontalHeader()
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(32)
        for col in (
            self.COL_BALLOON,
            self.COL_SPEC,
            self.COL_NOMINAL,
            self.COL_TOL_UP,
            self.COL_TOL_LO,
        ):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(self.COL_BALLOON, 54)
        self.table.setColumnWidth(self.COL_SPEC, 140)
        self.table.setColumnWidth(self.COL_NOMINAL, 54)
        self.table.setColumnWidth(self.COL_TOL_UP, 50)
        self.table.setColumnWidth(self.COL_TOL_LO, 50)

        layout.addWidget(self.table, stretch=1)
        self._root_layout.addWidget(left_pane, stretch=1)

        # Rozbalovací panel přehledu krátkých kódů vpravo (výchozí skrytý)
        self.shortcodes_panel = self._build_shortcodes_panel()
        self.shortcodes_panel.setVisible(False)
        self._root_layout.addWidget(self.shortcodes_panel)

        self.search_edit.textChanged.connect(self._apply_filter)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.btn_remove.clicked.connect(self._on_remove_clicked)
        self.btn_export.clicked.connect(self.exportRequested.emit)
        self.btn_shortcodes.clicked.connect(self._toggle_shortcodes_panel)

    def _build_shortcodes_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(self.SHORTCODES_PANEL_WIDTH)
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(4, 0, 2, 0)
        pl.setSpacing(4)

        self.shortcodes_title = QLabel("Short Codes")
        title_font = self.shortcodes_title.font()
        title_font.setBold(True)
        self.shortcodes_title.setFont(title_font)
        pl.addWidget(self.shortcodes_title)

        ref_table = QTableWidget(len(self.SHORTCODE_REFERENCE), 3)
        ref_table.setHorizontalHeaderLabels(["Code", "Sym", "Meaning"])
        ref_table.verticalHeader().setVisible(False)
        ref_table.verticalHeader().setDefaultSectionSize(21)
        ref_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        ref_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        ref_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        ref_table.setAlternatingRowColors(True)

        code_font = QFont(self.table.font())
        code_font.setBold(True)
        center_align = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignHCenter

        for r_idx, (code, sym, meaning) in enumerate(self.SHORTCODE_REFERENCE):
            c_code = QTableWidgetItem(code)
            c_code.setFont(code_font)
            c_sym = QTableWidgetItem(sym)
            c_sym.setFont(self._symbol_font)
            c_sym.setTextAlignment(int(center_align))
            c_name = QTableWidgetItem(meaning)
            ref_table.setItem(r_idx, 0, c_code)
            ref_table.setItem(r_idx, 1, c_sym)
            ref_table.setItem(r_idx, 2, c_name)

        rhdr = ref_table.horizontalHeader()
        rhdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        pl.addWidget(ref_table, stretch=1)

        self.shortcodes_examples = QLabel(
            "POS DIA 0.05 MMC | A | B\nDIA 25 +0.05 / -0.02   |   25 PM 0.1"
        )
        self.shortcodes_examples.setWordWrap(True)
        ex_font = self.shortcodes_examples.font()
        if ex_font.pointSize() > 1:
            ex_font.setPointSize(max(7, ex_font.pointSize() - 1))
        self.shortcodes_examples.setFont(ex_font)
        pl.addWidget(self.shortcodes_examples)
        return panel

    def _toggle_shortcodes_panel(self):
        opened = not self.shortcodes_panel.isVisible()
        # Změříme šířku doku PŘED setVisible(), aby nedošlo k dvojitému rozšíření tabulky
        parent_dock = self.parentWidget()
        pre_w = parent_dock.width() if parent_dock is not None else self.width()
        delta_w = self.SHORTCODES_PANEL_WIDTH + self._root_layout.spacing()
        target_w = (pre_w + delta_w) if opened else max(260, pre_w - delta_w)

        self.shortcodes_panel.setVisible(opened)
        self.btn_shortcodes.setText("◂" if opened else "▸")
        self._update_shortcodes_tooltip()
        self.shortcodesToggled.emit(opened, target_w)

    def _update_shortcodes_tooltip(self):
        opened = self.shortcodes_panel.isVisible()
        if self._loc is not None:
            key = "dims.shortcodes_close_tip" if opened else "dims.shortcodes_open_tip"
            self.btn_shortcodes.setToolTip(self._loc.tr(key))
        else:
            self.btn_shortcodes.setToolTip("Hide short codes" if opened else "Show short codes")

    def retranslate_ui(self, loc: LocaleManager):
        self._loc = loc
        self.search_edit.setPlaceholderText(loc.tr("dims.search_placeholder"))
        self.btn_remove.setText(loc.tr("dims.btn_remove"))
        self.btn_export.setText(loc.tr("dims.btn_export"))
        self.lbl_shortcodes.setText(loc.tr("dims.shortcodes_title"))
        self.shortcodes_title.setText(loc.tr("dims.shortcodes_title"))
        self._update_shortcodes_tooltip()
        self.table.setHorizontalHeaderLabels(self.TABLE_COLUMN_HEADERS)
        self._update_summary()

    def _custom_row_brush(self) -> QBrush:
        base_col = self.table.palette().color(QPalette.ColorRole.Base)
        if base_col.lightness() < 128:
            return QBrush(QColor("#4A4322"))
        return QBrush(QColor("#FEF9C3"))

    def _make_cell(
        self,
        text: str,
        editable: bool = False,
        align=Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
    ):
        item = QTableWidgetItem(text)
        item.setTextAlignment(int(align))
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if editable:
            flags |= Qt.ItemFlag.ItemIsEditable
        item.setFlags(flags)
        return item

    def _update_summary(self):
        total = len(self._row_markers)
        linked = sum(1 for m in self._row_markers if bool(m.effective_spec().strip()))
        if self._loc is not None:
            self.summary_label.setText(self._loc.tr("dims.summary", total=total, linked=linked))
        else:
            self.summary_label.setText(f"{total} ({linked} linked)")

    def refresh_rows(self, markers: list, selected_markers: set):
        ordered = sorted(markers, key=lambda m: natural_sort_key(m.text))
        self._updating = True
        try:
            self._row_markers = ordered
            self.table.setRowCount(len(ordered))
            center_align = Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignHCenter
            custom_brush = self._custom_row_brush()
            custom_tip = self._loc.tr("dims.tip_custom_spec") if self._loc is not None else ""

            for row_idx, m in enumerate(ordered):
                spec_txt = m.effective_spec()
                is_custom = bool(m.dim_spec_custom)

                c_balloon = self._make_cell(m.text, editable=True, align=center_align)
                c_balloon.setData(Qt.ItemDataRole.UserRole, m)

                c_spec = self._make_cell(spec_txt, editable=True)
                c_spec.setData(Qt.ItemDataRole.UserRole, m)
                if not is_custom and spec_needs_symbol_font(spec_txt, m.dim_kind):
                    c_spec.setFont(self._symbol_font)

                c_nom = self._make_cell(m.dim_nominal, editable=True)
                c_tup = self._make_cell(m.dim_tol_upper, editable=True)
                c_tlo = self._make_cell(m.dim_tol_lower, editable=True)

                row_cells = (c_balloon, c_spec, c_nom, c_tup, c_tlo)
                if is_custom:
                    for cell in row_cells:
                        cell.setBackground(custom_brush)
                        if custom_tip:
                            cell.setToolTip(custom_tip)

                self.table.setItem(row_idx, self.COL_BALLOON, c_balloon)
                self.table.setItem(row_idx, self.COL_SPEC, c_spec)
                self.table.setItem(row_idx, self.COL_NOMINAL, c_nom)
                self.table.setItem(row_idx, self.COL_TOL_UP, c_tup)
                self.table.setItem(row_idx, self.COL_TOL_LO, c_tlo)

            self._apply_filter(self.search_edit.text())
            self._select_markers_internal(selected_markers)
            self._update_summary()
            self.btn_remove.setEnabled(bool(self.selected_markers()))
        finally:
            self._updating = False

    def sync_selection(self, selected_markers: set):
        if self._updating:
            return
        self._updating = True
        try:
            self._select_markers_internal(selected_markers)
            self.btn_remove.setEnabled(bool(self.selected_markers()))
        finally:
            self._updating = False

    def _select_markers_internal(self, selected_markers: set):
        self.table.clearSelection()
        first_row = -1
        for row_idx, m in enumerate(self._row_markers):
            if m in selected_markers:
                self.table.selectRow(row_idx)
                if first_row == -1 and not self.table.isRowHidden(row_idx):
                    first_row = row_idx
        if first_row >= 0:
            item = self.table.item(first_row, self.COL_BALLOON)
            if item is not None:
                self.table.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)

    def _apply_filter(self, query: str):
        needle = query.strip().lower()
        for row_idx, m in enumerate(self._row_markers):
            if not needle:
                self.table.setRowHidden(row_idx, False)
                continue
            spec_txt = m.effective_spec()
            spec_short = spec_to_shortcodes(
                spec_txt, m.dim_kind, is_custom=bool(m.dim_spec_custom)
            )
            haystack = " ".join(
                [
                    m.text,
                    spec_txt,
                    spec_short,
                    m.dim_zone,
                    m.dim_kind,
                    m.dim_nominal,
                    m.dim_tol_upper,
                    m.dim_tol_lower,
                    m.dim_source,
                ]
            ).lower()
            self.table.setRowHidden(row_idx, needle not in haystack)

    def selected_markers(self) -> list:
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
        return [self._row_markers[r] for r in rows if 0 <= r < len(self._row_markers)]

    def _on_table_selection_changed(self):
        if self._updating:
            return
        sel = self.selected_markers()
        self.btn_remove.setEnabled(bool(sel))
        self.markersSelected.emit(sel)

    def _on_table_item_changed(self, item: QTableWidgetItem):
        if self._updating:
            return
        row = item.row()
        col = item.column()
        if not (0 <= row < len(self._row_markers)):
            return
        marker = self._row_markers[row]
        if col == self.COL_SPEC:
            self.markerSpecEdited.emit(marker, item.text().strip())
            return
        field = self._EDITABLE_COL_TO_FIELD.get(col)
        if field is None:
            return
        self.markerFieldEdited.emit(marker, field, item.text().strip())

    def _on_remove_clicked(self):
        sel = self.selected_markers()
        if sel:
            self.deleteRequested.emit(sel)
