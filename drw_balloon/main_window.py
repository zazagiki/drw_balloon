import copy
import math
from pathlib import Path
import time
import uuid

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, QThread, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QBrush,
    QColor,
    QCursor,
    QDesktopServices,
    QImage,
    QKeySequence,
    QPalette,
    QPixmap,
    QShortcut,
    QTransform,
    QUndoStack,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QToolBar,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .canvas import CanvasView
from .commands import (
    AddLayerCommand,
    AddMarkerCommand,
    DeleteLayerCommand,
    DeleteMarkersCommand,
    EditMarkersCommand,
    MoveMarkersCommand,
    RenameLayerCommand,
    TransformBackgroundCommand,
)
from .config import (
    APP_RELEASES_URL,
    APP_REPO_URL,
    MAX_RECENT_FILES,
    SUPPORTED_DROP_EXTS,
    get_app_settings,
    natural_sort_key,
    step_diameter_preset,
)
from .dimension_detector import (
    DetectedDimension,
    compose_specification,
    compute_iso_zone,
    detect_from_pdf_hybrid,
    detect_from_raster_rgb,
    find_aware_detection,
    get_last_imperial_probability,
    get_last_raw_ocr_boxes,
    is_raster_ocr_available,
    parse_spec_input,
    update_gdt_spec_tolerance,
)
from .geometry import (
    create_align_icon,
    create_aware_balloon_icon,
    create_debug_detect_icon,
    create_direction_icon,
    create_mode_icon,
    create_table_list_icon,
    create_toolbar_icon,
    create_zoom_icon,
)
from .items import (
    AwareTargetOverlayItem,
    DebugDetectionsOverlayItem,
    MarkerItem,
    RawOcrDebugOverlayItem,
)
from .locales import LocaleManager
from .project_io import (
    export_dimensions_csv,
    export_dimensions_xlsx,
    export_scene_to_file,
    load_bproj_archive_image,
    load_source_image,
    prompt_import_options,
    render_pdf_page_image,
    render_scene_to_image,
    save_bproj_archive,
)
from .widgets import (
    AboutDialog,
    BackgroundTaskWorker,
    BusyProgressDialog,
    ChangeDpiDialog,
    DimensionsTableWidget,
    LayerTreeWidget,
    UpdateCheckWorker,
)


class DetectionWorker(QThread):
    finishedDetection = Signal(int, list, str, float, list)  # (gen, detections, mode, imp_prob, raw_ocr_boxes)

    def __init__(
        self,
        generation_id: int,
        pdf_bytes: bytes | None,
        page_index: int,
        dpi: int,
        rotation: int,
        crop_norm: tuple[float, float, float, float] | None,
        rgb_bytes: bytes | None,
        img_w: int,
        img_h: int,
        bytes_per_line: int,
        filter_border: bool,
        filter_titleblock: bool,
        parent=None,
    ):
        super().__init__(parent)
        self.generation_id = generation_id
        self.pdf_bytes = pdf_bytes
        self.page_index = page_index
        self.dpi = dpi
        self.rotation = rotation
        self.crop_norm = crop_norm
        self.rgb_bytes = rgb_bytes
        self.img_w = img_w
        self.img_h = img_h
        self.bytes_per_line = bytes_per_line
        self.filter_border = filter_border
        self.filter_titleblock = filter_titleblock

    def run(self):
        try:
            if self.pdf_bytes is not None:
                dets, mode_label = detect_from_pdf_hybrid(
                    self.pdf_bytes,
                    self.page_index,
                    self.dpi,
                    cw_rotation=self.rotation,
                    crop_norm=self.crop_norm,
                    rgb_bytes=self.rgb_bytes,
                    img_w=self.img_w,
                    img_h=self.img_h,
                    bytes_per_line=self.bytes_per_line,
                    filter_border=self.filter_border,
                    filter_titleblock=self.filter_titleblock,
                )
                self.finishedDetection.emit(
                    self.generation_id,
                    dets,
                    mode_label,
                    get_last_imperial_probability(),
                    get_last_raw_ocr_boxes(),
                )
            elif self.rgb_bytes is not None:
                dets = detect_from_raster_rgb(
                    self.rgb_bytes,
                    self.img_w,
                    self.img_h,
                    self.bytes_per_line,
                    filter_border=self.filter_border,
                    filter_titleblock=self.filter_titleblock,
                )
                self.finishedDetection.emit(
                    self.generation_id,
                    dets,
                    "raster OCR",
                    get_last_imperial_probability(),
                    get_last_raw_ocr_boxes(),
                )
            else:
                self.finishedDetection.emit(self.generation_id, [], "none", 0.0, [])
        except Exception:
            self.finishedDetection.emit(self.generation_id, [], "error", 0.0, [])


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1400, 900)
        self.setAcceptDrops(True)
        self.settings = get_app_settings()
        self.loc = LocaleManager(self.settings)
        self.current_theme = str(self.settings.value("ui/theme", "system"))
        self._update_worker: UpdateCheckWorker | None = None

        self.undo_stack = QUndoStack(self)
        self.scene = QGraphicsScene(self)
        self.view = CanvasView(self.scene, self)
        self.setCentralWidget(self.view)

        # Podklad a jeho metadata
        self.bg_item = QGraphicsPixmapItem()
        self.bg_item.setZValue(0.0)
        self.bg_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.scene.addItem(self.bg_item)
        self.bg_pixmap = QPixmap()
        self.bg_dpi: int = 300
        self.pdf_bytes: bytes | None = None
        self.pdf_page_index: int = 0
        self.pdf_rotation: int = 0
        self.pdf_crop_norm: tuple[float, float, float, float] | None = None
        self.pdf_min_line_width_mm: float = 0.0
        self._busy_worker: BackgroundTaskWorker | None = None
        self._busy_dialog: BusyProgressDialog | None = None
        self._detect_t0: float = 0.0
        self._detect_est_s: float = 1.5
        self._detect_timer = QTimer(self)
        self._detect_timer.setInterval(40)
        self._detect_timer.timeout.connect(self._tick_detect_progress)

        # Debug vrstva detekovaných kót, tajný Ctrl+D OCR překryv, Aware Ballooning a asynchronní detekce
        self.debug_overlay = DebugDetectionsOverlayItem()
        self.debug_overlay.setVisible(False)
        self.scene.addItem(self.debug_overlay)

        self.raw_ocr_overlay = RawOcrDebugOverlayItem()
        self.raw_ocr_overlay.setVisible(False)
        self.scene.addItem(self.raw_ocr_overlay)

        self.aware_overlay = AwareTargetOverlayItem()
        self.aware_overlay.set_show_cone(self.settings.value("ui/show_aware_cone", False, type=bool))
        self.scene.addItem(self.aware_overlay)
        self._aware_matched: DetectedDimension | None = None

        self._detect_generation: int = 0
        self._detect_worker: DetectionWorker | None = None
        self._active_workers: list[DetectionWorker] = []
        self._last_detect_mode: str = ""
        self._ocr_ready: bool = False
        self._status_flash_step: int = 0
        self._status_flash_timer = QTimer(self)
        self._status_flash_timer.setSingleShot(True)
        self._status_flash_timer.timeout.connect(self._advance_status_flash)

        self.source_filename: str = ""
        self.source_stem: str = "projekt"
        self.source_dir: str = ""
        self.current_project_path: str | None = None
        saved_place_mode = str(self.settings.value("ui/last_place_mode", "place_aware"))
        self._last_place_mode: str = saved_place_mode if saved_place_mode in ("place", "place_aware") else "place_aware"
        self._mode_before_crop: str = self._last_place_mode

        # Vrstvy značek
        self.layers: list[dict] = []
        self.active_layer_id: str = ""
        self.bg_visible: bool = True
        self._expanded_layer_ids: set[str] = set()

        # Výchozí styl značek (načtený z settings.ini)
        self.cur_diameter = int(self.settings.value("style/diameter", 36))
        self.cur_angle: int | None = 45
        self.cur_border_color = QColor(str(self.settings.value("style/border_color", "#E51C23")))
        self.cur_fill_color = QColor(str(self.settings.value("style/fill_color", "#FFFFFF")))
        self.cur_text_color = QColor(str(self.settings.value("style/text_color", "#000000")))

        self._updating_ui = False
        self._updating_tree = False
        self._updating_dims_table = False
        self._slider_start_states: list[tuple[MarkerItem, dict]] | None = None

        self._init_default_layers()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_right_dock()
        self._build_dimensions_dock()
        self._connect_signals()

        self._updating_ui = True
        self.auto_num_cb.setChecked(self.settings.value("style/auto_num", True, type=bool))
        self.pad_spin.setValue(int(self.settings.value("style/pad", 2)))
        if self.auto_num_cb.isChecked():
            self.text_edit.setText(self._format_auto_number(self.next_num_spin.value()))
        self._updating_ui = False

        self.retranslate_ui()
        self.apply_theme(self.current_theme)
        self._update_direction_icons()
        self._sync_ghost()
        self.set_editor_mode(self._last_place_mode)
        self.statusBar().showMessage(self.tr("status.ready"))

    def tr(self, key: str, **kwargs) -> str:
        return self.loc.tr(key, **kwargs)

    def _init_default_layers(self):
        layer_id = str(uuid.uuid4())
        self.layers = [{"id": layer_id, "name": self.tr("layer.default_name", n=1), "visible": True}]
        self.active_layer_id = layer_id
        self.bg_visible = True
        self._expanded_layer_ids = {layer_id}

    def _save_style_defaults(self):
        self.settings.setValue("style/diameter", self.cur_diameter)
        self.settings.setValue("style/border_color", self.cur_border_color.name())
        self.settings.setValue("style/fill_color", self.cur_fill_color.name())
        self.settings.setValue("style/text_color", self.cur_text_color.name())
        self.settings.setValue("style/auto_num", self.auto_num_cb.isChecked())
        self.settings.setValue("style/pad", self.pad_spin.value())
        self.settings.setValue("ui/last_place_mode", self._last_place_mode)
        self.settings.setValue("ui/show_aware_cone", self.act_show_aware_cone.isChecked())

    def _update_window_title(self):
        try:
            dirty = "*" if not self.undo_stack.isClean() else ""
        except RuntimeError:
            return
        proj_name = Path(self.current_project_path).name if self.current_project_path else self.tr("window.untitled")
        bg_name = self.source_filename if self.source_filename else self.tr("window.no_bg")
        self.setWindowTitle(
            f"{proj_name}{dirty} — {self.tr('window.bg_prefix')}: {bg_name} — {self.tr('app.title')}"
        )

    def _update_undo_redo_texts(self):
        try:
            u_txt = self.undo_stack.undoText()
            r_txt = self.undo_stack.redoText()
        except RuntimeError:
            return
        u_label = f"{self.tr('act.undo')} {u_txt}".strip()
        r_label = f"{self.tr('act.redo')} {r_txt}".strip()
        self.act_undo.setText(u_label)
        self.act_redo.setText(r_label)
        u_sc = self.act_undo.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        r_sc = self.act_redo.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        self.act_undo.setToolTip(f"{u_label} ({u_sc})" if u_sc else u_label)
        self.act_redo.setToolTip(f"{r_label} ({r_sc})" if r_sc else r_label)

    # --- Přepínání jazyka a barevného motivu ---

    def change_language(self, lang_code: str):
        old_default_layer_names = {
            cat.get("layer.default_name", "").format(n=1)
            for cat in self.loc.catalogs.values()
        }
        self.loc.set_language(lang_code)

        if len(self.layers) == 1 and self.layers[0]["name"] in old_default_layer_names:
            self.layers[0]["name"] = self.tr("layer.default_name", n=1)

        self.retranslate_ui()
        self.statusBar().showMessage(self.tr("status.ready"))

    def change_theme(self, theme_id: str):
        self.current_theme = theme_id
        self.settings.setValue("ui/theme", theme_id)
        for tid, act in self.theme_actions.items():
            act.setChecked(tid == theme_id)
        self.apply_theme(theme_id)

    def apply_theme(self, theme_id: str):
        app = QApplication.instance()
        if app is None:
            return

        if theme_id == "system":
            try:
                app.styleHints().setColorScheme(Qt.ColorScheme.Unknown)
            except AttributeError:
                pass
            app.setPalette(app.style().standardPalette())
            self.view.setBackgroundBrush(QBrush(QColor("#2B2B2B")))
            self._update_imperial_troll_style()
            self.refresh_dimensions_table()
            return

        palette = QPalette()
        if theme_id == "light":
            try:
                app.styleHints().setColorScheme(Qt.ColorScheme.Light)
            except AttributeError:
                pass
            palette.setColor(QPalette.ColorRole.Window, QColor("#F0F0F0"))
            palette.setColor(QPalette.ColorRole.WindowText, QColor("#1E1E1E"))
            palette.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
            palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#F7F7F7"))
            palette.setColor(QPalette.ColorRole.Text, QColor("#1E1E1E"))
            palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#7A7A7A"))
            palette.setColor(QPalette.ColorRole.Button, QColor("#E1E1E1"))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#1E1E1E"))
            palette.setColor(QPalette.ColorRole.Highlight, QColor("#0078D7"))
            palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
            palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#9E9E9E"))
            palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#9E9E9E"))
            palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor("#9E9E9E"))
            self.view.setBackgroundBrush(QBrush(QColor("#D4D4D4")))
        elif theme_id == "dark_grey":
            try:
                app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
            except AttributeError:
                pass
            palette.setColor(QPalette.ColorRole.Window, QColor("#3C3F41"))
            palette.setColor(QPalette.ColorRole.WindowText, QColor("#E0E0E0"))
            palette.setColor(QPalette.ColorRole.Base, QColor("#45494A"))
            palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#3F4244"))
            palette.setColor(QPalette.ColorRole.Text, QColor("#E0E0E0"))
            palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#9A9DA0"))
            palette.setColor(QPalette.ColorRole.Button, QColor("#4C5052"))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#E0E0E0"))
            palette.setColor(QPalette.ColorRole.Highlight, QColor("#2F65CA"))
            palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
            palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#7C7F82"))
            palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#7C7F82"))
            palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor("#7C7F82"))
            self.view.setBackgroundBrush(QBrush(QColor("#313335")))

        app.setPalette(palette)
        self._update_imperial_troll_style()
        self.refresh_dimensions_table()

    def _update_imperial_troll_style(self):
        if not hasattr(self, "imperial_troll_label"):
            return
        app = QApplication.instance()
        pal = app.palette() if app is not None else self.palette()
        bg = pal.color(QPalette.ColorRole.Window)
        fg = pal.color(QPalette.ColorRole.WindowText)
        # Jemná, nenápadná šedá (82 % pozadí + 18 % text) čitelná až při pozorném pohledu na světlém i tmavém motivu
        r = int(round(bg.red() * 0.82 + fg.red() * 0.18))
        g = int(round(bg.green() * 0.82 + fg.green() * 0.18))
        b = int(round(bg.blue() * 0.82 + fg.blue() * 0.18))
        self.imperial_troll_label.setStyleSheet(
            f"color: rgb({r}, {g}, {b}); background: transparent; font-style: italic;"
        )

    def _center_imperial_troll_label(self):
        if not hasattr(self, "imperial_troll_label"):
            return
        sb = self.statusBar()
        self.imperial_troll_label.adjustSize()
        lw = self.imperial_troll_label.width()
        lh = self.imperial_troll_label.height()
        x = max(0, (sb.width() - lw) // 2)
        y = max(0, (sb.height() - lh) // 2)
        self.imperial_troll_label.move(x, y)

    def _set_imperial_troll_visible(self, visible: bool):
        if not hasattr(self, "imperial_troll_label"):
            return
        self.imperial_troll_label.setVisible(bool(visible))
        if visible:
            self._center_imperial_troll_label()
            self.imperial_troll_label.raise_()

    def eventFilter(self, obj, event):
        if obj is self.statusBar() and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._center_imperial_troll_label()
        return super().eventFilter(obj, event)

    def _set_action_tip_with_shortcut(self, action: QAction, text: str):
        sc = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        action.setToolTip(f"{text} ({sc})" if sc else text)

    def retranslate_ui(self):
        # Menu
        self.menu_file.setTitle(self.tr("menu.file"))
        self.menu_recent.setTitle(self.tr("menu.recent"))
        self.menu_edit.setTitle(self.tr("menu.edit"))
        self.menu_align.setTitle(self.tr("menu.align"))
        self.menu_view.setTitle(self.tr("menu.view"))
        self.menu_lang.setTitle(self.tr("menu.language"))
        self.menu_theme.setTitle(self.tr("menu.theme"))
        self.menu_bg.setTitle(self.tr("menu.background"))
        self.menu_layers.setTitle(self.tr("menu.layers"))
        self.menu_help.setTitle(self.tr("menu.help"))

        # Akce - Soubor
        self.act_new_proj.setText(self.tr("act.new_proj"))
        self._set_action_tip_with_shortcut(self.act_new_proj, self.tr("act.new_proj"))
        self.act_open.setText(self.tr("act.open"))
        self._set_action_tip_with_shortcut(self.act_open, self.tr("act.open"))
        self.act_paste_bg.setText(self.tr("act.paste_bg"))
        self.act_open_proj.setText(self.tr("act.open_proj"))
        self.act_save_proj.setText(self.tr("act.save_proj"))
        self._set_action_tip_with_shortcut(self.act_save_proj, self.tr("act.save_proj"))
        self.act_save_proj_as.setText(self.tr("act.save_proj_as"))
        self.act_export.setText(self.tr("act.export"))
        self._set_action_tip_with_shortcut(self.act_export, self.tr("act.export"))
        self.act_export_dims.setText(self.tr("act.export_dims"))
        self._set_action_tip_with_shortcut(self.act_export_dims, self.tr("act.export_dims"))
        self.act_copy_export.setText(self.tr("act.copy_export"))
        self.act_exit.setText(self.tr("act.exit"))

        # Akce - Úpravy
        self._update_undo_redo_texts()
        self.act_select_all.setText(self.tr("act.select_all"))
        self.act_duplicate.setText(self.tr("act.duplicate"))
        self.act_align_left.setText(self.tr("act.align_left"))
        self.act_align_left.setToolTip(self.tr("tip.align_left"))
        self.act_align_right.setText(self.tr("act.align_right"))
        self.act_align_right.setToolTip(self.tr("tip.align_right"))
        self.act_align_top.setText(self.tr("act.align_top"))
        self.act_align_top.setToolTip(self.tr("tip.align_top"))
        self.act_align_bottom.setText(self.tr("act.align_bottom"))
        self.act_align_bottom.setToolTip(self.tr("tip.align_bottom"))
        self.act_dist_h.setText(self.tr("act.dist_h"))
        self.act_dist_v.setText(self.tr("act.dist_v"))
        self.act_delete.setText(self.tr("act.delete"))

        # Režimy (pořadí na liště: C · V · B)
        self.act_mode_crop.setText(self.tr("act.mode_crop"))
        self.act_mode_crop.setToolTip(self.tr("tip.mode_crop"))
        self.act_mode_select.setText(self.tr("act.mode_select"))
        self.act_mode_select.setToolTip(self.tr("tip.mode_select"))
        self.act_mode_place.setText(self.tr("act.mode_place"))
        self.act_mode_place.setToolTip(self.tr("tip.mode_place"))
        self.act_mode_place_aware.setText(self.tr("act.mode_place_aware"))
        self.act_mode_place_aware.setToolTip(self.tr("tip.mode_place_aware"))

        # Zobrazení & lišta
        self.act_zoom_in.setText(self.tr("act.zoom_in"))
        self.act_zoom_out.setText(self.tr("act.zoom_out"))
        self.act_zoom_100.setText(self.tr("act.zoom_100"))
        self.act_fit.setText(self.tr("act.fit"))

        self.act_show_aware_cone.setText(self.tr("act.show_aware_cone"))
        self.act_show_aware_cone.setToolTip(self.tr("tip.show_aware_cone"))
        self.act_debug_detect.setText(self.tr("act.debug_detect"))
        self.act_debug_detect.setToolTip(self.tr("tip.debug_detect"))
        self.act_filter_boilerplate.setText(self.tr("act.filter_boilerplate"))

        self.toolbar.setWindowTitle(self.tr("tb.title"))
        self.act_tb_zout.setText(self.tr("tb.zoom_out"))
        self.act_tb_zout.setToolTip(
            f"{self.tr('act.zoom_out')} ({self.act_zoom_out.shortcut().toString(QKeySequence.SequenceFormat.NativeText)})"
        )
        self.act_tb_z100.setText(self.tr("tb.zoom_100"))
        self.act_tb_z100.setToolTip(
            f"{self.tr('act.zoom_100')} ({self.act_zoom_100.shortcut().toString(QKeySequence.SequenceFormat.NativeText)})"
        )
        self.act_tb_fit.setText(self.tr("tb.fit"))
        self.act_tb_fit.setToolTip(
            f"{self.tr('act.fit')} ({self.act_fit.shortcut().toString(QKeySequence.SequenceFormat.NativeText)})"
        )
        self.act_tb_zin.setText(self.tr("tb.zoom_in"))
        self.act_tb_zin.setToolTip(
            f"{self.tr('act.zoom_in')} ({self.act_zoom_in.shortcut().toString(QKeySequence.SequenceFormat.NativeText)})"
        )

        if self.bg_pixmap.isNull():
            self.bg_info_label.setText(f" {self.tr('tb.no_bg')} ")

        # Podklad & vrstvy
        self.act_replace_bg.setText(self.tr("act.replace_bg"))
        self.act_rot_cw.setText(self.tr("act.rot_cw"))
        self.act_rot_ccw.setText(self.tr("act.rot_ccw"))
        self.act_rot_180.setText(self.tr("act.rot_180"))
        self.act_crop_bg.setText(self.tr("act.crop_bg"))
        self.act_change_dpi.setText(self.tr("act.change_dpi"))

        self.act_new_layer.setText(self.tr("act.new_layer"))
        self.act_show_all_layers.setText(self.tr("act.show_all_layers"))
        self.act_hide_other_layers.setText(self.tr("act.hide_other_layers"))

        self.act_check_updates.setText(self.tr("act.check_updates"))
        self.act_repo_link.setText(self.tr("act.repo_link"))
        self.act_about.setText(self.tr("act.about"))

        # Pravý dock panel
        self.dock.setWindowTitle(self.tr("dock.title"))
        self.dock.toggleViewAction().setText(self.tr("dock.title"))
        self.grp_text.setTitle(self.tr("dock.grp_text").replace("&", "&&"))
        self.lbl_marker_text.setText(self.tr("dock.marker_text"))
        self.auto_num_cb.setText(self.tr("dock.auto_num"))
        self.lbl_next_num.setText(self.tr("dock.next_num"))
        self.lbl_pad.setText(self.tr("dock.pad"))
        self.pad_spin.setToolTip(self.tr("tip.pad"))

        self.grp_style.setTitle(self.tr("dock.grp_style").replace("&", "&&"))
        self.lbl_diameter.setText(self.tr("dock.diameter"))
        self.angle_label.setText(self.tr("dock.angle_label"))
        for ang, btn in self.angle_buttons.items():
            key = "compass.none" if ang is None else f"compass.{ang}"
            btn.setToolTip(self.tr(key))

        self.btn_border_color.setText(self.tr("dock.color_border"))
        self.btn_fill_color.setText(self.tr("dock.color_fill"))
        self.btn_text_color.setText(self.tr("dock.color_text"))

        self.grp_layers.setTitle(self.tr("dock.grp_layers").replace("&", "&&"))
        self.layer_tree.setToolTip(self.tr("tip.layer_tree"))
        self.btn_add_layer.setText(self.tr("dock.btn_add_layer"))
        self.btn_del_layer.setText(self.tr("dock.btn_del_layer"))
        self.btn_show_all.setText(self.tr("dock.btn_show_all"))

        self.dims_dock.setWindowTitle(self.tr("dock.dims_title"))
        self.dims_dock.toggleViewAction().setText(self.tr("act.dims_dock"))
        self.dims_dock.toggleViewAction().setToolTip(self.tr("tip.dims_dock"))
        self.dims_table.retranslate_ui(self.loc)

        for code, act in self.lang_actions.items():
            act.setChecked(code == self.loc.current_lang)

        for theme_id, act in self.theme_actions.items():
            act.setText(self.tr(f"theme.{theme_id}"))
            act.setChecked(theme_id == self.current_theme)

        self.sync_ui_from_selection()
        self.refresh_layer_tree()
        self.refresh_dimensions_table()
        self._rebuild_recent_menu()
        self._update_window_title()

    # --- Historie posledních souborů ---

    def _get_recent_files(self) -> list[str]:
        raw = self.settings.value("recent_files", [])
        if isinstance(raw, str):
            return [raw] if raw else []
        return [str(p) for p in raw if p]

    def _add_recent_file(self, path: str):
        norm = str(Path(path).resolve())
        files = [f for f in self._get_recent_files() if str(Path(f)) != norm]
        files.insert(0, norm)
        self.settings.setValue("recent_files", files[:MAX_RECENT_FILES])
        self._rebuild_recent_menu()

    def _clear_recent_files(self):
        self.settings.setValue("recent_files", [])
        self._rebuild_recent_menu()

    def _rebuild_recent_menu(self):
        self.menu_recent.clear()
        files = self._get_recent_files()
        if not files:
            empty_act = QAction(self.tr("recent.empty"), self)
            empty_act.setEnabled(False)
            self.menu_recent.addAction(empty_act)
            return

        for idx, fpath in enumerate(files, start=1):
            p = Path(fpath)
            act = QAction(f"{idx}. {p.name}  ({p.parent})", self)
            act.triggered.connect(lambda checked=False, fp=fpath: self.open_recent_path(fp))
            self.menu_recent.addAction(act)

        self.menu_recent.addSeparator()
        act_clear = QAction(self.tr("recent.clear"), self)
        act_clear.triggered.connect(self._clear_recent_files)
        self.menu_recent.addAction(act_clear)

    def open_recent_path(self, path: str):
        p = Path(path)
        if not p.exists():
            QMessageBox.warning(
                self, self.tr("err.open.title"), self.tr("msg.warn.recent_missing", path=path)
            )
            files = [f for f in self._get_recent_files() if f != path]
            self.settings.setValue("recent_files", files)
            self._rebuild_recent_menu()
            return
        if p.suffix.lower() == ".bproj":
            self.load_project_from_path(str(p))
        else:
            self.open_source_from_path(str(p))

    # --- Akce, menu a lišta ---

    def _build_actions(self):
        # Soubor
        self.act_new_proj = QAction(create_toolbar_icon("new"), "", self)
        self.act_new_proj.setShortcut(QKeySequence.StandardKey.New)
        self.act_new_proj.triggered.connect(self.new_project)

        self.act_open = QAction(create_toolbar_icon("open"), "", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self.open_source_file)

        self.act_paste_bg = QAction("", self)
        self.act_paste_bg.setShortcut(QKeySequence.StandardKey.Paste)
        self.act_paste_bg.triggered.connect(self.paste_background_from_clipboard)

        self.act_open_proj = QAction("", self)
        self.act_open_proj.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_open_proj.triggered.connect(self.load_project)

        self.act_save_proj = QAction(create_toolbar_icon("save"), "", self)
        self.act_save_proj.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save_proj.triggered.connect(lambda: self.save_project(save_as=False))

        self.act_save_proj_as = QAction("", self)
        self.act_save_proj_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_save_proj_as.triggered.connect(lambda: self.save_project(save_as=True))

        self.act_export = QAction(create_toolbar_icon("export"), "", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export.triggered.connect(self.export_document)

        self.act_export_dims = QAction(create_table_list_icon(), "", self)
        self.act_export_dims.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.act_export_dims.triggered.connect(self.export_dimensions_list)

        self.act_copy_export = QAction("", self)
        self.act_copy_export.setShortcut(QKeySequence("Ctrl+Shift+C"))
        self.act_copy_export.triggered.connect(self.copy_result_to_clipboard)

        self.act_exit = QAction("", self)
        self.act_exit.setShortcut(QKeySequence("Alt+F4"))
        self.act_exit.triggered.connect(self.close)

        # Úpravy
        self.act_undo = self.undo_stack.createUndoAction(self, "")
        self.act_undo.setIcon(create_toolbar_icon("undo"))
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)

        self.act_redo = self.undo_stack.createRedoAction(self, "")
        self.act_redo.setIcon(create_toolbar_icon("redo"))
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)

        self.act_select_all = QAction("", self)
        self.act_select_all.setShortcut(QKeySequence.StandardKey.SelectAll)
        self.act_select_all.triggered.connect(self.select_all_markers)

        self.act_duplicate = QAction("", self)
        self.act_duplicate.setShortcut(QKeySequence("Ctrl+Shift+D"))
        self.act_duplicate.triggered.connect(self.duplicate_selected_markers)

        # Tajný debug režim surových OCR boxů (Ctrl+D, záměrně mimo menu)
        self._shortcut_raw_ocr_debug = QShortcut(QKeySequence("Ctrl+D"), self)
        self._shortcut_raw_ocr_debug.activated.connect(self.toggle_raw_ocr_debug)

        # Zarovnání (PowerPoint styl)
        self.act_align_left = QAction(create_align_icon("left"), "", self)
        self.act_align_left.triggered.connect(lambda: self.align_selected_markers("left"))

        self.act_align_right = QAction(create_align_icon("right"), "", self)
        self.act_align_right.triggered.connect(lambda: self.align_selected_markers("right"))

        self.act_align_top = QAction(create_align_icon("top"), "", self)
        self.act_align_top.triggered.connect(lambda: self.align_selected_markers("top"))

        self.act_align_bottom = QAction(create_align_icon("bottom"), "", self)
        self.act_align_bottom.triggered.connect(lambda: self.align_selected_markers("bottom"))

        self.act_dist_h = QAction("", self)
        self.act_dist_h.triggered.connect(lambda: self.distribute_selected_markers("horizontal"))

        self.act_dist_v = QAction("", self)
        self.act_dist_v.triggered.connect(lambda: self.distribute_selected_markers("vertical"))

        self.act_delete = QAction("", self)
        self.act_delete.setShortcut(QKeySequence.StandardKey.Delete)
        self.act_delete.triggered.connect(self.delete_selected_markers)

        # Nástroje / režimy (C · V · B)
        self.mode_group = QActionGroup(self)
        self.act_mode_crop = QAction(create_mode_icon("crop"), "", self)
        self.act_mode_crop.setCheckable(True)
        self.act_mode_crop.triggered.connect(self.start_crop_mode)

        self.act_mode_select = QAction(create_mode_icon("select"), "", self)
        self.act_mode_select.setCheckable(True)
        self.act_mode_select.triggered.connect(lambda: self.set_editor_mode("select"))

        self.act_mode_place = QAction(create_mode_icon("place"), "", self)
        self.act_mode_place.setCheckable(True)
        self.act_mode_place.triggered.connect(lambda: self.set_editor_mode("place"))

        self.act_mode_place_aware = QAction(create_aware_balloon_icon(), "", self)
        self.act_mode_place_aware.setCheckable(True)
        self.act_mode_place_aware.triggered.connect(lambda: self.set_editor_mode("place_aware"))

        self.mode_group.addAction(self.act_mode_crop)
        self.mode_group.addAction(self.act_mode_select)
        self.mode_group.addAction(self.act_mode_place)
        self.mode_group.addAction(self.act_mode_place_aware)

        # Zobrazení
        self.act_zoom_in = QAction(create_zoom_icon("in"), "", self)
        self.act_zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self.act_zoom_in.triggered.connect(lambda: self.view.set_zoom(self.view.current_zoom() * 1.25))

        self.act_zoom_out = QAction(create_zoom_icon("out"), "", self)
        self.act_zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        self.act_zoom_out.triggered.connect(lambda: self.view.set_zoom(self.view.current_zoom() / 1.25))

        self.act_zoom_100 = QAction(create_zoom_icon("100"), "", self)
        self.act_zoom_100.setShortcut(QKeySequence("Ctrl+0"))
        self.act_zoom_100.triggered.connect(lambda: self.view.set_zoom(1.0))

        self.act_fit = QAction(create_zoom_icon("fit"), "", self)
        self.act_fit.setShortcut(QKeySequence("Ctrl+9"))
        self.act_fit.triggered.connect(self.fit_to_view)

        # Volby Aware & Debug detekce kót (pouze v menu Zobrazení)
        self.act_show_aware_cone = QAction("", self)
        self.act_show_aware_cone.setCheckable(True)
        self.act_show_aware_cone.setChecked(self.settings.value("ui/show_aware_cone", False, type=bool))
        self.act_show_aware_cone.toggled.connect(self.toggle_show_aware_cone)

        self.act_debug_detect = QAction(create_debug_detect_icon(), "", self)
        self.act_debug_detect.setCheckable(True)
        self.act_debug_detect.setChecked(False)
        self.act_debug_detect.toggled.connect(self.toggle_debug_detections)

        self.act_filter_boilerplate = QAction("", self)
        self.act_filter_boilerplate.setCheckable(True)
        self.act_filter_boilerplate.setChecked(True)
        self.act_filter_boilerplate.toggled.connect(lambda _: self.run_dimension_detection())

        # Podklad
        self.act_replace_bg = QAction("", self)
        self.act_replace_bg.triggered.connect(self.replace_background)

        self.act_rot_cw = QAction("", self)
        self.act_rot_cw.triggered.connect(lambda: self.rotate_background(90))

        self.act_rot_ccw = QAction("", self)
        self.act_rot_ccw.triggered.connect(lambda: self.rotate_background(270))

        self.act_rot_180 = QAction("", self)
        self.act_rot_180.triggered.connect(lambda: self.rotate_background(180))

        self.act_crop_bg = QAction("", self)
        self.act_crop_bg.triggered.connect(self.start_crop_mode)

        self.act_change_dpi = QAction("", self)
        self.act_change_dpi.triggered.connect(self.change_background_dpi)

        # Vrstvy
        self.act_new_layer = QAction("", self)
        self.act_new_layer.triggered.connect(self.add_layer)

        self.act_show_all_layers = QAction("", self)
        self.act_show_all_layers.triggered.connect(self.show_all_layers)

        self.act_hide_other_layers = QAction("", self)
        self.act_hide_other_layers.triggered.connect(self.hide_other_layers)

        # Nápověda
        self.act_check_updates = QAction("", self)
        self.act_check_updates.triggered.connect(self.check_for_updates)

        self.act_repo_link = QAction("", self)
        self.act_repo_link.triggered.connect(self.open_repository_url)

        self.act_about = QAction("", self)
        self.act_about.triggered.connect(self.show_about_dialog)

    def _build_menus(self):
        menubar = self.menuBar()

        self.menu_file = menubar.addMenu("")
        self.menu_file.addAction(self.act_new_proj)
        self.menu_file.addAction(self.act_open)
        self.menu_file.addAction(self.act_paste_bg)
        self.menu_file.addAction(self.act_open_proj)
        self.menu_recent = self.menu_file.addMenu("")
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_save_proj)
        self.menu_file.addAction(self.act_save_proj_as)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_export)
        self.menu_file.addAction(self.act_export_dims)
        self.menu_file.addAction(self.act_copy_export)
        self.menu_file.addSeparator()
        self.menu_file.addAction(self.act_exit)

        self.menu_edit = menubar.addMenu("")
        self.menu_edit.addAction(self.act_undo)
        self.menu_edit.addAction(self.act_redo)
        self.menu_edit.addSeparator()
        self.menu_edit.addAction(self.act_select_all)
        self.menu_edit.addAction(self.act_duplicate)

        self.menu_align = self.menu_edit.addMenu("")
        self.menu_align.addAction(self.act_align_left)
        self.menu_align.addAction(self.act_align_right)
        self.menu_align.addAction(self.act_align_top)
        self.menu_align.addAction(self.act_align_bottom)
        self.menu_align.addSeparator()
        self.menu_align.addAction(self.act_dist_h)
        self.menu_align.addAction(self.act_dist_v)

        self.menu_edit.addSeparator()
        self.menu_edit.addAction(self.act_delete)

        self.menu_view = menubar.addMenu("")
        self.menu_view.addAction(self.act_zoom_in)
        self.menu_view.addAction(self.act_zoom_out)
        self.menu_view.addAction(self.act_zoom_100)
        self.menu_view.addAction(self.act_fit)
        self.menu_view.addSeparator()
        self.menu_view.addAction(self.act_show_aware_cone)
        self.menu_view.addAction(self.act_debug_detect)
        self.menu_view.addAction(self.act_filter_boilerplate)
        self.menu_view.addSeparator()

        self.menu_lang = self.menu_view.addMenu("")
        self.lang_group = QActionGroup(self)
        self.lang_actions: dict[str, QAction] = {}
        for code, lang_name in self.loc.available_languages():
            act = QAction(lang_name, self)
            act.setCheckable(True)
            act.setChecked(code == self.loc.current_lang)
            act.triggered.connect(lambda checked=False, c=code: self.change_language(c))
            self.lang_group.addAction(act)
            self.menu_lang.addAction(act)
            self.lang_actions[code] = act

        self.menu_theme = self.menu_view.addMenu("")
        self.theme_group = QActionGroup(self)
        self.theme_actions: dict[str, QAction] = {}
        for theme_id in ("system", "light", "dark_grey"):
            act = QAction("", self)
            act.setCheckable(True)
            act.triggered.connect(lambda checked=False, t=theme_id: self.change_theme(t))
            self.theme_group.addAction(act)
            self.menu_theme.addAction(act)
            self.theme_actions[theme_id] = act

        self.menu_view.addSeparator()

        self.menu_bg = menubar.addMenu("")
        self.menu_bg.addAction(self.act_replace_bg)
        self.menu_bg.addSeparator()
        self.menu_bg.addAction(self.act_rot_cw)
        self.menu_bg.addAction(self.act_rot_ccw)
        self.menu_bg.addAction(self.act_rot_180)
        self.menu_bg.addSeparator()
        self.menu_bg.addAction(self.act_crop_bg)
        self.menu_bg.addAction(self.act_change_dpi)

        self.menu_layers = menubar.addMenu("")
        self.menu_layers.addAction(self.act_new_layer)
        self.menu_layers.addAction(self.act_show_all_layers)
        self.menu_layers.addAction(self.act_hide_other_layers)

        self.menu_help = menubar.addMenu("")
        self.menu_help.addAction(self.act_check_updates)
        self.menu_help.addAction(self.act_repo_link)
        self.menu_help.addSeparator()
        self.menu_help.addAction(self.act_about)

    def _build_toolbar(self):
        self.toolbar = QToolBar("", self)
        self.toolbar.setMovable(False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.addToolBar(self.toolbar)

        self.toolbar.addAction(self.act_new_proj)
        self.toolbar.addAction(self.act_open)
        self.toolbar.addAction(self.act_save_proj)
        self.toolbar.addAction(self.act_export)
        self.toolbar.addSeparator()

        self.toolbar.addAction(self.act_undo)
        self.toolbar.addAction(self.act_redo)
        self.toolbar.addSeparator()

        # Režimy seřazené podle klávesové řady C · V · B
        self.toolbar.addAction(self.act_mode_crop)
        self.toolbar.addAction(self.act_mode_select)
        self.toolbar.addAction(self.act_mode_place)
        self.toolbar.addAction(self.act_mode_place_aware)
        self.toolbar.addSeparator()

        for act in (self.act_align_left, self.act_align_right, self.act_align_top, self.act_align_bottom):
            self.toolbar.addAction(act)
        self.toolbar.addSeparator()

        self.act_tb_zout = QAction(create_zoom_icon("out"), "", self)
        self.act_tb_zout.triggered.connect(self.act_zoom_out.trigger)

        self.act_tb_z100 = QAction(create_zoom_icon("100"), "", self)
        self.act_tb_z100.triggered.connect(self.act_zoom_100.trigger)

        self.act_tb_fit = QAction(create_zoom_icon("fit"), "", self)
        self.act_tb_fit.triggered.connect(self.act_fit.trigger)

        self.act_tb_zin = QAction(create_zoom_icon("in"), "", self)
        self.act_tb_zin.triggered.connect(self.act_zoom_in.trigger)

        for act in (self.act_tb_zout, self.act_tb_z100, self.act_tb_fit, self.act_tb_zin):
            self.toolbar.addAction(act)

        self.toolbar.addSeparator()

        self.detect_status_label = QLabel("")
        self.detect_status_label.setVisible(False)
        self.detect_progress = QProgressBar()
        self.detect_progress.setRange(0, 100)
        self.detect_progress.setValue(0)
        self.detect_progress.setFixedWidth(120)
        self.detect_progress.setFixedHeight(14)
        self.detect_progress.setFormat("%p %")
        self.detect_progress.setVisible(False)
        self.bg_info_label = QLabel("")
        self.zoom_label = QLabel(" 100 % ")
        self.statusBar().addPermanentWidget(self.detect_status_label)
        self.statusBar().addPermanentWidget(self.detect_progress)
        self.statusBar().addPermanentWidget(self.bg_info_label)
        self.statusBar().addPermanentWidget(self.zoom_label)

        # Nenápadný easter egg uprostřed stavového řádku pro imperiální (palcové) výkresy
        self.imperial_troll_label = QLabel("Boooo! Go metric!", self.statusBar())
        self.imperial_troll_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.imperial_troll_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.imperial_troll_label.setVisible(False)
        self.statusBar().installEventFilter(self)
        self._update_imperial_troll_style()

    def _build_right_dock(self):
        self.dock = QDockWidget("", self)
        self.dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.dock.setFixedWidth(325)
        self.menu_view.addAction(self.dock.toggleViewAction())

        container = QWidget()
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(10)

        # --- Skupina: Text a číslování ---
        self.grp_text = QGroupBox()
        form_text = QFormLayout(self.grp_text)

        self.lbl_marker_text = QLabel()
        self.text_edit = QLineEdit("01")
        form_text.addRow(self.lbl_marker_text, self.text_edit)

        self.auto_num_cb = QCheckBox()
        self.auto_num_cb.setChecked(True)
        form_text.addRow(self.auto_num_cb)

        self.lbl_next_num = QLabel()
        self.next_num_spin = QSpinBox()
        self.next_num_spin.setRange(0, 999999)
        self.next_num_spin.setValue(1)
        form_text.addRow(self.lbl_next_num, self.next_num_spin)

        self.lbl_pad = QLabel()
        self.pad_spin = QSpinBox()
        self.pad_spin.setRange(1, 8)
        self.pad_spin.setValue(2)
        form_text.addRow(self.lbl_pad, self.pad_spin)

        main_layout.addWidget(self.grp_text)

        # --- Skupina: Geometrie a vzhled ---
        self.grp_style = QGroupBox()
        style_layout = QVBoxLayout(self.grp_style)

        size_row = QHBoxLayout()
        self.lbl_diameter = QLabel()
        size_row.addWidget(self.lbl_diameter)

        self.diameter_slider = QSlider(Qt.Orientation.Horizontal)
        self.diameter_slider.setRange(14, 250)
        self.diameter_slider.setValue(self.cur_diameter)
        size_row.addWidget(self.diameter_slider, stretch=1)

        self.diameter_spin = QSpinBox()
        self.diameter_spin.setRange(14, 400)
        self.diameter_spin.setValue(self.cur_diameter)
        self.diameter_spin.setSuffix(" px")
        self.diameter_spin.setFixedWidth(74)
        size_row.addWidget(self.diameter_spin)
        style_layout.addLayout(size_row)

        self.angle_label = QLabel()
        style_layout.addWidget(self.angle_label)

        compass = QGridLayout()
        compass.setSpacing(6)
        self.angle_buttons: dict[int | None, QPushButton] = {}
        compass_spec: list[tuple[int, int, int | None]] = [
            (0, 0, 225),
            (0, 1, 270),
            (0, 2, 315),
            (1, 0, 180),
            (1, 1, None),
            (1, 2, 0),
            (2, 0, 135),
            (2, 1, 90),
            (2, 2, 45),
        ]
        for r, c, ang in compass_spec:
            btn = QPushButton()
            btn.setCheckable(True)
            btn.setChecked(ang == self.cur_angle)
            btn.setFixedSize(46, 46)
            btn.setIconSize(QSize(32, 32))
            btn.clicked.connect(lambda checked, a=ang: self.on_angle_selected(a))
            compass.addWidget(btn, r, c)
            self.angle_buttons[ang] = btn

        compass_row = QHBoxLayout()
        compass_row.addStretch()
        compass_row.addLayout(compass)
        compass_row.addStretch()
        style_layout.addLayout(compass_row)

        colors_row = QHBoxLayout()
        self.btn_border_color = QPushButton()
        self.btn_fill_color = QPushButton()
        self.btn_text_color = QPushButton()
        colors_row.addWidget(self.btn_border_color)
        colors_row.addWidget(self.btn_fill_color)
        colors_row.addWidget(self.btn_text_color)
        style_layout.addLayout(colors_row)
        self._update_color_buttons()

        main_layout.addWidget(self.grp_style)

        # --- Skupina: Vrstvy a seznam značek ---
        self.grp_layers = QGroupBox()
        layers_layout = QVBoxLayout(self.grp_layers)

        self.layer_tree = LayerTreeWidget()
        layers_layout.addWidget(self.layer_tree)

        layer_btns = QHBoxLayout()
        self.btn_add_layer = QPushButton()
        self.btn_del_layer = QPushButton()
        self.btn_show_all = QPushButton()
        layer_btns.addWidget(self.btn_add_layer)
        layer_btns.addWidget(self.btn_del_layer)
        layer_btns.addWidget(self.btn_show_all)
        layers_layout.addLayout(layer_btns)

        main_layout.addWidget(self.grp_layers, stretch=1)

        self.dock.setWidget(container)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)

    def _build_dimensions_dock(self):
        self.dims_dock = QDockWidget("", self)
        self.dims_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self.dims_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.dims_table = DimensionsTableWidget(self.dims_dock)
        self.dims_dock.setWidget(self.dims_table)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dims_dock)
        self.resizeDocks([self.dims_dock], [360], Qt.Orientation.Horizontal)

        toggle_act = self.dims_dock.toggleViewAction()
        toggle_act.setIcon(create_table_list_icon())
        self.menu_view.addAction(toggle_act)
        self.toolbar.addAction(toggle_act)

    def on_shortcodes_panel_toggled(self, opened: bool, target_w: int):
        self._dims_dock_target_w = max(260, int(target_w))
        self.resizeDocks([self.dims_dock], [self._dims_dock_target_w], Qt.Orientation.Horizontal)
        QTimer.singleShot(
            0,
            lambda: self.resizeDocks(
                [self.dims_dock], [self._dims_dock_target_w], Qt.Orientation.Horizontal
            ),
        )

    def _connect_signals(self):
        self.undo_stack.cleanChanged.connect(self._update_window_title)
        self.undo_stack.undoTextChanged.connect(self._update_undo_redo_texts)
        self.undo_stack.redoTextChanged.connect(self._update_undo_redo_texts)

        self.view.zoomChanged.connect(lambda z: self.zoom_label.setText(f" {int(round(z * 100))} % "))
        self.view.diameterWheelRequested.connect(self.on_diameter_wheel)
        self.view.placeClicked.connect(self.on_canvas_place_clicked)
        self.view.hoverMoved.connect(self.on_canvas_hover_moved)
        self.view.hoverLeft.connect(self.on_canvas_hover_left)
        self.view.itemsMoved.connect(self.on_items_moved)
        self.view.switchToSelectRequested.connect(lambda: self.set_editor_mode("select"))
        self.view.cropConfirmed.connect(self.commit_crop)
        self.view.cropCancelled.connect(self.cancel_crop_mode)
        self.scene.selectionChanged.connect(self.on_scene_selection_changed)

        self.text_edit.textEdited.connect(self.on_text_edited)
        self.auto_num_cb.toggled.connect(self.on_auto_num_changed)
        self.next_num_spin.valueChanged.connect(self.on_auto_num_changed)
        self.pad_spin.valueChanged.connect(self.on_auto_num_changed)

        self.diameter_spin.valueChanged.connect(self.on_diameter_spin_changed)
        self.diameter_slider.valueChanged.connect(self.on_diameter_slider_changed)
        self.diameter_slider.sliderReleased.connect(self.on_diameter_slider_released)

        self.btn_border_color.clicked.connect(lambda: self.pick_color("border"))
        self.btn_fill_color.clicked.connect(lambda: self.pick_color("fill"))
        self.btn_text_color.clicked.connect(lambda: self.pick_color("text"))

        self.layer_tree.itemChanged.connect(self.on_tree_item_changed)
        self.layer_tree.itemClicked.connect(self.on_tree_item_clicked)
        self.layer_tree.itemDoubleClicked.connect(self.on_tree_item_double_clicked)
        self.layer_tree.itemSelectionChanged.connect(self.on_tree_selection_changed)
        self.layer_tree.itemExpanded.connect(self.on_tree_item_expanded)
        self.layer_tree.itemCollapsed.connect(self.on_tree_item_collapsed)
        self.layer_tree.markersDroppedToLayer.connect(self.move_markers_to_layer)

        self.btn_add_layer.clicked.connect(self.add_layer)
        self.btn_del_layer.clicked.connect(self.delete_active_layer)
        self.btn_show_all.clicked.connect(self.show_all_layers)

        self.dims_table.markersSelected.connect(self.on_dims_table_selection_changed)
        self.dims_table.markerFieldEdited.connect(self.on_dims_table_field_edited)
        self.dims_table.markerSpecEdited.connect(self.on_dims_table_spec_edited)
        self.dims_table.deleteRequested.connect(self.on_dims_table_delete_requested)
        self.dims_table.exportRequested.connect(self.export_dimensions_list)
        self.dims_table.shortcodesToggled.connect(self.on_shortcodes_panel_toggled)

    # --- Asynchronní detekce kót a debug vrstva ---

    def toggle_debug_detections(self, enabled: bool):
        self.debug_overlay.setVisible(enabled)
        if not enabled or self.bg_pixmap.isNull():
            return
        if self._active_workers:
            self.statusBar().showMessage(self.tr("status.detect_running"))
            return
        if not self.debug_overlay.detections():
            self.run_dimension_detection()
        elif self.pdf_bytes is None and not is_raster_ocr_available():
            self.statusBar().showMessage(self.tr("status.detect_no_ocr"))
        else:
            self.statusBar().showMessage(
                self.tr(
                    "status.detect_done",
                    mode=self._last_detect_mode or "vector PDF",
                    count=len(self.debug_overlay.detections()),
                )
            )

    def _run_with_progress(
        self,
        title_text: str,
        task_fn,
        on_success,
        error_title_key: str,
        error_msg_key: str,
    ):
        if self._busy_worker is not None and self._busy_worker.isRunning():
            return

        dlg = BusyProgressDialog(title_text, parent=self)
        worker = BackgroundTaskWorker(task_fn, parent=self)
        self._busy_dialog = dlg
        self._busy_worker = worker

        def _on_stage(stage_key: str, start_pct: float, ceiling_pct: float, est_s: float):
            if self._busy_dialog is dlg:
                dlg.set_stage(self.tr(stage_key), start_pct, ceiling_pct, est_s)

        def _finish_ui():
            if self._busy_dialog is dlg:
                dlg.finish_and_close()
                self._busy_dialog = None
            if self._busy_worker is worker:
                self._busy_worker = None

        def _on_ok(result):
            _finish_ui()
            on_success(result)

        def _on_err(err_msg: str):
            _finish_ui()
            QMessageBox.critical(self, self.tr(error_title_key), self.tr(error_msg_key, err=err_msg))

        worker.stageChanged.connect(_on_stage)
        worker.succeeded.connect(_on_ok)
        worker.failed.connect(_on_err)
        worker.finished.connect(worker.deleteLater)

        dlg.show()
        worker.start()

    def _tick_detect_progress(self):
        elapsed = max(0.0, time.monotonic() - self._detect_t0)
        frac = 1.0 - math.exp(-2.0 * elapsed / max(0.25, self._detect_est_s))
        self.detect_progress.setValue(min(98, max(5, int(round(98.0 * frac)))))

    def _hide_detect_progress(self):
        self._detect_timer.stop()
        self.detect_status_label.setVisible(False)
        self.detect_progress.setVisible(False)

    def run_dimension_detection(self, precomputed_rgb: tuple[bytes, int, int, int] | None = None):
        self._detect_generation += 1
        gen = self._detect_generation
        self._ocr_ready = False
        self._clear_aware_preview()
        self._sync_ghost()
        self.debug_overlay.set_detections([])
        self.raw_ocr_overlay.set_boxes([])
        self._hide_detect_progress()

        if self.bg_pixmap.isNull():
            return

        if self.pdf_bytes is None and not is_raster_ocr_available():
            self._last_detect_mode = "raster OCR"
            if self.act_debug_detect.isChecked():
                self.statusBar().showMessage(self.tr("status.detect_no_ocr"))
            return

        if precomputed_rgb is not None:
            rgb_bytes, img_w, img_h, bpl = precomputed_rgb
        else:
            qimg = self.bg_pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
            img_w, img_h, bpl = qimg.width(), qimg.height(), qimg.bytesPerLine()
            rgb_bytes = bytes(qimg.constBits())

        mpix = (img_w * img_h) / 1_000_000.0
        self._detect_est_s = max(0.8, mpix * (0.12 if self.pdf_bytes is not None else 0.30))
        self._detect_t0 = time.monotonic()
        self.detect_status_label.setText(f" {self.tr('status.detect_running')} ")
        self.detect_status_label.setVisible(True)
        self.detect_progress.setValue(5)
        self.detect_progress.setVisible(True)
        self._detect_timer.start()

        use_filter = self.act_filter_boilerplate.isChecked()
        worker = DetectionWorker(
            generation_id=gen,
            pdf_bytes=self.pdf_bytes,
            page_index=self.pdf_page_index,
            dpi=self.bg_dpi,
            rotation=self.pdf_rotation,
            crop_norm=self.pdf_crop_norm,
            rgb_bytes=rgb_bytes,
            img_w=img_w,
            img_h=img_h,
            bytes_per_line=bpl,
            filter_border=use_filter,
            filter_titleblock=use_filter,
            parent=self,
        )
        self._detect_worker = worker
        self._active_workers.append(worker)
        worker.finishedDetection.connect(self._on_detection_finished)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        worker.start()

    def _cleanup_worker(self, worker: DetectionWorker):
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        worker.deleteLater()

    def toggle_raw_ocr_debug(self):
        visible = not self.raw_ocr_overlay.isVisible()
        self.raw_ocr_overlay.setVisible(visible)
        if visible:
            self.statusBar().showMessage(
                f"Raw OCR debug: ON ({self.raw_ocr_overlay.box_count()} raw boxes)"
            )
        else:
            self.statusBar().showMessage("Raw OCR debug: OFF")

    def _on_detection_finished(
        self,
        generation_id: int,
        detections: list[DetectedDimension],
        mode_label: str,
        imperial_prob: float = 0.0,
        raw_ocr_boxes: list | None = None,
    ):
        if generation_id != self._detect_generation:
            return
        self._hide_detect_progress()
        self._ocr_ready = True
        self._clear_status_flash()
        self._set_imperial_troll_visible(imperial_prob > 0.80)
        self._last_detect_mode = mode_label
        self.debug_overlay.set_detections(detections)
        self.raw_ocr_overlay.set_boxes(raw_ocr_boxes or [])
        self._sync_ghost()
        if self.raw_ocr_overlay.isVisible():
            self.statusBar().showMessage(
                f"Raw OCR debug: ON ({self.raw_ocr_overlay.box_count()} raw boxes)"
            )
        elif self.act_debug_detect.isChecked():
            self.statusBar().showMessage(
                self.tr("status.detect_done", mode=mode_label, count=len(detections))
            )
        elif self.view.mode == "place_aware":
            self.statusBar().showMessage(self.tr("status.mode_place_aware"))
        if (
            self.view.mode == "place_aware"
            and self.view.underMouse()
            and self.view.last_hover_scene_pos is not None
        ):
            self._refresh_aware_preview(self.view.last_hover_scene_pos)

    # --- Aware Ballooning (90° kužel tečen šipky + zvýraznění inkoustu) ---

    def toggle_show_aware_cone(self, enabled: bool):
        self.settings.setValue("ui/show_aware_cone", enabled)
        self.aware_overlay.set_show_cone(enabled)

    def activate_or_toggle_place_mode(self):
        """Klávesa B: z jiného režimu aktivuje naposledy použitý režim vkládání;
        při opakovaném stisku přepíná mezi ručním a chytrým (Aware) vkládáním."""
        if self.view.mode == "place":
            self.set_editor_mode("place_aware")
        elif self.view.mode == "place_aware":
            self.set_editor_mode("place")
        else:
            self.set_editor_mode(self._last_place_mode)

    def _clear_aware_preview(self):
        was_matched = self._aware_matched is not None
        self._aware_matched = None
        self.view.snapped_place_pos = None
        self.aware_overlay.clear_live_state()
        if was_matched and self.view.mode == "place_aware":
            self.statusBar().showMessage(self.tr("status.mode_place_aware"))

    def _is_aware_blocked(self) -> bool:
        return self.view.mode == "place_aware" and not self._ocr_ready

    def _apply_status_flash_style(self, active: bool):
        sb = self.statusBar()
        if active:
            sb.setStyleSheet(
                "QStatusBar { background-color: #C62828; color: #FFFFFF; font-weight: bold; }"
                "QStatusBar QLabel { color: #FFFFFF; background: transparent; }"
            )
        else:
            sb.setStyleSheet("")
        self._update_imperial_troll_style()

    def _clear_status_flash(self):
        self._status_flash_timer.stop()
        self._status_flash_step = 0
        self._apply_status_flash_style(False)

    def _advance_status_flash(self):
        # 2 krátké červené pulsy a návrat do normálního vzhledu
        self._status_flash_step += 1
        if self._status_flash_step == 1:
            self._apply_status_flash_style(False)
            self._status_flash_timer.start(110)
        elif self._status_flash_step == 2:
            self._apply_status_flash_style(True)
            self._status_flash_timer.start(260)
        else:
            self._clear_status_flash()

    def _flash_status_bar_warning(self):
        if self.bg_pixmap.isNull():
            msg = self.tr("status.aware_need_drawing")
        elif self.pdf_bytes is None and not is_raster_ocr_available():
            msg = self.tr("status.detect_no_ocr")
        else:
            msg = self.tr("status.aware_wait_ocr")
        self.statusBar().showMessage(msg, 2800)
        self._status_flash_timer.stop()
        self._status_flash_step = 0
        self._apply_status_flash_style(True)
        self._status_flash_timer.start(220)

    def _refresh_aware_preview(self, scene_pos: QPointF):
        if self.view.mode != "place_aware" or self.bg_pixmap.isNull() or not self._ocr_ready:
            self._clear_aware_preview()
            return

        prev_matched = self._aware_matched
        dets = self.debug_overlay.detections()
        matched, snap_pt = find_aware_detection(
            scene_pos.x(),
            scene_pos.y(),
            self.cur_angle,
            self.cur_diameter,
            dets,
        )
        self._aware_matched = matched
        if snap_pt is not None:
            qsnap = QPointF(snap_pt[0], snap_pt[1])
            self.view.snapped_place_pos = qsnap
            self.view.ghost_item.setPos(qsnap)
        else:
            self.view.snapped_place_pos = None
            self.view.ghost_item.setPos(scene_pos)

        self.aware_overlay.set_live_state(
            True,
            tip_pos=scene_pos,
            angle_deg=self.cur_angle,
            diameter=self.cur_diameter,
            matched=matched,
            snapped_pos=snap_pt,
        )

        if matched is not None:
            spec_str = compose_specification(
                matched.kind, matched.nominal, matched.tol_upper, matched.tol_lower
            )
            self.statusBar().showMessage(
                self.tr(
                    "status.aware_target",
                    kind=matched.kind,
                    spec=spec_str or matched.raw_text,
                    conf=int(round(matched.confidence * 100.0)),
                    source=matched.source,
                )
            )
        elif prev_matched is not None:
            self.statusBar().showMessage(self.tr("status.mode_place_aware"))

    def on_canvas_hover_moved(self, scene_pos: QPointF):
        if self.debug_overlay.isVisible():
            hovered = self.debug_overlay.hit_test(scene_pos)
            self.debug_overlay.set_hovered_uid(hovered.uid if hovered is not None else None)

        if self.view.mode == "place_aware":
            self._refresh_aware_preview(scene_pos)
        else:
            self._clear_aware_preview()

    def on_canvas_hover_left(self):
        self.debug_overlay.set_hovered_uid(None)
        self._clear_aware_preview()

    # --- Přepínání režimů ---

    def set_editor_mode(self, mode: str):
        if mode == "place":
            self._last_place_mode = "place"
            self.settings.setValue("ui/last_place_mode", "place")
            self._clear_status_flash()
            self._clear_aware_preview()
            self.act_mode_place.setChecked(True)
            self.view.set_mode("place")
            self._sync_ghost()
            if self.view.last_hover_scene_pos is not None and self.view.ghost_item.isVisible():
                self.view.ghost_item.setPos(self.view.last_hover_scene_pos)
            self.statusBar().showMessage(self.tr("status.mode_place"))
        elif mode == "place_aware":
            self._last_place_mode = "place_aware"
            self.settings.setValue("ui/last_place_mode", "place_aware")
            self.act_mode_place_aware.setChecked(True)
            self.view.set_mode("place_aware")
            self._sync_ghost()
            if not self.bg_pixmap.isNull() and not self._ocr_ready and not self._active_workers:
                self.run_dimension_detection()
            self.statusBar().showMessage(
                self.tr("status.mode_place_aware")
                if self._ocr_ready
                else (self.tr("status.aware_need_drawing") if self.bg_pixmap.isNull() else self.tr("status.aware_wait_ocr"))
            )
            if self.view.underMouse() and self.view.last_hover_scene_pos is not None:
                self._refresh_aware_preview(self.view.last_hover_scene_pos)
        elif mode == "select":
            self._clear_status_flash()
            self._clear_aware_preview()
            self.act_mode_select.setChecked(True)
            self.view.set_mode("select")
            self.statusBar().showMessage(self.tr("status.mode_select"))
        elif mode == "crop":
            self._clear_status_flash()
            self._clear_aware_preview()
            self.act_mode_crop.setChecked(True)
            self.view.set_mode("crop")
            self.statusBar().showMessage(self.tr("status.mode_crop"))

    def start_crop_mode(self):
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("act.crop_bg"), self.tr("msg.warn.no_bg_crop"))
            fallback = self.view.mode if self.view.mode in ("place", "place_aware", "select") else self._last_place_mode
            self.set_editor_mode(fallback)
            return
        if self.view.mode != "crop":
            self._mode_before_crop = self.view.mode
        self.set_editor_mode("crop")

    def cancel_crop_mode(self):
        self.set_editor_mode(self._mode_before_crop)
        self.statusBar().showMessage(self.tr("status.crop_cancelled"))

    # --- Pomocné metody pro barvy, ikony, výběr a formátování ---

    def _update_color_buttons(self):
        for btn, color in [
            (self.btn_border_color, self.cur_border_color),
            (self.btn_fill_color, self.cur_fill_color),
            (self.btn_text_color, self.cur_text_color),
        ]:
            lum = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
            fg = "#000000" if lum > 140 else "#FFFFFF"
            btn.setStyleSheet(
                f"background-color: {color.name()}; color: {fg}; font-weight: bold; padding: 4px;"
            )

    def _update_direction_icons(self):
        for ang, btn in self.angle_buttons.items():
            btn.setIcon(create_direction_icon(ang, self.cur_border_color, self.cur_fill_color))

    def _format_auto_number(self, val: int) -> str:
        return str(val).zfill(self.pad_spin.value())

    def _sync_ghost(self):
        ghost_txt = self.text_edit.text()
        if not ghost_txt and self.auto_num_cb.isChecked():
            ghost_txt = self._format_auto_number(self.next_num_spin.value())
        self.view.ghost_item.sync_props(
            ghost_txt,
            self.cur_diameter,
            self.cur_angle,
            self.cur_border_color,
            self.cur_fill_color,
            self.cur_text_color,
            disabled_gray=self._is_aware_blocked(),
        )

    def _selected_markers(self) -> list[MarkerItem]:
        return [i for i in self.scene.selectedItems() if isinstance(i, MarkerItem)]

    def _all_markers(self) -> list[MarkerItem]:
        return [i for i in self.scene.items() if isinstance(i, MarkerItem)]

    def _set_diameter_controls(self, val: int):
        self._updating_ui = True
        self.diameter_spin.setValue(val)
        self.diameter_slider.setValue(min(val, self.diameter_slider.maximum()))
        self._updating_ui = False

    # --- Reakce na ovládací prvky a hromadné úpravy ---

    def on_auto_num_changed(self):
        if self._updating_ui:
            return
        if self.auto_num_cb.isChecked():
            self._updating_ui = True
            self.text_edit.setPlaceholderText("")
            self.text_edit.setText(self._format_auto_number(self.next_num_spin.value()))
            self._updating_ui = False
        self._save_style_defaults()
        self._sync_ghost()

    def on_text_edited(self, new_text: str):
        if self._updating_ui:
            return
        self.text_edit.setPlaceholderText("")
        self._sync_ghost()
        selected = self._selected_markers()
        if selected:
            changes = []
            for item in selected:
                old_s = item.get_state()
                new_s = copy.deepcopy(old_s)
                new_s["text"] = new_text
                if old_s != new_s:
                    changes.append((item, old_s, new_s))
            if changes:
                self.undo_stack.push(EditMarkersCommand(self, changes))

    def _apply_diameter_to_selection(self, val: int):
        selected = self._selected_markers()
        if selected:
            changes = []
            for item in selected:
                old_s = item.get_state()
                new_s = copy.deepcopy(old_s)
                new_s["diameter"] = float(val)
                if old_s != new_s:
                    changes.append((item, old_s, new_s))
            if changes:
                self.undo_stack.push(EditMarkersCommand(self, changes))

    def on_diameter_spin_changed(self, val: int):
        if self._updating_ui:
            return
        self.cur_diameter = val
        self._updating_ui = True
        self.diameter_slider.setValue(min(val, self.diameter_slider.maximum()))
        self._updating_ui = False
        self._save_style_defaults()
        self._sync_ghost()
        self._apply_diameter_to_selection(val)

    def on_diameter_slider_changed(self, val: int):
        if self._updating_ui:
            return
        self.cur_diameter = val
        self._updating_ui = True
        self.diameter_spin.setValue(val)
        self._updating_ui = False
        self._save_style_defaults()
        self._sync_ghost()

        selected = self._selected_markers()
        if not selected:
            return

        if self.diameter_slider.isSliderDown():
            if self._slider_start_states is None:
                self._slider_start_states = [(item, item.get_state()) for item in selected]
            for item in selected:
                item.diameter = float(val)
                item._rebuild_geometry()
                item.update()
        else:
            self._apply_diameter_to_selection(val)

    def on_diameter_slider_released(self):
        if self._slider_start_states is None:
            return
        changes = []
        for item, old_s in self._slider_start_states:
            new_s = item.get_state()
            if old_s != new_s:
                changes.append((item, old_s, new_s))
        self._slider_start_states = None
        if changes:
            self.undo_stack.push(EditMarkersCommand(self, changes))

    def on_diameter_wheel(self, direction: int):
        selected = self._selected_markers()
        if selected:
            changes = []
            for item in selected:
                old_s = item.get_state()
                new_s = copy.deepcopy(old_s)
                new_s["diameter"] = float(step_diameter_preset(old_s["diameter"], direction))
                if old_s != new_s:
                    changes.append((item, old_s, new_s))
            if changes:
                self.undo_stack.push(EditMarkersCommand(self, changes, merge_id=1002))
            return

        new_val = step_diameter_preset(self.cur_diameter, direction)
        if new_val == self.cur_diameter:
            return
        self.cur_diameter = new_val
        self._set_diameter_controls(new_val)
        self._save_style_defaults()
        self._sync_ghost()

        if self.view.is_place_mode() and self.view.underMouse():
            vp_pos = self.view.viewport().mapFromGlobal(QCursor.pos())
            scene_pt = self.view.mapToScene(vp_pos)
            self.view.last_hover_scene_pos = scene_pt
            self.view.ghost_item.setPos(scene_pt)
            self.view.ghost_item.setVisible(True)
            if self.view.mode == "place_aware":
                self._refresh_aware_preview(scene_pt)

    def on_angle_selected(self, angle: int | None):
        self.cur_angle = None if angle is None else (angle % 360)
        for ang, btn in self.angle_buttons.items():
            btn.setChecked(ang == self.cur_angle)
        self._sync_ghost()

        if (
            self.view.mode == "place_aware"
            and self.view.underMouse()
            and self.view.last_hover_scene_pos is not None
        ):
            self._refresh_aware_preview(self.view.last_hover_scene_pos)

        if self._updating_ui:
            return
        selected = self._selected_markers()
        if selected:
            changes = []
            for item in selected:
                old_s = item.get_state()
                new_s = copy.deepcopy(old_s)
                new_s["angle"] = self.cur_angle
                if old_s != new_s:
                    changes.append((item, old_s, new_s))
            if changes:
                self.undo_stack.push(EditMarkersCommand(self, changes))

    def pick_color(self, target: str):
        initial = {
            "border": self.cur_border_color,
            "fill": self.cur_fill_color,
            "text": self.cur_text_color,
        }[target]
        color = QColorDialog.getColor(initial, self, self.tr("dlg.color.title"))
        if not color.isValid():
            return

        key = {"border": "border_color", "fill": "fill_color", "text": "text_color"}[target]
        if target == "border":
            self.cur_border_color = color
        elif target == "fill":
            self.cur_fill_color = color
        else:
            self.cur_text_color = color

        self._update_color_buttons()
        if target in ("border", "fill"):
            self._update_direction_icons()
        self._save_style_defaults()
        self._sync_ghost()

        selected = self._selected_markers()
        if selected:
            changes = []
            for item in selected:
                old_s = item.get_state()
                new_s = copy.deepcopy(old_s)
                new_s[key] = color.name()
                if old_s != new_s:
                    changes.append((item, old_s, new_s))
            if changes:
                self.undo_stack.push(EditMarkersCommand(self, changes))

    def on_scene_selection_changed(self):
        self.sync_ui_from_selection()
        self.sync_tree_selection_from_scene()
        self.update_selected_aware_links()
        if not self._updating_dims_table:
            self.dims_table.sync_selection(set(self._selected_markers()))

    def refresh_dimensions_table(self):
        if not hasattr(self, "dims_table"):
            return
        self.dims_table.refresh_rows(self._all_markers(), set(self._selected_markers()))

    def update_selected_aware_links(self):
        if not hasattr(self, "aware_overlay"):
            return
        links: list[tuple[QPointF, tuple[float, float, float, float], str]] = []
        for m in self._selected_markers():
            if m.dim_rect is not None:
                lbl = f"#{m.text} {m.dim_nominal}".strip() if m.dim_nominal else f"#{m.text}"
                links.append((QPointF(m.pos()), m.dim_rect, lbl))
        self.aware_overlay.set_selected_links(links)

    def on_dims_table_selection_changed(self, markers: list[MarkerItem]):
        if self._updating_dims_table:
            return
        self._updating_dims_table = True
        try:
            if not markers:
                self.scene.clearSelection()
                self.update_selected_aware_links()
                return
            self.set_editor_mode("select")
            self.scene.clearSelection()
            for m in markers:
                if not m.isVisible():
                    self.ensure_layer_visible(m.layer_id)
                m.setSelected(True)
            if len(markers) == 1:
                self.view.centerOn(markers[0])
            self.update_selected_aware_links()
        finally:
            self._updating_dims_table = False

    def on_dims_table_spec_edited(self, marker: MarkerItem, raw_text: str):
        old_s = marker.get_state()
        new_s = copy.deepcopy(old_s)
        cleaned = raw_text.strip()

        if not cleaned:
            new_s["dim_spec"] = ""
            new_s["dim_spec_custom"] = False
            new_s["dim_nominal"] = ""
            new_s["dim_tol_upper"] = ""
            new_s["dim_tol_lower"] = ""
            new_s["dim_kind"] = "manual"
        else:
            parsed = parse_spec_input(cleaned)
            if parsed is not None:
                new_s["dim_spec"] = parsed["spec"]
                new_s["dim_spec_custom"] = False
                new_s["dim_kind"] = parsed["kind"]
                new_s["dim_nominal"] = parsed["nominal"]
                new_s["dim_tol_upper"] = parsed["tol_upper"]
                new_s["dim_tol_lower"] = parsed["tol_lower"]
            else:
                # Nerozpoznaná / ručně psaná specifikace: ponechat text beze změny,
                # podbarvit řádek jemně žlutě a neměnit Nom / Tol+ / Tol-.
                new_s["dim_spec"] = cleaned
                new_s["dim_spec_custom"] = True

        if old_s.get("dim_source") in ("vector", "ocr", "hybrid"):
            new_s["dim_source"] = "edited"

        if old_s != new_s:
            self.undo_stack.push(EditMarkersCommand(self, [(marker, old_s, new_s)]))
        else:
            # Překreslit zpět z krátkých kódů na Unicode symboly
            self.refresh_dimensions_table()

    def on_dims_table_field_edited(self, marker: MarkerItem, field: str, new_value: str):
        old_s = marker.get_state()
        new_s = copy.deepcopy(old_s)
        new_s[field] = new_value
        if field in ("dim_nominal", "dim_tol_upper", "dim_tol_lower"):
            if new_s.get("dim_kind") == "gdt" and old_s.get("dim_spec"):
                if field == "dim_tol_upper":
                    new_s["dim_spec"] = update_gdt_spec_tolerance(str(old_s["dim_spec"]), new_value)
                    new_s["dim_spec_custom"] = False
            else:
                new_s["dim_spec"] = compose_specification(
                    str(new_s.get("dim_kind", "")),
                    str(new_s.get("dim_nominal", "")),
                    str(new_s.get("dim_tol_upper", "")),
                    str(new_s.get("dim_tol_lower", "")),
                    existing_spec=str(old_s.get("dim_spec", "")),
                )
                new_s["dim_spec_custom"] = False
            if old_s.get("dim_source") in ("vector", "ocr", "hybrid"):
                new_s["dim_source"] = "edited"
        if old_s != new_s:
            self.undo_stack.push(EditMarkersCommand(self, [(marker, old_s, new_s)]))

    def on_dims_table_delete_requested(self, markers: list[MarkerItem]):
        if markers:
            self.undo_stack.push(DeleteMarkersCommand(self, markers))

    def sync_ui_from_selection(self):
        selected = self._selected_markers()
        has_two = len(selected) >= 2
        has_three = len(selected) >= 3
        self.act_align_left.setEnabled(has_two)
        self.act_align_right.setEnabled(has_two)
        self.act_align_top.setEnabled(has_two)
        self.act_align_bottom.setEnabled(has_two)
        self.act_dist_h.setEnabled(has_three)
        self.act_dist_v.setEnabled(has_three)

        if not selected:
            self._updating_ui = True
            self.text_edit.setPlaceholderText("")
            if self.auto_num_cb.isChecked():
                self.text_edit.setText(self._format_auto_number(self.next_num_spin.value()))
            self._updating_ui = False
            self._sync_ghost()
            return

        first = selected[0]
        self._updating_ui = True
        try:
            self.cur_diameter = int(round(first.diameter))
            self.diameter_spin.setValue(self.cur_diameter)
            self.diameter_slider.setValue(min(self.cur_diameter, self.diameter_slider.maximum()))

            self.cur_angle = first.angle
            for ang, btn in self.angle_buttons.items():
                btn.setChecked(ang == self.cur_angle)

            self.cur_border_color = QColor(first.border_color)
            self.cur_fill_color = QColor(first.fill_color)
            self.cur_text_color = QColor(first.text_color)
            self._update_color_buttons()
            self._update_direction_icons()

            unique_texts = {m.text for m in selected}
            if len(unique_texts) == 1:
                self.text_edit.setPlaceholderText("")
                self.text_edit.setText(first.text)
            else:
                self.text_edit.setText("")
                self.text_edit.setPlaceholderText(self.tr("dock.diff_values"))
            self._sync_ghost()
        finally:
            self._updating_ui = False

    def quick_edit_marker_text(self, item: MarkerItem):
        text, ok = QInputDialog.getText(
            self, self.tr("dlg.edit_text.title"), self.tr("dlg.edit_text.label"), text=item.text
        )
        if ok and text != item.text:
            old_s = item.get_state()
            new_s = copy.deepcopy(old_s)
            new_s["text"] = text
            self.undo_stack.push(EditMarkersCommand(self, [(item, old_s, new_s)]))

    def select_all_markers(self):
        visible_markers = [m for m in self._all_markers() if m.isVisible()]
        if not visible_markers:
            return
        self.set_editor_mode("select")
        for m in visible_markers:
            m.setSelected(True)

    def duplicate_selected_markers(self):
        selected = self._selected_markers()
        if not selected:
            return
        self.set_editor_mode("select")
        self.scene.clearSelection()
        self.undo_stack.beginMacro(self.tr("cmd.duplicate_markers", count=len(selected)))
        try:
            for item in reversed(selected):
                dup = MarkerItem()
                st = item.get_state()
                st["x"] = float(st["x"]) + 16.0
                st["y"] = float(st["y"]) + 16.0
                dup.apply_state(st)
                self.undo_stack.push(AddMarkerCommand(self, dup))
                dup.setSelected(True)
        finally:
            self.undo_stack.endMacro()

    def align_selected_markers(self, direction: str):
        selected = self._selected_markers()
        if len(selected) < 2:
            return

        centers = [m.circle_center_scene() for m in selected]
        moves = []

        if direction == "left":
            target_x = min(c.x() for c in centers)
            for m, c in zip(selected, centers):
                old_p = QPointF(m.pos())
                new_p = m.pos_for_circle_center(QPointF(target_x, c.y()))
                if old_p != new_p:
                    moves.append((m, old_p, new_p))
        elif direction == "right":
            target_x = max(c.x() for c in centers)
            for m, c in zip(selected, centers):
                old_p = QPointF(m.pos())
                new_p = m.pos_for_circle_center(QPointF(target_x, c.y()))
                if old_p != new_p:
                    moves.append((m, old_p, new_p))
        elif direction == "top":
            target_y = min(c.y() for c in centers)
            for m, c in zip(selected, centers):
                old_p = QPointF(m.pos())
                new_p = m.pos_for_circle_center(QPointF(c.x(), target_y))
                if old_p != new_p:
                    moves.append((m, old_p, new_p))
        elif direction == "bottom":
            target_y = max(c.y() for c in centers)
            for m, c in zip(selected, centers):
                old_p = QPointF(m.pos())
                new_p = m.pos_for_circle_center(QPointF(c.x(), target_y))
                if old_p != new_p:
                    moves.append((m, old_p, new_p))

        if moves:
            self.undo_stack.push(MoveMarkersCommand(self, moves))

    def distribute_selected_markers(self, axis: str):
        selected = self._selected_markers()
        if len(selected) < 3:
            return

        items_with_centers = [(m, m.circle_center_scene()) for m in selected]
        moves = []

        if axis == "horizontal":
            items_with_centers.sort(key=lambda pair: pair[1].x())
            x_min = items_with_centers[0][1].x()
            x_max = items_with_centers[-1][1].x()
            step = (x_max - x_min) / float(len(items_with_centers) - 1)
            for idx, (m, c) in enumerate(items_with_centers):
                old_p = QPointF(m.pos())
                new_p = m.pos_for_circle_center(QPointF(x_min + idx * step, c.y()))
                if old_p != new_p:
                    moves.append((m, old_p, new_p))
        else:
            items_with_centers.sort(key=lambda pair: pair[1].y())
            y_min = items_with_centers[0][1].y()
            y_max = items_with_centers[-1][1].y()
            step = (y_max - y_min) / float(len(items_with_centers) - 1)
            for idx, (m, c) in enumerate(items_with_centers):
                old_p = QPointF(m.pos())
                new_p = m.pos_for_circle_center(QPointF(c.x(), y_min + idx * step))
                if old_p != new_p:
                    moves.append((m, old_p, new_p))

        if moves:
            self.undo_stack.push(MoveMarkersCommand(self, moves))

    def delete_selected_markers(self):
        selected = self._selected_markers()
        if selected:
            self.undo_stack.push(DeleteMarkersCommand(self, selected))

    # --- Vkládání a klávesové zkratky ---

    def _zone_for_scene_point(self, x: float, y: float, w: float | None = None, h: float | None = None) -> str:
        bw = float(self.bg_pixmap.width()) if w is None else float(w)
        bh = float(self.bg_pixmap.height()) if h is None else float(h)
        if bw <= 0.0 or bh <= 0.0:
            return ""
        return compute_iso_zone(x / bw, y / bh)

    def on_canvas_place_clicked(self, scene_pos: QPointF):
        if self._is_aware_blocked():
            self._flash_status_bar_warning()
            return
        if self.scene.selectedItems():
            self.scene.clearSelection()
        self.ensure_layer_visible(self.active_layer_id)
        txt = self.text_edit.text()
        if not txt and self.auto_num_cb.isChecked():
            txt = self._format_auto_number(self.next_num_spin.value())

        marker = MarkerItem(
            text=txt,
            diameter=self.cur_diameter,
            angle=self.cur_angle,
            border_color=self.cur_border_color.name(),
            fill_color=self.cur_fill_color.name(),
            text_color=self.cur_text_color.name(),
            layer_id=self.active_layer_id,
        )
        marker.setPos(scene_pos)

        matched: DetectedDimension | None = None
        if self.view.mode == "place_aware":
            matched = self._aware_matched
            if matched is None and self.debug_overlay.detections():
                matched, _ = find_aware_detection(
                    scene_pos.x(),
                    scene_pos.y(),
                    self.cur_angle,
                    self.cur_diameter,
                    self.debug_overlay.detections(),
                )

        if matched is not None:
            marker.apply_detected_dimension(matched)
        else:
            marker.dim_kind = "manual"
            marker.dim_source = "manual"
            marker.dim_zone = self._zone_for_scene_point(scene_pos.x(), scene_pos.y())

        self.undo_stack.push(AddMarkerCommand(self, marker))

        if self.auto_num_cb.isChecked():
            next_val = self.next_num_spin.value() + 1
            self._updating_ui = True
            self.next_num_spin.setValue(next_val)
            self.text_edit.setText(self._format_auto_number(next_val))
            self._updating_ui = False
            self._sync_ghost()

    def on_items_moved(self, moves: list):
        self.undo_stack.push(MoveMarkersCommand(self, moves))

    def keyPressEvent(self, event):
        focus_w = QApplication.focusWidget()
        editing_table = (
            hasattr(self, "dims_table")
            and self.dims_table.table.state() == QAbstractItemView.State.EditingState
        )
        in_text_input = isinstance(focus_w, (QLineEdit, QSpinBox, QComboBox)) or editing_table

        if not in_text_input:
            key = event.key()
            mods = event.modifiers()

            if key == Qt.Key.Key_C and not mods:
                self.start_crop_mode()
                return
            if key == Qt.Key.Key_V and not mods:
                self.set_editor_mode("select")
                return
            if key == Qt.Key.Key_B and not mods:
                self.activate_or_toggle_place_mode()
                return
            if key == Qt.Key.Key_D and not mods:
                self.act_debug_detect.toggle()
                return

            if key == Qt.Key.Key_R and not mods:
                if self.cur_angle is not None:
                    next_angle = (self.cur_angle + 45) % 360
                    self.on_angle_selected(next_angle)
                return

            arrow_deltas = {
                Qt.Key.Key_Left: QPointF(-1.0, 0.0),
                Qt.Key.Key_Right: QPointF(1.0, 0.0),
                Qt.Key.Key_Up: QPointF(0.0, -1.0),
                Qt.Key.Key_Down: QPointF(0.0, 1.0),
            }
            if key in arrow_deltas:
                selected = self._selected_markers()
                if selected:
                    step = 10.0 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1.0
                    delta = arrow_deltas[key] * step
                    moves = [(item, QPointF(item.pos()), QPointF(item.pos() + delta)) for item in selected]
                    self.undo_stack.push(MoveMarkersCommand(self, moves, merge_id=1001))
                    return

        super().keyPressEvent(event)

    # --- Úpravy podkladu (nahrazení, rotace, ořez, DPI) ---

    def _capture_background_state(self) -> dict:
        return {
            "pixmap": QPixmap(self.bg_pixmap),
            "dpi": self.bg_dpi,
            "pdf_bytes": self.pdf_bytes,
            "pdf_page_index": self.pdf_page_index,
            "pdf_rotation": self.pdf_rotation,
            "pdf_crop_norm": self.pdf_crop_norm,
            "pdf_min_line_width_mm": self.pdf_min_line_width_mm,
            "source_filename": self.source_filename,
            "source_stem": self.source_stem,
            "source_dir": self.source_dir,
        }

    def apply_background_state(self, state: dict):
        self.bg_dpi = int(state["dpi"])
        self.pdf_bytes = state["pdf_bytes"]
        self.pdf_page_index = int(state["pdf_page_index"])
        self.pdf_rotation = int(state["pdf_rotation"])
        self.pdf_crop_norm = state["pdf_crop_norm"]
        self.pdf_min_line_width_mm = float(state.get("pdf_min_line_width_mm", 0.0))
        self.source_filename = state.get("source_filename", self.source_filename)
        self.source_stem = state.get("source_stem", self.source_stem)
        self.source_dir = state.get("source_dir", self.source_dir)
        self._set_background_pixmap(state["pixmap"], fit=False)
        self._update_window_title()
        self.run_dimension_detection(precomputed_rgb=state.get("_precomputed_rgb"))

    def replace_background(self):
        if self.bg_pixmap.isNull() and not self._all_markers():
            self.open_source_file()
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("dlg.replace_bg.title"),
            self.source_dir,
            self.tr("dlg.open_src.filter"),
        )
        if path:
            self.replace_background_from_path(path)

    def replace_background_from_path(self, path: str):
        if self.view.mode == "crop":
            self.set_editor_mode(self._mode_before_crop)

        try:
            default_min_lw = float(self.settings.value("ui/pdf_min_line_width_mm", 0.0))
            spec = prompt_import_options(
                path, self.loc, parent=self, default_min_line_width_mm=default_min_lw
            )
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.open.title"), self.tr("err.open.msg", err=exc))
            return

        if spec is None:
            return
        if spec.get("is_pdf"):
            self.settings.setValue("ui/pdf_min_line_width_mm", float(spec["min_line_width_mm"]))

        title = (
            self.tr("prog.title_loading_pdf", dpi=spec["dpi"])
            if spec["is_pdf"]
            else self.tr("prog.title_loading_file")
        )

        def _finish_replace(loaded_img: dict):
            qimg = loaded_img.pop("qimage")
            rgb_bytes = loaded_img.pop("rgb_bytes", None)
            rgb_bpl = loaded_img.pop("rgb_bpl", 0)
            new_bg = dict(loaded_img)
            new_bg["pixmap"] = QPixmap.fromImage(qimg)
            if rgb_bytes is not None:
                new_bg["_precomputed_rgb"] = (rgb_bytes, qimg.width(), qimg.height(), rgb_bpl)
            self._finish_replace_background(path, new_bg)

        self._run_with_progress(
            title,
            lambda cb, s=spec: load_source_image(s, progress_cb=cb),
            _finish_replace,
            "err.open.title",
            "err.open.msg",
        )

    def _finish_replace_background(self, path: str, new_bg: dict):
        self._add_recent_file(path)
        old_bg = self._capture_background_state()
        new_w = float(new_bg["pixmap"].width())
        new_h = float(new_bg["pixmap"].height())

        if self.bg_pixmap.isNull():
            cmd = TransformBackgroundCommand(
                self,
                self.tr("cmd.replace_bg", name=Path(path).name),
                old_bg,
                new_bg,
                [],
                [],
            )
            self.undo_stack.push(cmd)
            self.fit_to_view()
            self.statusBar().showMessage(
                self.tr(
                    "status.bg_replaced",
                    name=Path(path).name,
                    w=int(new_w),
                    h=int(new_h),
                    dpi=new_bg["dpi"],
                )
            )
            return

        old_w = float(self.bg_pixmap.width())
        old_h = float(self.bg_pixmap.height())

        sx = new_w / old_w
        sy = new_h / old_h
        dia_scale = math.sqrt(sx * sy)

        markers = self._all_markers()
        if markers:
            old_ar = old_w / old_h
            new_ar = new_w / new_h
            if abs(old_ar - new_ar) / max(old_ar, 1e-6) > 0.02:
                msg = QMessageBox(self)
                msg.setWindowTitle(self.tr("dlg.aspect.title"))
                msg.setText(
                    self.tr(
                        "dlg.aspect.msg",
                        nw=int(new_w),
                        nh=int(new_h),
                        ow=int(old_w),
                        oh=int(old_h),
                    )
                )
                msg.addButton(self.tr("dlg.aspect.stretch"), QMessageBox.ButtonRole.AcceptRole)
                btn_uniform = msg.addButton(self.tr("dlg.aspect.uniform"), QMessageBox.ButtonRole.ActionRole)
                btn_cancel = msg.addButton(self.tr("dlg.aspect.cancel"), QMessageBox.ButtonRole.RejectRole)
                msg.exec()
                if msg.clickedButton() == btn_cancel:
                    return
                if msg.clickedButton() == btn_uniform:
                    sy = sx
                    dia_scale = sx

        marker_changes = []
        for m in markers:
            old_s = m.get_state()
            new_s = copy.deepcopy(old_s)
            new_s["x"] = old_s["x"] * sx
            new_s["y"] = old_s["y"] * sy
            new_s["diameter"] = max(14.0, old_s["diameter"] * dia_scale)
            if old_s.get("dim_rect") is not None:
                rx, ry, rw, rh = old_s["dim_rect"]
                new_s["dim_rect"] = [rx * sx, ry * sy, rw * sx, rh * sy]
            marker_changes.append((m, old_s, new_s))

        self.cur_diameter = max(14, int(round(self.cur_diameter * dia_scale)))
        self._set_diameter_controls(self.cur_diameter)
        self._sync_ghost()

        cmd = TransformBackgroundCommand(
            self,
            self.tr("cmd.replace_bg", name=Path(path).name),
            old_bg,
            new_bg,
            marker_changes,
            [],
        )
        self.undo_stack.push(cmd)
        self.fit_to_view()
        self.statusBar().showMessage(
            self.tr(
                "status.bg_replaced",
                name=Path(path).name,
                w=int(new_w),
                h=int(new_h),
                dpi=new_bg["dpi"],
            )
        )

    def rotate_background(self, delta_deg: int):
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("menu.background"), self.tr("msg.warn.no_bg_rot"))
            return

        if self.view.mode == "crop":
            self.set_editor_mode(self._mode_before_crop)

        old_bg = self._capture_background_state()
        w = float(self.bg_pixmap.width())
        h = float(self.bg_pixmap.height())

        transform = QTransform()
        transform.rotate(float(delta_deg))
        new_pixmap = self.bg_pixmap.transformed(transform, Qt.TransformationMode.SmoothTransformation)

        new_pdf_rot = (self.pdf_rotation + delta_deg) % 360
        new_crop_norm = self.pdf_crop_norm
        if new_crop_norm is not None:
            nx, ny, nw, nh = new_crop_norm
            if delta_deg == 90:
                new_crop_norm = (1.0 - (ny + nh), nx, nh, nw)
            elif delta_deg == 270:
                new_crop_norm = (ny, 1.0 - (nx + nw), nh, nw)
            elif delta_deg == 180:
                new_crop_norm = (1.0 - (nx + nw), 1.0 - (ny + nh), nw, nh)

        new_bg = {
            "pixmap": new_pixmap,
            "dpi": self.bg_dpi,
            "pdf_bytes": self.pdf_bytes,
            "pdf_page_index": self.pdf_page_index,
            "pdf_rotation": new_pdf_rot,
            "pdf_crop_norm": new_crop_norm,
            "pdf_min_line_width_mm": self.pdf_min_line_width_mm,
            "source_filename": self.source_filename,
            "source_stem": self.source_stem,
            "source_dir": self.source_dir,
        }

        marker_changes = []
        new_w = float(new_pixmap.width())
        new_h = float(new_pixmap.height())
        for m in self._all_markers():
            old_s = m.get_state()
            new_s = copy.deepcopy(old_s)
            x, y = old_s["x"], old_s["y"]
            if delta_deg == 90:
                new_s["x"], new_s["y"] = h - y, x
            elif delta_deg == 270:
                new_s["x"], new_s["y"] = y, w - x
            elif delta_deg == 180:
                new_s["x"], new_s["y"] = w - x, h - y
            if old_s["angle"] is not None:
                new_s["angle"] = (old_s["angle"] + delta_deg) % 360
            if old_s.get("dim_rect") is not None:
                rx, ry, rw, rh = old_s["dim_rect"]
                if delta_deg == 90:
                    new_s["dim_rect"] = [h - (ry + rh), rx, rh, rw]
                elif delta_deg == 270:
                    new_s["dim_rect"] = [ry, w - (rx + rw), rh, rw]
                elif delta_deg == 180:
                    new_s["dim_rect"] = [w - (rx + rw), h - (ry + rh), rw, rh]
            if new_w > 0.0 and new_h > 0.0:
                if new_s.get("dim_rect") is not None:
                    rrx, rry, rrw, rrh = new_s["dim_rect"]
                    new_s["dim_zone"] = compute_iso_zone((rrx + rrw * 0.5) / new_w, (rry + rrh * 0.5) / new_h)
                else:
                    new_s["dim_zone"] = compute_iso_zone(new_s["x"] / new_w, new_s["y"] / new_h)
            marker_changes.append((m, old_s, new_s))

        cmd = TransformBackgroundCommand(
            self, self.tr("cmd.rotate_bg", deg=delta_deg), old_bg, new_bg, marker_changes, []
        )
        self.undo_stack.push(cmd)
        self.fit_to_view()

    def commit_crop(self, crop_rect_f: QRectF):
        if self.bg_pixmap.isNull():
            return

        rect = crop_rect_f.toAlignedRect().intersected(
            QRect(0, 0, self.bg_pixmap.width(), self.bg_pixmap.height())
        )
        if rect.width() < 10 or rect.height() < 10:
            QMessageBox.warning(self, self.tr("act.crop_bg"), self.tr("msg.warn.crop_small"))
            return

        old_bg = self._capture_background_state()
        w = float(self.bg_pixmap.width())
        h = float(self.bg_pixmap.height())

        new_pixmap = self.bg_pixmap.copy(rect)

        rx = rect.x() / w
        ry = rect.y() / h
        rw = rect.width() / w
        rh = rect.height() / h
        if self.pdf_crop_norm is None:
            new_crop_norm = (rx, ry, rw, rh)
        else:
            ox, oy, ow, oh = self.pdf_crop_norm
            new_crop_norm = (ox + rx * ow, oy + ry * oh, rw * ow, rh * oh)

        new_bg = {
            "pixmap": new_pixmap,
            "dpi": self.bg_dpi,
            "pdf_bytes": self.pdf_bytes,
            "pdf_page_index": self.pdf_page_index,
            "pdf_rotation": self.pdf_rotation,
            "pdf_crop_norm": new_crop_norm,
            "pdf_min_line_width_mm": self.pdf_min_line_width_mm,
            "source_filename": self.source_filename,
            "source_stem": self.source_stem,
            "source_dir": self.source_dir,
        }

        marker_changes = []
        removed_markers = []
        new_bounds = QRectF(0.0, 0.0, float(rect.width()), float(rect.height()))

        for m in self._all_markers():
            old_s = m.get_state()
            nx = old_s["x"] - float(rect.x())
            ny = old_s["y"] - float(rect.y())
            if new_bounds.contains(QPointF(nx, ny)):
                new_s = copy.deepcopy(old_s)
                new_s["x"] = nx
                new_s["y"] = ny
                if old_s.get("dim_rect") is not None:
                    rx, ry, rw, rh = old_s["dim_rect"]
                    new_s["dim_rect"] = [rx - float(rect.x()), ry - float(rect.y()), rw, rh]
                    new_s["dim_zone"] = compute_iso_zone(
                        (new_s["dim_rect"][0] + rw * 0.5) / float(rect.width()),
                        (new_s["dim_rect"][1] + rh * 0.5) / float(rect.height()),
                    )
                else:
                    new_s["dim_zone"] = compute_iso_zone(nx / float(rect.width()), ny / float(rect.height()))
                marker_changes.append((m, old_s, new_s))
            else:
                removed_markers.append(m)

        self.set_editor_mode(self._mode_before_crop)
        cmd = TransformBackgroundCommand(
            self, self.tr("cmd.crop_bg"), old_bg, new_bg, marker_changes, removed_markers
        )
        self.undo_stack.push(cmd)
        self.fit_to_view()

    def change_background_dpi(self):
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("dlg.dpi.title"), self.tr("msg.warn.no_bg_dpi"))
            return

        if self.view.mode == "crop":
            self.set_editor_mode(self._mode_before_crop)

        cur_w = self.bg_pixmap.width()
        cur_h = self.bg_pixmap.height()
        dlg = ChangeDpiDialog(
            self.loc,
            cur_w,
            cur_h,
            self.bg_dpi,
            is_pdf=(self.pdf_bytes is not None),
            current_min_line_width_mm=self.pdf_min_line_width_mm,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        new_dpi = dlg.dpi_spin.value()
        new_min_lw = dlg.selected_min_line_width_mm() if self.pdf_bytes is not None else 0.0
        if new_dpi == self.bg_dpi and abs(new_min_lw - self.pdf_min_line_width_mm) < 1e-6:
            return

        ratio = new_dpi / float(self.bg_dpi)
        scale_diameter = dlg.scale_markers_cb.isChecked()
        old_bg = self._capture_background_state()
        pdf_bytes = self.pdf_bytes
        page_idx = self.pdf_page_index
        pdf_rot = self.pdf_rotation
        pdf_crop = self.pdf_crop_norm

        if pdf_bytes is not None:
            self.settings.setValue("ui/pdf_min_line_width_mm", new_min_lw)

            def _dpi_task(cb):
                qimg = render_pdf_page_image(
                    pdf_bytes,
                    page_idx,
                    new_dpi,
                    pdf_rot,
                    pdf_crop,
                    min_line_width_mm=new_min_lw,
                    progress_cb=cb,
                )
                rgb_img = qimg if qimg.format() == QImage.Format.Format_RGB888 else qimg.convertToFormat(QImage.Format.Format_RGB888)
                return qimg, bytes(rgb_img.constBits()), rgb_img.bytesPerLine()
        else:
            src_qimg = self.bg_pixmap.toImage()
            nw = max(1, int(round(cur_w * ratio)))
            nh = max(1, int(round(cur_h * ratio)))

            def _dpi_task(cb):
                cb("prog.scaling_image", 15.0, 88.0, max(0.20, (nw * nh) / 25_000_000.0))
                qimg = src_qimg.scaled(
                    nw, nh, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
                cb("prog.finishing", 90.0, 99.0, 0.08)
                rgb_img = qimg.convertToFormat(QImage.Format.Format_RGB888)
                return qimg, bytes(rgb_img.constBits()), rgb_img.bytesPerLine()

        def _finish_dpi(res):
            qimg, rgb_bytes, rgb_bpl = res
            new_pixmap = QPixmap.fromImage(qimg)
            new_bg = {
                "pixmap": new_pixmap,
                "dpi": new_dpi,
                "pdf_bytes": pdf_bytes,
                "pdf_page_index": page_idx,
                "pdf_rotation": pdf_rot,
                "pdf_crop_norm": pdf_crop,
                "pdf_min_line_width_mm": new_min_lw,
                "source_filename": self.source_filename,
                "source_stem": self.source_stem,
                "source_dir": self.source_dir,
                "_precomputed_rgb": (rgb_bytes, qimg.width(), qimg.height(), rgb_bpl),
            }

            marker_changes = []
            for m in self._all_markers():
                old_s = m.get_state()
                new_s = copy.deepcopy(old_s)
                new_s["x"] = old_s["x"] * ratio
                new_s["y"] = old_s["y"] * ratio
                if scale_diameter:
                    new_s["diameter"] = max(14.0, old_s["diameter"] * ratio)
                if old_s.get("dim_rect") is not None:
                    rx, ry, rw, rh = old_s["dim_rect"]
                    new_s["dim_rect"] = [rx * ratio, ry * ratio, rw * ratio, rh * ratio]
                marker_changes.append((m, old_s, new_s))

            if scale_diameter:
                self.cur_diameter = max(14, int(round(self.cur_diameter * ratio)))
                self._set_diameter_controls(self.cur_diameter)
                self._sync_ghost()

            cmd = TransformBackgroundCommand(
                self, self.tr("cmd.change_dpi", dpi=new_dpi), old_bg, new_bg, marker_changes, []
            )
            self.undo_stack.push(cmd)

        self._run_with_progress(
            self.tr("prog.title_changing_dpi", dpi=new_dpi),
            _dpi_task,
            _finish_dpi,
            "err.dpi.title",
            "err.dpi.msg",
        )

    # --- Správa vrstev a stromu značek ---

    def is_layer_visible(self, layer_id: str) -> bool:
        for layer in self.layers:
            if layer["id"] == layer_id:
                return bool(layer["visible"])
        return True

    def ensure_layer_visible(self, layer_id: str):
        for layer in self.layers:
            if layer["id"] == layer_id and not layer["visible"]:
                layer["visible"] = True
                self._apply_layer_visibility()
                self.refresh_layer_tree()
                break

    def _apply_layer_visibility(self):
        vis_map = {l["id"]: l["visible"] for l in self.layers}
        for item in self._all_markers():
            v = vis_map.get(item.layer_id, True)
            item.setVisible(v)
            if not v:
                item.setSelected(False)
        self.bg_item.setVisible(self.bg_visible)

    def refresh_layer_tree(self):
        self._updating_tree = True
        try:
            self.layer_tree.clear()
            markers_by_layer: dict[str, list[MarkerItem]] = {l["id"]: [] for l in self.layers}
            for m in self._all_markers():
                if m.layer_id in markers_by_layer:
                    markers_by_layer[m.layer_id].append(m)
                elif self.layers:
                    markers_by_layer[self.layers[0]["id"]].append(m)

            for layer in reversed(self.layers):
                lid = layer["id"]
                l_markers = sorted(markers_by_layer.get(lid, []), key=lambda m: natural_sort_key(m.text))
                prefix = "▶ " if lid == self.active_layer_id else ""
                top_item = QTreeWidgetItem([f"{prefix}{layer['name']} ({len(l_markers)})"])
                top_item.setData(0, Qt.ItemDataRole.UserRole, ("layer", lid))
                top_item.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsDropEnabled
                )
                top_item.setCheckState(
                    0, Qt.CheckState.Checked if layer["visible"] else Qt.CheckState.Unchecked
                )
                if lid == self.active_layer_id:
                    font = top_item.font(0)
                    font.setBold(True)
                    top_item.setFont(0, font)

                for m in l_markers:
                    label = m.text if m.text else self.tr("tree.no_text")
                    child = QTreeWidgetItem([label])
                    child.setData(0, Qt.ItemDataRole.UserRole, ("marker", m))
                    child.setIcon(0, create_direction_icon(m.angle, m.border_color, m.fill_color))
                    child.setFlags(
                        Qt.ItemFlag.ItemIsEnabled
                        | Qt.ItemFlag.ItemIsSelectable
                        | Qt.ItemFlag.ItemIsDragEnabled
                    )
                    top_item.addChild(child)

                self.layer_tree.addTopLevelItem(top_item)
                top_item.setExpanded(lid in self._expanded_layer_ids)

            bg_item = QTreeWidgetItem([self.tr("tree.bg_layer")])
            bg_item.setData(0, Qt.ItemDataRole.UserRole, ("bg", "__BG__"))
            bg_item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            bg_item.setCheckState(
                0, Qt.CheckState.Checked if self.bg_visible else Qt.CheckState.Unchecked
            )
            self.layer_tree.addTopLevelItem(bg_item)
        finally:
            self._updating_tree = False

        self.sync_tree_selection_from_scene()

    def sync_tree_selection_from_scene(self):
        if self._updating_tree:
            return
        selected_set = set(self._selected_markers())
        self._updating_tree = True
        try:
            self.layer_tree.clearSelection()
            first_selected_tree_item = None
            for i in range(self.layer_tree.topLevelItemCount()):
                top = self.layer_tree.topLevelItem(i)
                for j in range(top.childCount()):
                    child = top.child(j)
                    data = child.data(0, Qt.ItemDataRole.UserRole)
                    if isinstance(data, tuple) and data[0] == "marker" and data[1] in selected_set:
                        child.setSelected(True)
                        if first_selected_tree_item is None:
                            first_selected_tree_item = child
            if first_selected_tree_item is not None and first_selected_tree_item.parent().isExpanded():
                self.layer_tree.scrollToItem(first_selected_tree_item)
        finally:
            self._updating_tree = False

    def on_tree_item_expanded(self, item: QTreeWidgetItem):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and data[0] == "layer":
            self._expanded_layer_ids.add(data[1])

    def on_tree_item_collapsed(self, item: QTreeWidgetItem):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple) and data[0] == "layer":
            self._expanded_layer_ids.discard(data[1])

    def on_tree_item_changed(self, item: QTreeWidgetItem, column: int):
        if self._updating_tree or column != 0:
            return
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            return
        kind, payload = data
        checked = item.checkState(0) == Qt.CheckState.Checked

        if kind == "bg":
            self.bg_visible = checked
            self._apply_layer_visibility()
        elif kind == "layer":
            for layer in self.layers:
                if layer["id"] == payload:
                    layer["visible"] = checked
                    break
            self._apply_layer_visibility()

    def on_tree_item_clicked(self, item: QTreeWidgetItem, column: int):
        if self._updating_tree:
            return
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            return
        kind, payload = data
        if kind == "layer":
            self.active_layer_id = payload
            self.refresh_layer_tree()

    def on_tree_selection_changed(self):
        if self._updating_tree:
            return
        selected_tree_markers: list[MarkerItem] = []
        for item in self.layer_tree.selectedItems():
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(data, tuple) and data[0] == "marker":
                selected_tree_markers.append(data[1])

        if not selected_tree_markers:
            return

        self._updating_tree = True
        try:
            self.set_editor_mode("select")
            self.scene.clearSelection()
            for m in selected_tree_markers:
                if not m.isVisible():
                    self.ensure_layer_visible(m.layer_id)
                m.setSelected(True)
            if len(selected_tree_markers) == 1:
                self.view.centerOn(selected_tree_markers[0])
        finally:
            self._updating_tree = False

    def on_tree_item_double_clicked(self, item: QTreeWidgetItem, column: int):
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(data, tuple):
            return
        kind, payload = data
        if kind == "layer":
            for layer in self.layers:
                if layer["id"] == payload:
                    new_name, ok = QInputDialog.getText(
                        self,
                        self.tr("dlg.rename_layer.title"),
                        self.tr("dlg.rename_layer.label"),
                        text=layer["name"],
                    )
                    cleaned = new_name.strip()
                    if ok and cleaned and cleaned != layer["name"]:
                        self.undo_stack.push(
                            RenameLayerCommand(self, layer["id"], layer["name"], cleaned)
                        )
                    break
        elif kind == "marker":
            self.quick_edit_marker_text(payload)

    def move_markers_to_layer(self, markers: list[MarkerItem], target_layer_id: str):
        changes = []
        for m in markers:
            if m.layer_id != target_layer_id:
                old_s = m.get_state()
                new_s = copy.deepcopy(old_s)
                new_s["layer_id"] = target_layer_id
                changes.append((m, old_s, new_s))
        if changes:
            self.active_layer_id = target_layer_id
            self._expanded_layer_ids.add(target_layer_id)
            self.undo_stack.push(EditMarkersCommand(self, changes))

    def add_layer(self):
        idx = len(self.layers) + 1
        name, ok = QInputDialog.getText(
            self,
            self.tr("dlg.new_layer.title"),
            self.tr("dlg.new_layer.label"),
            text=self.tr("layer.default_name", n=idx),
        )
        if ok and name.strip():
            new_layer = {"id": str(uuid.uuid4()), "name": name.strip(), "visible": True}
            self.undo_stack.push(AddLayerCommand(self, new_layer, self.active_layer_id))

    def delete_active_layer(self):
        if len(self.layers) <= 1:
            QMessageBox.information(
                self, self.tr("dlg.del_layer.min_title"), self.tr("dlg.del_layer.min_msg")
            )
            return
        target_id = self.active_layer_id
        target_idx = -1
        target_layer = None
        for idx, layer in enumerate(self.layers):
            if layer["id"] == target_id:
                target_idx = idx
                target_layer = layer
                break
        if target_layer is None:
            return

        markers_in_layer = [m for m in self._all_markers() if m.layer_id == target_id]
        if markers_in_layer:
            ans = QMessageBox.question(
                self,
                self.tr("dlg.del_layer.confirm_title"),
                self.tr("dlg.del_layer.confirm_msg", count=len(markers_in_layer)),
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        self.undo_stack.push(
            DeleteLayerCommand(
                self,
                target_idx,
                target_layer,
                markers_in_layer,
                target_id in self._expanded_layer_ids,
            )
        )

    def show_all_layers(self):
        self.bg_visible = True
        for layer in self.layers:
            layer["visible"] = True
        self._apply_layer_visibility()
        self.refresh_layer_tree()

    def hide_other_layers(self):
        for layer in self.layers:
            layer["visible"] = layer["id"] == self.active_layer_id
        self._apply_layer_visibility()
        self.refresh_layer_tree()

    # --- Nový projekt, Drag & Drop, načítání výkresů, schránka, projekty a export ---

    def _confirm_discard_changes(self) -> bool:
        if self.undo_stack.isClean():
            return True
        msg = QMessageBox(self)
        msg.setWindowTitle(self.tr("dlg.discard.title"))
        msg.setText(self.tr("dlg.discard.msg"))
        btn_save = msg.addButton(self.tr("dlg.discard.save"), QMessageBox.ButtonRole.AcceptRole)
        btn_discard = msg.addButton(self.tr("dlg.discard.discard"), QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = msg.addButton(self.tr("dlg.discard.cancel"), QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        if msg.clickedButton() == btn_cancel:
            return False
        if msg.clickedButton() == btn_save:
            return self.save_project(save_as=False)
        return True

    def closeEvent(self, event):
        self._save_style_defaults()
        if self._confirm_discard_changes():
            for w in list(self._active_workers):
                w.wait(400)
            if self._update_worker is not None and self._update_worker.isRunning():
                try:
                    self._update_worker.finishedCheck.disconnect(self._on_update_check_finished)
                except Exception:
                    pass
                self._update_worker.setParent(None)
                self._update_worker = None
            event.accept()
        else:
            event.ignore()

    def new_project(self):
        if not self._confirm_discard_changes():
            return

        if self.view.mode == "crop":
            self.set_editor_mode(self._last_place_mode)

        for m in self._all_markers():
            self.scene.removeItem(m)

        self.undo_stack.clear()
        self.undo_stack.setClean()

        self._detect_generation += 1
        self._ocr_ready = False
        self._clear_status_flash()
        self._hide_detect_progress()
        self._set_imperial_troll_visible(False)
        self.debug_overlay.set_detections([])
        self.raw_ocr_overlay.set_boxes([])
        self._clear_aware_preview()
        self.aware_overlay.set_selected_links([])
        self.aware_overlay.set_background_pixmap(QPixmap())

        self.bg_pixmap = QPixmap()
        self.bg_item.setPixmap(QPixmap())
        self.bg_item.setVisible(False)
        self.scene.setSceneRect(QRectF(0.0, 0.0, 0.0, 0.0))
        self.bg_dpi = 300
        self.pdf_bytes = None
        self.pdf_page_index = 0
        self.pdf_rotation = 0
        self.pdf_crop_norm = None
        self.pdf_min_line_width_mm = 0.0
        self.source_filename = ""
        self.source_stem = "projekt"
        self.current_project_path = None
        self.bg_visible = True

        self._init_default_layers()

        self._updating_ui = True
        self.next_num_spin.setValue(1)
        self.text_edit.setPlaceholderText("")
        self.text_edit.setText(self._format_auto_number(1) if self.auto_num_cb.isChecked() else "")
        self._updating_ui = False

        self.view.resetTransform()
        self.view.zoomChanged.emit(1.0)
        self.bg_info_label.setText(f" {self.tr('tb.no_bg')} ")
        self.refresh_layer_tree()
        self.refresh_dimensions_table()
        self._sync_ghost()
        self.set_editor_mode(self._last_place_mode)
        self._update_window_title()
        self.statusBar().showMessage(self.tr("status.new_proj"))

    def dragEnterEvent(self, event):
        if self.view._extract_valid_drop_path(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if self.view._extract_valid_drop_path(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event):
        path = self.view._extract_valid_drop_path(event.mimeData())
        if path:
            event.acceptProposedAction()
            QTimer.singleShot(0, lambda p=path: self.handle_dropped_file(p))
            return
        super().dropEvent(event)

    def handle_dropped_file(self, path: str):
        self.raise_()
        self.activateWindow()
        p = Path(path)
        if not p.is_file():
            return

        ext = p.suffix.lower()
        if ext == ".bproj":
            self.load_project_from_path(str(p))
            return

        if ext not in SUPPORTED_DROP_EXTS:
            QMessageBox.warning(
                self, self.tr("err.open.title"), self.tr("msg.warn.unsupported_drop", name=p.name)
            )
            return

        if self.bg_pixmap.isNull() and not self._all_markers():
            self.open_source_from_path(str(p), force_clean=True)
            return

        msg = QMessageBox(self)
        msg.setWindowTitle(self.tr("dlg.drop.title"))
        msg.setText(self.tr("dlg.drop.msg", name=p.name))
        btn_replace = msg.addButton(self.tr("dlg.drop.replace"), QMessageBox.ButtonRole.AcceptRole)
        btn_new = msg.addButton(self.tr("dlg.drop.new"), QMessageBox.ButtonRole.ActionRole)
        btn_cancel = msg.addButton(self.tr("dlg.drop.cancel"), QMessageBox.ButtonRole.RejectRole)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked == btn_cancel or clicked is None:
            return
        if clicked == btn_replace:
            self.replace_background_from_path(str(p))
        elif clicked == btn_new:
            self.open_source_from_path(str(p), force_clean=True)

    def _set_background_pixmap(self, pixmap: QPixmap, fit: bool = True):
        self.bg_pixmap = pixmap
        self.bg_item.setPixmap(pixmap)
        self.bg_item.setVisible(self.bg_visible)
        self.aware_overlay.set_background_pixmap(pixmap)
        rect = QRectF(0.0, 0.0, float(pixmap.width()), float(pixmap.height()))
        self.scene.setSceneRect(rect)
        self.bg_info_label.setText(f" {pixmap.width()} × {pixmap.height()} px ({self.bg_dpi} DPI) ")
        if fit:
            self.fit_to_view()

    def fit_to_view(self):
        if not self.bg_pixmap.isNull():
            self.view.fitInView(self.bg_item, Qt.AspectRatioMode.KeepAspectRatio)
            self.view.zoomChanged.emit(self.view.current_zoom())

    def _apply_loaded_background(self, loaded: dict, display_name: str, force_clean: bool = False):
        if force_clean:
            for m in self._all_markers():
                self.scene.removeItem(m)
            self._init_default_layers()
            self._updating_ui = True
            self.next_num_spin.setValue(1)
            self.text_edit.setPlaceholderText("")
            self.text_edit.setText(self._format_auto_number(1) if self.auto_num_cb.isChecked() else "")
            self._updating_ui = False
        elif self._all_markers():
            ans = QMessageBox.question(
                self,
                self.tr("dlg.new_bg.title"),
                self.tr("dlg.new_bg.msg"),
            )
            if ans == QMessageBox.StandardButton.Yes:
                for m in self._all_markers():
                    self.scene.removeItem(m)

        self.undo_stack.clear()
        self.undo_stack.setClean()

        self.pdf_bytes = loaded["pdf_bytes"]
        self.pdf_page_index = loaded["pdf_page_index"]
        self.pdf_rotation = 0
        self.pdf_crop_norm = None
        self.pdf_min_line_width_mm = float(loaded.get("pdf_min_line_width_mm", 0.0))
        self.bg_dpi = loaded["dpi"]
        self.source_filename = loaded["source_filename"]
        self.source_stem = loaded["source_stem"]
        self.source_dir = loaded["source_dir"]
        self.current_project_path = None
        self.bg_visible = True

        self._clear_aware_preview()
        self._set_background_pixmap(loaded["pixmap"], fit=True)
        self.refresh_layer_tree()
        self.refresh_dimensions_table()
        self.update_selected_aware_links()
        self._sync_ghost()
        self._update_window_title()
        self.run_dimension_detection(precomputed_rgb=loaded.get("_precomputed_rgb"))
        self.statusBar().showMessage(
            self.tr(
                "status.loaded",
                name=display_name,
                w=loaded["pixmap"].width(),
                h=loaded["pixmap"].height(),
                dpi=loaded["dpi"],
            )
        )

    def open_source_file(self):
        if not self._confirm_discard_changes():
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("dlg.open_src.title"),
            self.source_dir,
            self.tr("dlg.open_src.filter"),
        )
        if path:
            self.open_source_from_path(path, skip_confirm=True)

    def open_source_from_path(self, path: str, skip_confirm: bool = False, force_clean: bool = False):
        if not skip_confirm and not self._confirm_discard_changes():
            return
        try:
            default_min_lw = float(self.settings.value("ui/pdf_min_line_width_mm", 0.0))
            spec = prompt_import_options(
                path, self.loc, parent=self, default_min_line_width_mm=default_min_lw
            )
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.open.title"), self.tr("err.open.msg", err=exc))
            return
        if spec is None:
            return
        if spec.get("is_pdf"):
            self.settings.setValue("ui/pdf_min_line_width_mm", float(spec["min_line_width_mm"]))

        title = (
            self.tr("prog.title_loading_pdf", dpi=spec["dpi"])
            if spec["is_pdf"]
            else self.tr("prog.title_loading_file")
        )

        def _finish_open(loaded_img: dict):
            qimg = loaded_img.pop("qimage")
            rgb_bytes = loaded_img.pop("rgb_bytes", None)
            rgb_bpl = loaded_img.pop("rgb_bpl", 0)
            loaded = dict(loaded_img)
            loaded["pixmap"] = QPixmap.fromImage(qimg)
            if rgb_bytes is not None:
                loaded["_precomputed_rgb"] = (rgb_bytes, qimg.width(), qimg.height(), rgb_bpl)
            self._add_recent_file(path)
            self._apply_loaded_background(loaded, Path(path).name, force_clean=force_clean)

        self._run_with_progress(
            title,
            lambda cb, s=spec: load_source_image(s, progress_cb=cb),
            _finish_open,
            "err.open.title",
            "err.open.msg",
        )

    def paste_background_from_clipboard(self):
        clipboard = QApplication.clipboard()
        qimg = clipboard.image()
        if qimg.isNull():
            QMessageBox.information(self, self.tr("menu.background"), self.tr("msg.info.clip_empty"))
            return
        if not self._confirm_discard_changes():
            return

        pixmap = QPixmap.fromImage(qimg)
        loaded = {
            "pixmap": pixmap,
            "dpi": 96,
            "pdf_bytes": None,
            "pdf_page_index": 0,
            "pdf_rotation": 0,
            "pdf_crop_norm": None,
            "pdf_min_line_width_mm": 0.0,
            "source_filename": "Clipboard.png",
            "source_stem": "Clipboard",
            "source_dir": self.source_dir,
        }
        self._apply_loaded_background(loaded, "Clipboard.png")

    def save_project(self, save_as: bool = False) -> bool:
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("dlg.save_proj.title"), self.tr("msg.warn.no_bg_save"))
            return False

        path = self.current_project_path
        if save_as or not path:
            default_name = f"{self.source_stem}.bproj"
            default_path = str(Path(self.source_dir) / default_name) if self.source_dir else default_name
            path, _ = QFileDialog.getSaveFileName(
                self, self.tr("dlg.save_proj.title"), default_path, self.tr("dlg.save_proj.filter")
            )
            if not path:
                return False
            if not path.lower().endswith(".bproj"):
                path += ".bproj"

        try:
            markers_data = [m.get_state() for m in reversed(self._all_markers())]
            meta = {
                "version": 4,
                "source_filename": self.source_filename,
                "source_stem": self.source_stem,
                "bg_dpi": self.bg_dpi,
                "has_pdf": self.pdf_bytes is not None,
                "pdf_page_index": self.pdf_page_index,
                "pdf_rotation": self.pdf_rotation,
                "pdf_crop_norm": list(self.pdf_crop_norm) if self.pdf_crop_norm else None,
                "pdf_min_line_width_mm": self.pdf_min_line_width_mm,
                "layers": self.layers,
                "active_layer_id": self.active_layer_id,
                "bg_visible": self.bg_visible,
                "auto_number": {
                    "enabled": self.auto_num_cb.isChecked(),
                    "next_val": self.next_num_spin.value(),
                    "pad": self.pad_spin.value(),
                },
                "markers": markers_data,
            }
            save_bproj_archive(path, self.bg_pixmap, self.pdf_bytes, meta)

            self.current_project_path = path
            self.source_dir = str(Path(path).parent)
            self._add_recent_file(path)
            self.undo_stack.setClean()
            self._update_window_title()
            self.statusBar().showMessage(self.tr("status.proj_saved", path=path))
            return True
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.save.title"), self.tr("err.save.msg", err=exc))
            return False

    def load_project(self):
        if not self._confirm_discard_changes():
            return

        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("dlg.open_proj.title"), self.source_dir, self.tr("dlg.save_proj.filter")
        )
        if path:
            self.load_project_from_path(path, skip_confirm=True)

    def load_project_from_path(self, path: str, skip_confirm: bool = False):
        if not skip_confirm and not self._confirm_discard_changes():
            return

        def _finish_project(res):
            qimg, rgb_bytes, rgb_bpl, meta, pdf_bytes = res
            pixmap = QPixmap.fromImage(qimg)

            for m in self._all_markers():
                self.scene.removeItem(m)
            self.undo_stack.clear()
            self.undo_stack.setClean()

            self.source_stem = meta.get("source_stem") or Path(path).stem
            self.source_filename = meta.get("source_filename") or f"{self.source_stem}.png"
            self.source_dir = str(Path(path).parent)
            self.bg_dpi = int(meta.get("bg_dpi", 300))
            self.pdf_bytes = pdf_bytes
            self.pdf_page_index = int(meta.get("pdf_page_index", 0))
            self.pdf_rotation = int(meta.get("pdf_rotation", 0))
            raw_crop = meta.get("pdf_crop_norm")
            self.pdf_crop_norm = tuple(raw_crop) if raw_crop else None
            self.pdf_min_line_width_mm = float(meta.get("pdf_min_line_width_mm", 0.0))

            self.layers = meta.get("layers", [])
            if not self.layers:
                self._init_default_layers()
            else:
                self.active_layer_id = meta.get("active_layer_id", self.layers[0]["id"])
                self._expanded_layer_ids = {l["id"] for l in self.layers}
            self.bg_visible = bool(meta.get("bg_visible", True))

            auto_cfg = meta.get("auto_number", {})
            self._updating_ui = True
            self.auto_num_cb.setChecked(bool(auto_cfg.get("enabled", True)))
            self.next_num_spin.setValue(int(auto_cfg.get("next_val", 1)))
            self.pad_spin.setValue(int(auto_cfg.get("pad", 2)))
            self.text_edit.setPlaceholderText("")
            if self.auto_num_cb.isChecked():
                self.text_edit.setText(self._format_auto_number(self.next_num_spin.value()))
            self._updating_ui = False

            for m_data in meta.get("markers", []):
                item = MarkerItem()
                item.apply_state(m_data)
                self.scene.addItem(item)

            self.current_project_path = path
            self._add_recent_file(path)
            self._clear_aware_preview()
            self._set_background_pixmap(pixmap, fit=True)
            self._apply_layer_visibility()
            self.refresh_layer_tree()
            self.refresh_dimensions_table()
            self.update_selected_aware_links()
            self._sync_ghost()
            self._update_window_title()
            self.run_dimension_detection(precomputed_rgb=(rgb_bytes, qimg.width(), qimg.height(), rgb_bpl))
            self.statusBar().showMessage(self.tr("status.proj_loaded", name=Path(path).name))

        self._run_with_progress(
            self.tr("prog.title_loading_project"),
            lambda cb, p=path: load_bproj_archive_image(p, progress_cb=cb),
            _finish_project,
            "err.load.title",
            "err.load.msg",
        )

    def copy_result_to_clipboard(self):
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("act.copy_export"), self.tr("msg.warn.no_bg_clip"))
            return
        image = render_scene_to_image(
            self.scene,
            self.bg_pixmap,
            self.view.ghost_item,
            self.view.crop_item,
            self.debug_overlay,
            self.aware_overlay,
            extra_overlays=(self.raw_ocr_overlay,),
        )
        QApplication.clipboard().setImage(image)
        self.statusBar().showMessage(self.tr("status.clip_copied"))

    def export_dimensions_list(self):
        markers = sorted(self._all_markers(), key=lambda m: natural_sort_key(m.text))
        if not markers:
            QMessageBox.warning(
                self,
                self.tr("dlg.export_dims.title"),
                self.tr("msg.warn.no_dims_export"),
            )
            return

        default_name = f"{self.source_stem}_BALLOONS.xlsx"
        default_path = str(Path(self.source_dir) / default_name) if self.source_dir else default_name

        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            self.tr("dlg.export_dims.title"),
            default_path,
            self.tr("dlg.export_dims.filter"),
        )
        if not path:
            return

        ext = Path(path).suffix.lower()
        if not ext:
            if "CSV" in selected_filter:
                path += ".csv"
            else:
                path += ".xlsx"
            ext = Path(path).suffix.lower()

        layer_names = {l["id"]: l["name"] for l in self.layers}
        rows = []
        for m in markers:
            rows.append(
                {
                    "balloon": m.text,
                    "spec": m.effective_spec(),
                    "is_custom": bool(m.dim_spec_custom),
                    "nominal": m.dim_nominal,
                    "tol_upper": m.dim_tol_upper,
                    "tol_lower": m.dim_tol_lower,
                    "zone": m.dim_zone,
                    "kind": m.dim_kind or "manual",
                    "source": m.dim_source or "manual",
                    "confidence": round(float(m.dim_confidence), 4),
                    "x": round(float(m.pos().x()), 2),
                    "y": round(float(m.pos().y()), 2),
                    "layer": layer_names.get(m.layer_id, ""),
                    "raw_text": m.dim_raw_text,
                    "rect": list(m.dim_rect) if m.dim_rect is not None else None,
                }
            )

        try:
            if ext == ".csv":
                export_dimensions_csv(path, rows)
            else:
                export_dimensions_xlsx(path, rows)
            self.statusBar().showMessage(
                self.tr("status.dims_exported", count=len(rows), path=path)
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                self.tr("err.export_dims.title"),
                self.tr("err.export_dims.msg", err=exc),
            )

    def export_document(self):
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("dlg.export.title"), self.tr("msg.warn.no_bg_export"))
            return

        default_name = f"{self.source_stem}_DIMS.png"
        default_path = str(Path(self.source_dir) / default_name) if self.source_dir else default_name

        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            self.tr("dlg.export.title"),
            default_path,
            self.tr("dlg.export.filter"),
        )
        if not path:
            return

        ext = Path(path).suffix.lower()
        if not ext:
            if "TIFF" in selected_filter:
                path += ".tif"
            elif "JPEG" in selected_filter:
                path += ".jpg"
            elif "PDF" in selected_filter:
                path += ".pdf"
            else:
                path += ".png"
            ext = Path(path).suffix.lower()

        try:
            export_scene_to_file(
                self.scene,
                self.bg_pixmap,
                self.bg_dpi,
                path,
                ext,
                self.view.ghost_item,
                self.view.crop_item,
                self.debug_overlay,
                self.aware_overlay,
                extra_overlays=(self.raw_ocr_overlay,),
            )
            self.statusBar().showMessage(self.tr("status.export_done", path=path))
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.export.title"), self.tr("err.export.msg", err=exc))

    def open_repository_url(self):
        QDesktopServices.openUrl(QUrl(APP_REPO_URL))

    def check_for_updates(self):
        if self._update_worker is not None and self._update_worker.isRunning():
            return
        self.act_check_updates.setEnabled(False)
        self.statusBar().showMessage(self.tr("update.checking"))
        worker = UpdateCheckWorker(self)
        worker.finishedCheck.connect(self._on_update_check_finished)
        worker.finished.connect(worker.deleteLater)
        self._update_worker = worker
        worker.start()

    def _on_update_check_finished(self, result: dict):
        self._update_worker = None
        self.act_check_updates.setEnabled(True)
        self.statusBar().clearMessage()

        status = result.get("status")
        if status == "update":
            latest = str(result.get("latest", ""))
            current = str(result.get("current", ""))
            url = str(result.get("url") or APP_RELEASES_URL)
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Information)
            box.setWindowTitle(self.tr("update.title"))
            box.setText(self.tr("update.available", latest=latest, current=current))
            btn_open = box.addButton(self.tr("update.open_release"), QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Close)
            box.exec()
            if box.clickedButton() is btn_open:
                QDesktopServices.openUrl(QUrl(url))
        elif status == "up_to_date":
            current = str(result.get("current", ""))
            QMessageBox.information(
                self,
                self.tr("update.title"),
                self.tr("update.up_to_date", current=current),
            )
        else:
            err = str(result.get("error", "Unknown error"))
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(self.tr("update.title"))
            box.setText(self.tr("update.error", err=err))
            btn_open = box.addButton(self.tr("update.open_release"), QMessageBox.ButtonRole.ActionRole)
            box.addButton(QMessageBox.StandardButton.Close)
            box.exec()
            if box.clickedButton() is btn_open:
                QDesktopServices.openUrl(QUrl(APP_RELEASES_URL))

    def show_about_dialog(self):
        icon = QApplication.instance().windowIcon() if QApplication.instance() else create_direction_icon(135, QColor("#E51C23"), QColor("#FFFFFF"))
        dlg = AboutDialog(self.loc, icon, parent=self)
        dlg.exec()
