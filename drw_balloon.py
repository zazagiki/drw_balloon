import copy
import io
import json
import math
import re
import sys
import uuid
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image
from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QIODevice,
    QLocale,
    QMarginsF,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSettings,
    QSize,
    QSizeF,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPageSize,
    QPalette,
    QPdfWriter,
    QPen,
    QPixmap,
    QTransform,
    QUndoCommand,
    QUndoStack,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionGraphicsItem,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)


ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]
MAX_RECENT_FILES = 10
SUPPORTED_DROP_EXTS = {".pdf", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".bproj"}


DEFAULT_LOCALES: dict[str, dict] = {
    "cs": {
        "_meta": {"name": "Čeština"},
        "app.title": "Editor pozicových značek",
        "window.untitled": "Bez názvu",
        "window.no_bg": "Žádný podklad",
        "window.bg_prefix": "Podklad",
        "menu.file": "&Soubor",
        "menu.recent": "Poslední soubory",
        "menu.edit": "Ú&pravy",
        "menu.align": "Zarovnat",
        "menu.view": "&Zobrazení",
        "menu.language": "Jazyk (Language)",
        "menu.theme": "Barevný motiv",
        "theme.system": "Systémový",
        "theme.light": "Světlý (Light)",
        "theme.dark_grey": "Tmavě šedý (Dark Grey)",
        "menu.background": "&Podklad",
        "menu.layers": "&Vrstvy",
        "act.new_proj": "Nový projekt",
        "act.open": "Otevřít výkres...",
        "act.paste_bg": "Vložit podklad ze schránky",
        "act.open_proj": "Otevřít projekt (.bproj)...",
        "act.save_proj": "Uložit projekt",
        "act.save_proj_as": "Uložit projekt jako...",
        "act.export": "Exportovat výsledný výkres...",
        "act.copy_export": "Kopírovat výsledný výkres do schránky",
        "act.exit": "Ukončit",
        "act.undo": "Zpět",
        "act.redo": "Znovu",
        "act.select_all": "Vybrat všechny značky",
        "act.duplicate": "Duplikovat vybrané",
        "act.align_left": "Zarovnat doleva",
        "act.align_right": "Zarovnat doprava",
        "act.align_top": "Zarovnat nahoru",
        "act.align_bottom": "Zarovnat dolů",
        "act.dist_h": "Rozmístit vodorovně",
        "act.dist_v": "Rozmístit svisle",
        "act.delete": "Smazat vybrané",
        "act.mode_place": "Vkládat (P)",
        "act.mode_select": "Výběr (V)",
        "act.mode_crop": "Ořez (C)",
        "act.zoom_in": "Přiblížit",
        "act.zoom_out": "Oddálit",
        "act.zoom_100": "Skutečná velikost (100 %)",
        "act.fit": "Přizpůsobit oknu",
        "act.replace_bg": "Nahradit pozadí (nová revize)...",
        "act.rot_cw": "Otočit o 90° doprava",
        "act.rot_ccw": "Otočit o 90° doleva",
        "act.rot_180": "Otočit o 180°",
        "act.crop_bg": "Oříznout podklad...",
        "act.change_dpi": "Změnit DPI / rozlišení podkladu...",
        "act.new_layer": "Nová vrstva...",
        "act.show_all_layers": "Zobrazit všechny vrstvy",
        "act.hide_other_layers": "Skrýt ostatní vrstvy",
        "tb.title": "Hlavní lišta",
        "tb.zoom_out": "Zoom -",
        "tb.zoom_100": "100 %",
        "tb.fit": "Přizpůsobit",
        "tb.zoom_in": "Zoom +",
        "tb.no_bg": "Bez podkladu",
        "tip.mode_place": "Vkládat značky kliknutím (P) | Podržením Ctrl vyberete a upravíte stávající značku",
        "tip.mode_select": "Výběr a hromadná úprava značek (V)",
        "tip.mode_crop": "Oříznout podkladový výkres (C)",
        "tip.align_left": "Zarovnat středy kruhů vybraných značek doleva",
        "tip.align_right": "Zarovnat středy kruhů vybraných značek doprava",
        "tip.align_top": "Zarovnat středy kruhů vybraných značek nahoru",
        "tip.align_bottom": "Zarovnat středy kruhů vybraných značek dolů",
        "tip.pad": "Počet cifer (např. 2 -> 01, 3 -> 001)",
        "tip.layer_tree": "Rozbalením vrstvy zobrazíte značky | Klik na značku = vybrat a vycentrovat | Přetažením přesunete značku do jiné vrstvy",
        "dock.title": "Vlastnosti a vrstvy",
        "dock.grp_text": "Text a automatické číslování",
        "dock.marker_text": "Text značky:",
        "dock.auto_num": "Automaticky navyšovat číslo",
        "dock.next_num": "Další číslo:",
        "dock.pad": "Počet cifer (nuly):",
        "dock.grp_style": "Velikost, tvar a barvy",
        "dock.diameter": "Průměr kruhu:",
        "dock.angle_label": "Směr šipky (zkratka R) / střed = bez šipky:",
        "dock.color_border": "Šipka",
        "dock.color_fill": "Výplň",
        "dock.color_text": "Text",
        "dock.grp_layers": "Vrstvy a seznam značek",
        "dock.btn_add_layer": "+ Vrstva",
        "dock.btn_del_layer": "- Smazat",
        "dock.btn_show_all": "Zobrazit vše",
        "dock.diff_values": "různé hodnoty",
        "compass.225": "Šipka vlevo nahoru (225°)",
        "compass.270": "Šipka nahoru (270°)",
        "compass.315": "Šipka vpravo nahoru (315°)",
        "compass.180": "Šipka vlevo (180°)",
        "compass.none": "Pouze kruh bez šipky (neaktivuje se klávesou R)",
        "compass.0": "Šipka vpravo (0°)",
        "compass.135": "Šipka vlevo dolů (135°)",
        "compass.90": "Šipka dolů (90°)",
        "compass.45": "Šipka vpravo dolů (45°)",
        "tree.no_text": "(bez textu)",
        "tree.bg_layer": "[Pozadí - výkres]",
        "layer.default_name": "Značky {n}",
        "cmd.add_marker": "Vložit značku ({text})",
        "cmd.delete_markers": "Smazat značky ({count})",
        "cmd.move_markers": "Posunout značky",
        "cmd.edit_markers": "Upravit vlastnosti značek",
        "cmd.replace_bg": "Nahradit pozadí ({name})",
        "cmd.rotate_bg": "Otočit podklad ({deg}°)",
        "cmd.crop_bg": "Oříznout podklad",
        "cmd.change_dpi": "Změnit DPI na {dpi}",
        "dlg.import.title": "Nastavení importu souboru",
        "dlg.import.page": "Stránka (1 – {total}):",
        "dlg.import.dpi": "Rozlišení PDF:",
        "dlg.dpi.title": "Změna DPI / rozlišení podkladu",
        "dlg.dpi.type": "Typ podkladu:",
        "dlg.dpi.type_pdf": "Vektorové PDF (bezztrátový přepočet)",
        "dlg.dpi.type_raster": "Rastrový obrázek",
        "dlg.dpi.cur_size": "Aktuální rozměry:",
        "dlg.dpi.new_dpi": "Nové DPI:",
        "dlg.dpi.new_size": "Nové rozměry:",
        "dlg.dpi.scale_markers": "Přepočítat i velikost (průměr) značek podle poměru DPI",
        "dlg.color.title": "Vyberte barvu",
        "dlg.edit_text.title": "Upravit text značky",
        "dlg.edit_text.label": "Text:",
        "dlg.new_layer.title": "Nová vrstva",
        "dlg.new_layer.label": "Název vrstvy:",
        "dlg.rename_layer.title": "Přejmenovat vrstvu",
        "dlg.rename_layer.label": "Název vrstvy:",
        "dlg.del_layer.min_title": "Vrstvy",
        "dlg.del_layer.min_msg": "Musí zůstat alespoň jedna vrstva značek.",
        "dlg.del_layer.confirm_title": "Smazat vrstvu",
        "dlg.del_layer.confirm_msg": "Vrstva obsahuje {count} značek. Opravdu ji smazat včetně značek?",
        "dlg.discard.title": "Neuložené změny",
        "dlg.discard.msg": "Projekt obsahuje neuložené změny. Chcete je před pokračováním uložit?",
        "dlg.discard.save": "Uložit",
        "dlg.discard.discard": "Zahodit",
        "dlg.discard.cancel": "Zrušit",
        "dlg.drop.title": "Vložený soubor podkladu",
        "dlg.drop.msg": "Soubor: {name}\n\nChcete nahradit stávající podklad (zachovat značky), nebo vytvořit nový čistý projekt?",
        "dlg.drop.replace": "Nahradit pozadí",
        "dlg.drop.new": "Vytvořit nový",
        "dlg.drop.cancel": "Zrušit",
        "dlg.new_bg.title": "Nový podklad",
        "dlg.new_bg.msg": "Chcete smazat stávající značky na plátně?\n(Zvolte 'Ne' pro zachování značek nad novým podkladem.)",
        "dlg.aspect.title": "Rozdílný poměr stran",
        "dlg.aspect.msg": "Nový výkres má jiný poměr stran ({nw}×{nh} px) než původní ({ow}×{oh} px).\nJak chcete přepočítat pozice značek?",
        "dlg.aspect.stretch": "Relativně k novým rozměrům",
        "dlg.aspect.uniform": "Jednotné měřítko (podle šířky)",
        "dlg.aspect.cancel": "Zrušit",
        "dlg.save_proj.title": "Uložit projekt",
        "dlg.save_proj.filter": "Projekt značek (*.bproj)",
        "dlg.open_proj.title": "Otevřít projekt",
        "dlg.open_src.title": "Otevřít výkres",
        "dlg.open_src.filter": "Podporované soubory (*.pdf *.png *.tif *.tiff *.jpg *.jpeg *.bmp);;Všechny soubory (*.*)",
        "dlg.replace_bg.title": "Nahradit podkladový výkres",
        "dlg.export.title": "Exportovat výsledný výkres",
        "dlg.export.filter": "PNG obrázek (*.png);;TIFF obrázek (*.tif *.tiff);;JPEG obrázek (*.jpg);;PDF dokument (*.pdf)",
        "msg.warn.no_bg_crop": "Nejprve otevřete podkladový výkres.",
        "msg.warn.no_bg_rot": "Nejprve otevřete podkladový výkres.",
        "msg.warn.crop_small": "Vybraný výřez je příliš malý.",
        "msg.warn.no_bg_dpi": "Nejprve otevřete podkladový výkres.",
        "msg.warn.no_bg_save": "Nejprve otevřete podkladový výkres.",
        "msg.warn.no_bg_export": "Nejprve otevřete podkladový výkres.",
        "msg.warn.no_bg_clip": "Nejprve otevřete podkladový výkres.",
        "msg.warn.unsupported_drop": "Nepodporovaný formát souboru:\n{name}",
        "msg.info.clip_empty": "Ve schránce není žádný obrázek.",
        "msg.warn.recent_missing": "Soubor již neexistuje:\n{path}",
        "err.open.title": "Chyba při otevírání",
        "err.open.msg": "Soubor se nepodařilo načíst:\n{err}",
        "err.dpi.title": "Chyba změny DPI",
        "err.dpi.msg": "Nepodařilo se přepočítat podklad:\n{err}",
        "err.save.title": "Chyba ukládání",
        "err.save.msg": "Projekt se nepodařilo uložit:\n{err}",
        "err.load.title": "Chyba načítání",
        "err.load.msg": "Projekt se nepodařilo otevřít:\n{err}",
        "err.export.title": "Chyba exportu",
        "err.export.msg": "Soubor se nepodařilo exportovat:\n{err}",
        "recent.empty": "(Žádné nedávné soubory)",
        "recent.clear": "Vymazat historii",
        "status.ready": "Připraveno. Otevřete nebo přetáhněte PDF/PNG/TIF/JPG (Ctrl+O), vložte ze schránky (Ctrl+V) nebo otevřete .bproj.",
        "status.new_proj": "Nový čistý projekt připraven.",
        "status.mode_place": "Režim vkládání (P): kliknutím vložíte značku | Ctrl + klik = výběr a úpravy | R = otočit šipku o 45°",
        "status.mode_select": "Režim výběru (V): označte jednu nebo více značek pro hromadné úpravy | Dvojklik = úprava textu",
        "status.mode_crop": "Ořez podkladu (C): upravte nebo nakreslete výřez | Enter = Potvrdit ořez | Esc = Zrušit",
        "status.crop_cancelled": "Ořez zrušen.",
        "status.bg_replaced": "Pozadí nahrazeno: {name} ({w} × {h} px, {dpi} DPI)",
        "status.loaded": "Načteno: {name} ({w} × {h} px, {dpi} DPI)",
        "status.proj_saved": "Projekt uložen: {path}",
        "status.proj_loaded": "Projekt načten: {name}",
        "status.clip_copied": "Výsledný výkres se značkami zkopírován do schránky.",
        "status.export_done": "Export dokončen: {path}",
    },
    "en": {
        "_meta": {"name": "English"},
        "app.title": "Drawing Ballooning Editor",
        "window.untitled": "Untitled",
        "window.no_bg": "No background",
        "window.bg_prefix": "Background",
        "menu.file": "&File",
        "menu.recent": "Recent Files",
        "menu.edit": "&Edit",
        "menu.align": "Align",
        "menu.view": "&View",
        "menu.language": "Language",
        "menu.theme": "Color Theme",
        "theme.system": "System",
        "theme.light": "Light",
        "theme.dark_grey": "Dark Grey",
        "menu.background": "&Background",
        "menu.layers": "&Layers",
        "act.new_proj": "New Project",
        "act.open": "Open Drawing...",
        "act.paste_bg": "Paste Background from Clipboard",
        "act.open_proj": "Open Project (.bproj)...",
        "act.save_proj": "Save Project",
        "act.save_proj_as": "Save Project As...",
        "act.export": "Export Ballooned Drawing...",
        "act.copy_export": "Copy Ballooned Drawing to Clipboard",
        "act.exit": "Exit",
        "act.undo": "Undo",
        "act.redo": "Redo",
        "act.select_all": "Select All Balloons",
        "act.duplicate": "Duplicate Selected",
        "act.align_left": "Align Left",
        "act.align_right": "Align Right",
        "act.align_top": "Align Top",
        "act.align_bottom": "Align Bottom",
        "act.dist_h": "Distribute Horizontally",
        "act.dist_v": "Distribute Vertically",
        "act.delete": "Delete Selected",
        "act.mode_place": "Place Balloons (P)",
        "act.mode_select": "Select (V)",
        "act.mode_crop": "Crop (C)",
        "act.zoom_in": "Zoom In",
        "act.zoom_out": "Zoom Out",
        "act.zoom_100": "Actual Size (100%)",
        "act.fit": "Fit to Window",
        "act.replace_bg": "Replace Background (New Revision)...",
        "act.rot_cw": "Rotate 90° Clockwise",
        "act.rot_ccw": "Rotate 90° Counter-Clockwise",
        "act.rot_180": "Rotate 180°",
        "act.crop_bg": "Crop Background...",
        "act.change_dpi": "Change Background DPI / Resolution...",
        "act.new_layer": "New Layer...",
        "act.show_all_layers": "Show All Layers",
        "act.hide_other_layers": "Hide Other Layers",
        "tb.title": "Main Toolbar",
        "tb.zoom_out": "Zoom -",
        "tb.zoom_100": "100%",
        "tb.fit": "Fit",
        "tb.zoom_in": "Zoom +",
        "tb.no_bg": "No background",
        "tip.mode_place": "Place balloons on click (P) | Hold Ctrl and click to select & edit existing balloons",
        "tip.mode_select": "Select and batch-edit balloons (V)",
        "tip.mode_crop": "Crop background drawing (C)",
        "tip.align_left": "Align circle centers of selected balloons to the left",
        "tip.align_right": "Align circle centers of selected balloons to the right",
        "tip.align_top": "Align circle centers of selected balloons to the top",
        "tip.align_bottom": "Align circle centers of selected balloons to the bottom",
        "tip.pad": "Minimum digits (e.g. 2 -> 01, 3 -> 001)",
        "tip.layer_tree": "Expand layer to list balloons | Click balloon to select & center | Drag balloon to move between layers",
        "dock.title": "Properties & Layers",
        "dock.grp_text": "Text & Auto-Numbering",
        "dock.marker_text": "Balloon text:",
        "dock.auto_num": "Auto-increment number",
        "dock.next_num": "Next number:",
        "dock.pad": "Zero padding (digits):",
        "dock.grp_style": "Size, Shape & Colors",
        "dock.diameter": "Circle diameter:",
        "dock.angle_label": "Arrow direction (R key) / center = circle only:",
        "dock.color_border": "Arrow",
        "dock.color_fill": "Fill",
        "dock.color_text": "Text",
        "dock.grp_layers": "Layers & Balloon List",
        "dock.btn_add_layer": "+ Layer",
        "dock.btn_del_layer": "- Delete",
        "dock.btn_show_all": "Show All",
        "dock.diff_values": "multiple values",
        "compass.225": "Arrow Top-Left (225°)",
        "compass.270": "Arrow Up (270°)",
        "compass.315": "Arrow Top-Right (315°)",
        "compass.180": "Arrow Left (180°)",
        "compass.none": "Circle only without arrow (not toggled by R key)",
        "compass.0": "Arrow Right (0°)",
        "compass.135": "Arrow Bottom-Left (135°)",
        "compass.90": "Arrow Down (90°)",
        "compass.45": "Arrow Bottom-Right (45°)",
        "tree.no_text": "(empty)",
        "tree.bg_layer": "[Background - Drawing]",
        "layer.default_name": "Balloons {n}",
        "cmd.add_marker": "Place balloon ({text})",
        "cmd.delete_markers": "Delete balloons ({count})",
        "cmd.move_markers": "Move balloons",
        "cmd.edit_markers": "Edit balloon properties",
        "cmd.replace_bg": "Replace background ({name})",
        "cmd.rotate_bg": "Rotate background ({deg}°)",
        "cmd.crop_bg": "Crop background",
        "cmd.change_dpi": "Change DPI to {dpi}",
        "dlg.import.title": "File Import Settings",
        "dlg.import.page": "Page (1 – {total}):",
        "dlg.import.dpi": "PDF Resolution:",
        "dlg.dpi.title": "Change Background DPI / Resolution",
        "dlg.dpi.type": "Source type:",
        "dlg.dpi.type_pdf": "Vector PDF (lossless re-render)",
        "dlg.dpi.type_raster": "Raster image",
        "dlg.dpi.cur_size": "Current dimensions:",
        "dlg.dpi.new_dpi": "New DPI:",
        "dlg.dpi.new_size": "New dimensions:",
        "dlg.dpi.scale_markers": "Also scale balloon diameters proportionally to DPI ratio",
        "dlg.color.title": "Select Color",
        "dlg.edit_text.title": "Edit Balloon Text",
        "dlg.edit_text.label": "Text:",
        "dlg.new_layer.title": "New Layer",
        "dlg.new_layer.label": "Layer name:",
        "dlg.rename_layer.title": "Rename Layer",
        "dlg.rename_layer.label": "Layer name:",
        "dlg.del_layer.min_title": "Layers",
        "dlg.del_layer.min_msg": "At least one balloon layer must remain.",
        "dlg.del_layer.confirm_title": "Delete Layer",
        "dlg.del_layer.confirm_msg": "Layer contains {count} balloons. Delete layer including its balloons?",
        "dlg.discard.title": "Unsaved Changes",
        "dlg.discard.msg": "The project has unsaved changes. Save before continuing?",
        "dlg.discard.save": "Save",
        "dlg.discard.discard": "Discard",
        "dlg.discard.cancel": "Cancel",
        "dlg.drop.title": "Dropped Background File",
        "dlg.drop.msg": "File: {name}\n\nDo you want to replace the current background (keep balloons), or create a new project?",
        "dlg.drop.replace": "Replace Background",
        "dlg.drop.new": "Create New",
        "dlg.drop.cancel": "Cancel",
        "dlg.new_bg.title": "New Background",
        "dlg.new_bg.msg": "Remove existing balloons from the canvas?\n(Choose 'No' to keep existing balloons over the new drawing.)",
        "dlg.aspect.title": "Aspect Ratio Mismatch",
        "dlg.aspect.msg": "The new drawing has a different aspect ratio ({nw}×{nh} px) than the original ({ow}×{oh} px).\nHow should balloon positions be recalculated?",
        "dlg.aspect.stretch": "Relative to new dimensions",
        "dlg.aspect.uniform": "Uniform scale (by width)",
        "dlg.aspect.cancel": "Cancel",
        "dlg.save_proj.title": "Save Project",
        "dlg.save_proj.filter": "Ballooning Project (*.bproj)",
        "dlg.open_proj.title": "Open Project",
        "dlg.open_src.title": "Open Drawing",
        "dlg.open_src.filter": "Supported files (*.pdf *.png *.tif *.tiff *.jpg *.jpeg *.bmp);;All files (*.*)",
        "dlg.replace_bg.title": "Replace Background Drawing",
        "dlg.export.title": "Export Ballooned Drawing",
        "dlg.export.filter": "PNG Image (*.png);;TIFF Image (*.tif *.tiff);;JPEG Image (*.jpg);;PDF Document (*.pdf)",
        "msg.warn.no_bg_crop": "Open a background drawing first.",
        "msg.warn.no_bg_rot": "Open a background drawing first.",
        "msg.warn.crop_small": "Selected crop region is too small.",
        "msg.warn.no_bg_dpi": "Open a background drawing first.",
        "msg.warn.no_bg_save": "Open a background drawing first.",
        "msg.warn.no_bg_export": "Open a background drawing first.",
        "msg.warn.no_bg_clip": "Open a background drawing first.",
        "msg.warn.unsupported_drop": "Unsupported file format:\n{name}",
        "msg.info.clip_empty": "Clipboard does not contain an image.",
        "msg.warn.recent_missing": "File no longer exists:\n{path}",
        "err.open.title": "Open Error",
        "err.open.msg": "Failed to load file:\n{err}",
        "err.dpi.title": "DPI Change Error",
        "err.dpi.msg": "Failed to recalculate background:\n{err}",
        "err.save.title": "Save Error",
        "err.save.msg": "Failed to save project:\n{err}",
        "err.load.title": "Load Error",
        "err.load.msg": "Failed to open project:\n{err}",
        "err.export.title": "Export Error",
        "err.export.msg": "Failed to export file:\n{err}",
        "recent.empty": "(No recent files)",
        "recent.clear": "Clear History",
        "status.ready": "Ready. Open or drag & drop PDF/PNG/TIF/JPG (Ctrl+O), paste from clipboard (Ctrl+V), or open .bproj.",
        "status.new_proj": "New blank project ready.",
        "status.mode_place": "Place mode (P): click to place balloon | Ctrl + click = select & edit | R = rotate arrow 45°",
        "status.mode_select": "Select mode (V): select one or more balloons for batch editing | Double-click = edit text",
        "status.mode_crop": "Crop background (C): adjust or draw crop box | Enter = Confirm | Esc = Cancel",
        "status.crop_cancelled": "Crop cancelled.",
        "status.bg_replaced": "Background replaced: {name} ({w} × {h} px, {dpi} DPI)",
        "status.loaded": "Loaded: {name} ({w} × {h} px, {dpi} DPI)",
        "status.proj_saved": "Project saved: {path}",
        "status.proj_loaded": "Project loaded: {name}",
        "status.clip_copied": "Ballooned drawing copied to clipboard.",
        "status.export_done": "Export completed: {path}",
    },
    "de": {
        "_meta": {"name": "Deutsch"},
        "app.title": "Prüfmerkmals-Editor",
        "window.untitled": "Unbenannt",
        "window.no_bg": "Kein Hintergrund",
        "window.bg_prefix": "Hintergrund",
        "menu.file": "&Datei",
        "menu.recent": "Zuletzt verwendete Dateien",
        "menu.edit": "&Bearbeiten",
        "menu.align": "Ausrichten",
        "menu.view": "&Ansicht",
        "menu.language": "Sprache (Language)",
        "menu.theme": "Farbschema",
        "theme.system": "System",
        "theme.light": "Hell (Light)",
        "theme.dark_grey": "Dunkelgrau (Dark Grey)",
        "menu.background": "&Hintergrund",
        "menu.layers": "&Ebenen",
        "act.new_proj": "Neues Projekt",
        "act.open": "Zeichnung öffnen...",
        "act.paste_bg": "Hintergrund aus Zwischenablage einfügen",
        "act.open_proj": "Projekt öffnen (.bproj)...",
        "act.save_proj": "Projekt speichern",
        "act.save_proj_as": "Projekt speichern unter...",
        "act.export": "Ergebniszeichnung exportieren...",
        "act.copy_export": "Ergebniszeichnung in Zwischenablage kopieren",
        "act.exit": "Beenden",
        "act.undo": "Rückgängig",
        "act.redo": "Wiederholen",
        "act.select_all": "Alle Prüfmerkmale auswählen",
        "act.duplicate": "Ausgewählte duplizieren",
        "act.align_left": "Linksbündig ausrichten",
        "act.align_right": "Rechtsbündig ausrichten",
        "act.align_top": "Oben ausrichten",
        "act.align_bottom": "Unten ausrichten",
        "act.dist_h": "Horizontal verteilen",
        "act.dist_v": "Vertikal verteilen",
        "act.delete": "Ausgewählte löschen",
        "act.mode_place": "Setzen (P)",
        "act.mode_select": "Auswahl (V)",
        "act.mode_crop": "Zuschneiden (C)",
        "act.zoom_in": "Vergrößern",
        "act.zoom_out": "Verkleinern",
        "act.zoom_100": "Originalgröße (100 %)",
        "act.fit": "An Fenster anpassen",
        "act.replace_bg": "Hintergrund ersetzen (neue Revision)...",
        "act.rot_cw": "Um 90° im Uhrzeigersinn drehen",
        "act.rot_ccw": "Um 90° gegen den Uhrzeigersinn drehen",
        "act.rot_180": "Um 180° drehen",
        "act.crop_bg": "Hintergrund zuschneiden...",
        "act.change_dpi": "DPI / Auflösung des Hintergrunds ändern...",
        "act.new_layer": "Neue Ebene...",
        "act.show_all_layers": "Alle Ebenen anzeigen",
        "act.hide_other_layers": "Andere Ebenen ausblenden",
        "tb.title": "Hauptsymbolleiste",
        "tb.zoom_out": "Zoom -",
        "tb.zoom_100": "100 %",
        "tb.fit": "Anpassen",
        "tb.zoom_in": "Zoom +",
        "tb.no_bg": "Kein Hintergrund",
        "tip.mode_place": "Prüfmerkmale per Klick setzen (P) | Strg gedrückt halten und klicken zum Auswählen & Bearbeiten",
        "tip.mode_select": "Prüfmerkmale auswählen und gemeinsam bearbeiten (V)",
        "tip.mode_crop": "Hintergrundzeichnung zuschneiden (C)",
        "tip.align_left": "Kreismittelpunkte ausgewählter Prüfmerkmale linksbündig ausrichten",
        "tip.align_right": "Kreismittelpunkte ausgewählter Prüfmerkmale rechtsbündig ausrichten",
        "tip.align_top": "Kreismittelpunkte ausgewählter Prüfmerkmale oben ausrichten",
        "tip.align_bottom": "Kreismittelpunkte ausgewählter Prüfmerkmale unten ausrichten",
        "tip.pad": "Stellenanzahl (z. B. 2 -> 01, 3 -> 001)",
        "tip.layer_tree": "Ebene aufklappen für Prüfmerkmalsliste | Klick = auswählen & zentrieren | Ziehen = Ebene wechseln",
        "dock.title": "Eigenschaften & Ebenen",
        "dock.grp_text": "Text & automatische Nummerierung",
        "dock.marker_text": "Text des Prüfmerkmals:",
        "dock.auto_num": "Nummer automatisch hochzählen",
        "dock.next_num": "Nächste Nummer:",
        "dock.pad": "Stellenanzahl (Nullen):",
        "dock.grp_style": "Größe, Form & Farben",
        "dock.diameter": "Kreisdurchmesser:",
        "dock.angle_label": "Pfeilrichtung (Taste R) / Mitte = ohne Pfeil:",
        "dock.color_border": "Pfeil",
        "dock.color_fill": "Füllung",
        "dock.color_text": "Text",
        "dock.grp_layers": "Ebenen & Prüfmerkmalsliste",
        "dock.btn_add_layer": "+ Ebene",
        "dock.btn_del_layer": "- Löschen",
        "dock.btn_show_all": "Alle anzeigen",
        "dock.diff_values": "unterschiedliche Werte",
        "compass.225": "Pfeil oben links (225°)",
        "compass.270": "Pfeil oben (270°)",
        "compass.315": "Pfeil oben rechts (315°)",
        "compass.180": "Pfeil links (180°)",
        "compass.none": "Nur Kreis ohne Pfeil (wird nicht über Taste R aktiviert)",
        "compass.0": "Pfeil rechts (0°)",
        "compass.135": "Pfeil unten links (135°)",
        "compass.90": "Pfeil unten (90°)",
        "compass.45": "Pfeil unten rechts (45°)",
        "tree.no_text": "(ohne Text)",
        "tree.bg_layer": "[Hintergrund - Zeichnung]",
        "layer.default_name": "Prüfmerkmale {n}",
        "cmd.add_marker": "Prüfmerkmal setzen ({text})",
        "cmd.delete_markers": "Prüfmerkmale löschen ({count})",
        "cmd.move_markers": "Prüfmerkmale verschieben",
        "cmd.edit_markers": "Eigenschaften bearbeiten",
        "cmd.replace_bg": "Hintergrund ersetzen ({name})",
        "cmd.rotate_bg": "Hintergrund drehen ({deg}°)",
        "cmd.crop_bg": "Hintergrund zuschneiden",
        "cmd.change_dpi": "DPI auf {dpi} ändern",
        "dlg.import.title": "Dateiimport-Einstellungen",
        "dlg.import.page": "Seite (1 – {total}):",
        "dlg.import.dpi": "PDF-Auflösung:",
        "dlg.dpi.title": "DPI / Auflösung des Hintergrunds ändern",
        "dlg.dpi.type": "Quellentyp:",
        "dlg.dpi.type_pdf": "Vektor-PDF (verlustfreie Neuberechnung)",
        "dlg.dpi.type_raster": "Rasterbild",
        "dlg.dpi.cur_size": "Aktuelle Abmessungen:",
        "dlg.dpi.new_dpi": "Neue DPI:",
        "dlg.dpi.new_size": "Neue Abmessungen:",
        "dlg.dpi.scale_markers": "Durchmesser der Prüfmerkmale proportional zum DPI-Verhältnis skalieren",
        "dlg.color.title": "Farbe auswählen",
        "dlg.edit_text.title": "Text des Prüfmerkmals bearbeiten",
        "dlg.edit_text.label": "Text:",
        "dlg.new_layer.title": "Neue Ebene",
        "dlg.new_layer.label": "Ebenenname:",
        "dlg.rename_layer.title": "Ebene umbenennen",
        "dlg.rename_layer.label": "Ebenenname:",
        "dlg.del_layer.min_title": "Ebenen",
        "dlg.del_layer.min_msg": "Es muss mindestens eine Prüfmerkmalsebene erhalten bleiben.",
        "dlg.del_layer.confirm_title": "Ebene löschen",
        "dlg.del_layer.confirm_msg": "Die Ebene enthält {count} Prüfmerkmale. Ebene einschließlich Prüfmerkmale löschen?",
        "dlg.discard.title": "Ungespeicherte Änderungen",
        "dlg.discard.msg": "Das Projekt enthält ungespeicherte Änderungen. Vor dem Fortfahren speichern?",
        "dlg.discard.save": "Speichern",
        "dlg.discard.discard": "Verwerfen",
        "dlg.discard.cancel": "Abbrechen",
        "dlg.drop.title": "Abgelegte Hintergrunddatei",
        "dlg.drop.msg": "Datei: {name}\n\nMöchten Sie den aktuellen Hintergrund ersetzen (Prüfmerkmale beibehalten) oder ein neues Projekt erstellen?",
        "dlg.drop.replace": "Hintergrund ersetzen",
        "dlg.drop.new": "Neu erstellen",
        "dlg.drop.cancel": "Abbrechen",
        "dlg.new_bg.title": "Neuer Hintergrund",
        "dlg.new_bg.msg": "Vorhandene Prüfmerkmale auf der Zeichenfläche löschen?\n('Nein' wählen, um Prüfmerkmale über der neuen Zeichnung beizubehalten.)",
        "dlg.aspect.title": "Abweichendes Seitenverhältnis",
        "dlg.aspect.msg": "Die neue Zeichnung hat ein anderes Seitenverhältnis ({nw}×{nh} px) als das Original ({ow}×{oh} px).\nWie sollen die Positionen der Prüfmerkmale neu berechnet werden?",
        "dlg.aspect.stretch": "Relativ zu den neuen Abmessungen",
        "dlg.aspect.uniform": "Einheitlicher Maßstab (nach Breite)",
        "dlg.aspect.cancel": "Abbrechen",
        "dlg.save_proj.title": "Projekt speichern",
        "dlg.save_proj.filter": "Prüfmerkmals-Projekt (*.bproj)",
        "dlg.open_proj.title": "Projekt öffnen",
        "dlg.open_src.title": "Zeichnung öffnen",
        "dlg.open_src.filter": "Unterstützte Dateien (*.pdf *.png *.tif *.tiff *.jpg *.jpeg *.bmp);;Alle Dateien (*.*)",
        "dlg.replace_bg.title": "Hintergrundzeichnung ersetzen",
        "dlg.export.title": "Ergebniszeichnung exportieren",
        "dlg.export.filter": "PNG-Bild (*.png);;TIFF-Bild (*.tif *.tiff);;JPEG-Bild (*.jpg);;PDF-Dokument (*.pdf)",
        "msg.warn.no_bg_crop": "Bitte öffnen Sie zuerst eine Hintergrundzeichnung.",
        "msg.warn.no_bg_rot": "Bitte öffnen Sie zuerst eine Hintergrundzeichnung.",
        "msg.warn.crop_small": "Der ausgewählte Zuschnittbereich ist zu klein.",
        "msg.warn.no_bg_dpi": "Bitte öffnen Sie zuerst eine Hintergrundzeichnung.",
        "msg.warn.no_bg_save": "Bitte öffnen Sie zuerst eine Hintergrundzeichnung.",
        "msg.warn.no_bg_export": "Bitte öffnen Sie zuerst eine Hintergrundzeichnung.",
        "msg.warn.no_bg_clip": "Bitte öffnen Sie zuerst eine Hintergrundzeichnung.",
        "msg.warn.unsupported_drop": "Nicht unterstütztes Dateiformat:\n{name}",
        "msg.info.clip_empty": "Die Zwischenablage enthält kein Bild.",
        "msg.warn.recent_missing": "Die Datei existiert nicht mehr:\n{path}",
        "err.open.title": "Fehler beim Öffnen",
        "err.open.msg": "Datei konnte nicht geladen werden:\n{err}",
        "err.dpi.title": "Fehler bei DPI-Änderung",
        "err.dpi.msg": "Hintergrund konnte nicht neu berechnet werden:\n{err}",
        "err.save.title": "Fehler beim Speichern",
        "err.save.msg": "Projekt konnte nicht gespeichert werden:\n{err}",
        "err.load.title": "Fehler beim Laden",
        "err.load.msg": "Projekt konnte nicht geöffnet werden:\n{err}",
        "err.export.title": "Exportfehler",
        "err.export.msg": "Datei konnte nicht exportiert werden:\n{err}",
        "recent.empty": "(Keine zuletzt verwendeten Dateien)",
        "recent.clear": "Verlauf löschen",
        "status.ready": "Bereit. PDF/PNG/TIF/JPG öffnen oder hineinziehen (Strg+O), aus Zwischenablage einfügen (Strg+V) oder .bproj öffnen.",
        "status.new_proj": "Neues leeres Projekt bereit.",
        "status.mode_place": "Setzmodus (P): Klicken zum Setzen | Strg + Klick = Auswählen & Bearbeiten | R = Pfeil um 45° drehen",
        "status.mode_select": "Auswahlmodus (V): Prüfmerkmale zur Sammelbearbeitung auswählen | Doppelklick = Text bearbeiten",
        "status.mode_crop": "Hintergrund zuschneiden (C): Rahmen anpassen oder aufziehen | Enter = Bestätigen | Esc = Abbrechen",
        "status.crop_cancelled": "Zuschneiden abgebrochen.",
        "status.bg_replaced": "Hintergrund ersetzt: {name} ({w} × {h} px, {dpi} DPI)",
        "status.loaded": "Geladen: {name} ({w} × {h} px, {dpi} DPI)",
        "status.proj_saved": "Projekt gespeichert: {path}",
        "status.proj_loaded": "Projekt geladen: {name}",
        "status.clip_copied": "Ergebniszeichnung in die Zwischenablage kopiert.",
        "status.export_done": "Export abgeschlossen: {path}",
    },
}


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_app_settings() -> QSettings:
    """Přenosné INI nastavení uložené přímo ve složce aplikace."""
    return QSettings(str(get_app_dir() / "settings.ini"), QSettings.Format.IniFormat)


class LocaleManager:
    """Správa překladů ve složce locales/ s automatickým generováním a fallbackem v kódu."""

    def __init__(self, settings: QSettings):
        self.settings = settings
        self.locales_dir = get_app_dir() / "locales"
        self.catalogs: dict[str, dict] = {}
        self._init_locales()

        saved_lang = str(self.settings.value("ui/language", "")).strip().lower()
        if saved_lang in self.catalogs:
            self.current_lang = saved_lang
        else:
            sys_lang = QLocale.system().name().split("_")[0].lower()
            self.current_lang = sys_lang if sys_lang in self.catalogs else "en"

    def _init_locales(self):
        for code, data in DEFAULT_LOCALES.items():
            self.catalogs[code] = copy.deepcopy(data)

        try:
            self.locales_dir.mkdir(parents=True, exist_ok=True)
            for code, default_data in DEFAULT_LOCALES.items():
                f_path = self.locales_dir / f"{code}.json"
                if not f_path.exists():
                    f_path.write_text(
                        json.dumps(default_data, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                else:
                    disk_data = json.loads(f_path.read_text(encoding="utf-8"))
                    merged = copy.deepcopy(default_data)
                    for k, v in disk_data.items():
                        if k == "_meta" and isinstance(v, dict):
                            merged["_meta"].update(v)
                        else:
                            merged[k] = v
                    self.catalogs[code] = merged
                    if len(merged) > len(disk_data):
                        f_path.write_text(
                            json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
                        )

            for json_file in sorted(self.locales_dir.glob("*.json")):
                code = json_file.stem.lower()
                if code not in self.catalogs:
                    disk_data = json.loads(json_file.read_text(encoding="utf-8"))
                    if isinstance(disk_data, dict):
                        meta = disk_data.get("_meta", {})
                        if not isinstance(meta, dict) or "name" not in meta:
                            disk_data["_meta"] = {"name": code.upper()}
                        self.catalogs[code] = disk_data
        except Exception:
            pass

    def available_languages(self) -> list[tuple[str, str]]:
        result = []
        for code, cat in self.catalogs.items():
            meta = cat.get("_meta", {})
            name = meta.get("name", code.upper()) if isinstance(meta, dict) else code.upper()
            result.append((code, str(name)))
        return result

    def set_language(self, lang_code: str):
        if lang_code in self.catalogs:
            self.current_lang = lang_code
            self.settings.setValue("ui/language", lang_code)

    def tr(self, key: str, **kwargs) -> str:
        cat = self.catalogs.get(self.current_lang, {})
        val = cat.get(key)
        if val is None:
            val = self.catalogs.get("en", {}).get(key, key)
        text = str(val)
        if kwargs:
            try:
                return text.format(**kwargs)
            except Exception:
                return text
        return text


def natural_sort_key(text: str):
    """Přirozené řazení textů značek (např. 1, 2, 10 místo 1, 10, 2)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def build_marker_geometry(diameter: float, angle_deg: int | None):
    """
    Vytvoří vektorovou geometrii značky.
    - angle_deg is None: kruh bez šipky, kotevní bod (0, 0) je ve středu kruhu.
    - angle_deg is int: tečná kapka, kotevní bod (0, 0) je ve špičce mířící pod úhlem angle_deg.
    """
    r_in = diameter / 2.0
    border_w = max(1.5, diameter * 0.12)
    r_out = r_in + border_w

    if angle_deg is None:
        outer_path = QPainterPath()
        outer_path.addEllipse(QPointF(0.0, 0.0), r_out, r_out)
        return outer_path, QPointF(0.0, 0.0), r_in

    base_path = QPainterPath()
    base_path.moveTo(0.0, 0.0)
    base_path.lineTo(0.0, -r_out)
    base_path.arcTo(QRectF(-2.0 * r_out, -2.0 * r_out, 2.0 * r_out, 2.0 * r_out), 0.0, 270.0)
    base_path.closeSubpath()

    transform = QTransform()
    transform.rotate(float(angle_deg) - 45.0)

    outer_path = transform.map(base_path)
    center = transform.map(QPointF(-r_out, -r_out))
    return outer_path, center, r_in


def paint_marker(
    painter: QPainter,
    diameter: float,
    angle_deg: int | None,
    text: str,
    border_color: QColor,
    fill_color: QColor,
    text_color: QColor,
    opacity: float = 1.0,
):
    """Vykreslí značku včetně automatického škálování písma podle vnitřního průměru kruhu."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    if opacity < 1.0:
        painter.setOpacity(opacity)

    outer_path, center, r_in = build_marker_geometry(diameter, angle_deg)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(border_color))
    painter.drawPath(outer_path)

    painter.setBrush(QBrush(fill_color))
    painter.drawEllipse(center, r_in, r_in)

    if text:
        base_px = max(8.0, diameter * 0.72)
        font = QFont()
        font.setFamilies(["Bahnschrift Light", "Bahnschrift", "Segoe UI Light", "Arial"])
        font.setWeight(QFont.Weight.Light)
        font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 94.0)
        font.setPixelSize(int(round(base_px)))
        painter.setFont(font)

        fm = QFontMetricsF(font)
        tight = fm.tightBoundingRect(text)
        w = max(tight.width(), fm.horizontalAdvance(text) * 0.78)
        h = max(tight.height(), fm.capHeight() * 0.94)

        diag = math.hypot(w, h)
        max_diag = diameter * 0.96

        painter.translate(center)
        if diag > max_diag and diag > 0.0:
            scale = max_diag / diag
            painter.scale(scale, scale)

        y_offset = base_px * 0.06  # Optické vystředění číslic (zvýšením posuneš níž)
        painter.setPen(QPen(text_color))
        text_rect = QRectF(-diameter * 2.0, -diameter * 2.0 + y_offset, diameter * 4.0, diameter * 4.0)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)

    painter.restore()


def create_direction_icon(angle_deg: int | None, border_color: QColor, fill_color: QColor) -> QIcon:
    """Vygeneruje ikonu směru o uzamčené velikosti symbolu pro tlačítka kompasu a strom vrstev."""
    size = 48
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    fixed_diameter = 28.0
    outer_path, center, r_in = build_marker_geometry(fixed_diameter, angle_deg)
    br = outer_path.boundingRect()
    offset = QPointF(size / 2.0, size / 2.0) - br.center()

    painter.translate(offset)
    painter.setPen(QPen(QColor(0, 0, 0, 60), 1.0))
    painter.setBrush(QBrush(border_color))
    painter.drawPath(outer_path)

    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(fill_color))
    painter.drawEllipse(center, r_in, r_in)

    painter.end()
    return QIcon(pm)


def create_align_icon(direction: str) -> QIcon:
    """Vygeneruje vektorovou ikonu zarovnání ve stylu PowerPointu (left, right, top, bottom)."""
    size = 24
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    line_pen = QPen(QColor("#0078D7"), 2.0)
    box_pen = QPen(QColor("#333333"), 1.0)
    box_brush = QBrush(QColor("#D0E6FA"))

    if direction == "left":
        painter.setPen(line_pen)
        painter.drawLine(3, 3, 3, 21)
        painter.setPen(box_pen)
        painter.setBrush(box_brush)
        painter.drawRect(6, 5, 14, 5)
        painter.drawRect(6, 13, 9, 5)
    elif direction == "right":
        painter.setPen(line_pen)
        painter.drawLine(20, 3, 20, 21)
        painter.setPen(box_pen)
        painter.setBrush(box_brush)
        painter.drawRect(4, 5, 14, 5)
        painter.drawRect(9, 13, 9, 5)
    elif direction == "top":
        painter.setPen(line_pen)
        painter.drawLine(3, 3, 21, 3)
        painter.setPen(box_pen)
        painter.setBrush(box_brush)
        painter.drawRect(5, 6, 5, 14)
        painter.drawRect(13, 6, 5, 9)
    elif direction == "bottom":
        painter.setPen(line_pen)
        painter.drawLine(3, 20, 21, 20)
        painter.setPen(box_pen)
        painter.setBrush(box_brush)
        painter.drawRect(5, 4, 5, 14)
        painter.drawRect(13, 9, 5, 9)

    painter.end()
    return QIcon(pm)


class MarkerItem(QGraphicsItem):
    """Editovatelný vektorový objekt značky na plátně."""

    def __init__(
        self,
        text: str = "1",
        diameter: float = 36.0,
        angle: int | None = 45,
        border_color: str = "#E51C23",
        fill_color: str = "#FFFFFF",
        text_color: str = "#000000",
        layer_id: str = "",
    ):
        super().__init__()
        self.text = text
        self.diameter = float(diameter)
        self.angle: int | None = None if angle is None else (int(angle) % 360)
        self.border_color = QColor(border_color)
        self.fill_color = QColor(fill_color)
        self.text_color = QColor(text_color)
        self.layer_id = layer_id

        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(10.0)
        self._outer_path = QPainterPath()
        self._circle_center_local = QPointF()
        self._bounds = QRectF()
        self._rebuild_geometry()

    def _rebuild_geometry(self):
        self.prepareGeometryChange()
        self._outer_path, self._circle_center_local, _ = build_marker_geometry(self.diameter, self.angle)
        self._bounds = self._outer_path.boundingRect().adjusted(-4.0, -4.0, 4.0, 4.0)

    def circle_center_scene(self) -> QPointF:
        return self.pos() + self._circle_center_local

    def pos_for_circle_center(self, target_center_scene: QPointF) -> QPointF:
        return target_center_scene - self._circle_center_local

    def get_state(self) -> dict:
        return {
            "x": float(self.pos().x()),
            "y": float(self.pos().y()),
            "text": self.text,
            "diameter": float(self.diameter),
            "angle": self.angle,
            "border_color": self.border_color.name(),
            "fill_color": self.fill_color.name(),
            "text_color": self.text_color.name(),
            "layer_id": self.layer_id,
        }

    def apply_state(self, state: dict):
        if "x" in state and "y" in state:
            self.setPos(float(state["x"]), float(state["y"]))
        if "text" in state:
            self.text = str(state["text"])
        if "diameter" in state:
            self.diameter = float(state["diameter"])
        if "angle" in state:
            ang = state["angle"]
            self.angle = None if ang is None else (int(ang) % 360)
        if "border_color" in state:
            self.border_color = QColor(state["border_color"])
        if "fill_color" in state:
            self.fill_color = QColor(state["fill_color"])
        if "text_color" in state:
            self.text_color = QColor(state["text_color"])
        if "layer_id" in state:
            self.layer_id = str(state["layer_id"])
        self._rebuild_geometry()
        self.update()

    def boundingRect(self) -> QRectF:
        return self._bounds

    def shape(self) -> QPainterPath:
        return self._outer_path

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        paint_marker(
            painter,
            self.diameter,
            self.angle,
            self.text,
            self.border_color,
            self.fill_color,
            self.text_color,
            opacity=1.0,
        )
        if self.isSelected():
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            sel_pen = QPen(QColor("#0078D7"), 1.5, Qt.PenStyle.DashLine)
            sel_pen.setCosmetic(True)
            painter.setPen(sel_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(self._outer_path)
            painter.setBrush(QBrush(QColor("#0078D7")))
            painter.drawEllipse(QPointF(0.0, 0.0), 2.5, 2.5)
            painter.restore()


class GhostPreviewItem(QGraphicsItem):
    """Poloprůhledný náhled značky pod kurzorem před vložením."""

    def __init__(self):
        super().__init__()
        self.text = "01"
        self.diameter = 36.0
        self.angle: int | None = 45
        self.border_color = QColor("#E51C23")
        self.fill_color = QColor("#FFFFFF")
        self.text_color = QColor("#000000")
        self.setZValue(1000.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._bounds = QRectF()
        self.sync_props(self.text, self.diameter, self.angle, self.border_color, self.fill_color, self.text_color)

    def sync_props(self, text, diameter, angle, border_color, fill_color, text_color):
        self.prepareGeometryChange()
        self.text = text
        self.diameter = float(diameter)
        self.angle = None if angle is None else (int(angle) % 360)
        self.border_color = QColor(border_color)
        self.fill_color = QColor(fill_color)
        self.text_color = QColor(text_color)
        outer_path, _, _ = build_marker_geometry(self.diameter, self.angle)
        self._bounds = outer_path.boundingRect().adjusted(-4.0, -4.0, 4.0, 4.0)
        self.update()

    def boundingRect(self) -> QRectF:
        return self._bounds

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        paint_marker(
            painter,
            self.diameter,
            self.angle,
            self.text,
            self.border_color,
            self.fill_color,
            self.text_color,
            opacity=0.6,
        )


class CropOverlayItem(QGraphicsItem):
    """Interaktivní rámeček pro ořez podkladového výkresu."""

    def __init__(self, scene_rect: QRectF):
        super().__init__()
        self.setZValue(900.0)
        self._scene_rect = QRectF(scene_rect)
        margin_x = scene_rect.width() * 0.1
        margin_y = scene_rect.height() * 0.1
        self.crop_rect = scene_rect.adjusted(margin_x, margin_y, -margin_x, -margin_y)

    def set_crop_rect(self, rect: QRectF):
        self.prepareGeometryChange()
        self.crop_rect = rect.intersected(self._scene_rect)
        self.update()

    def boundingRect(self) -> QRectF:
        return self._scene_rect

    def get_handles(self) -> dict[str, QPointF]:
        r = self.crop_rect
        return {
            "tl": r.topLeft(),
            "t": QPointF(r.center().x(), r.top()),
            "tr": r.topRight(),
            "r": QPointF(r.right(), r.center().y()),
            "br": r.bottomRight(),
            "b": QPointF(r.center().x(), r.bottom()),
            "bl": r.bottomLeft(),
            "l": QPointF(r.left(), r.center().y()),
        }

    def hit_test(self, pos: QPointF, tolerance: float) -> str:
        for name, pt in self.get_handles().items():
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= tolerance:
                return name
        if self.crop_rect.contains(pos):
            return "move"
        return "new"

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        painter.save()
        full_path = QPainterPath()
        full_path.addRect(self._scene_rect)
        crop_path = QPainterPath()
        crop_path.addRect(self.crop_rect)
        outside = full_path.subtracted(crop_path)
        painter.fillPath(outside, QColor(0, 0, 0, 125))

        pen = QPen(QColor("#00A2E8"), 2.0, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(self.crop_rect)

        lod = option.levelOfDetailFromTransform(painter.worldTransform())
        hs = 5.0 / max(lod, 0.05)
        painter.setPen(QPen(QColor("#005A9E"), 0))
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        for pt in self.get_handles().values():
            painter.drawRect(QRectF(pt.x() - hs, pt.y() - hs, hs * 2.0, hs * 2.0))

        painter.restore()


# --- Undo / Redo příkazy ---


class AddMarkerCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", item: MarkerItem):
        super().__init__(window.tr("cmd.add_marker", text=item.text))
        self.window = window
        self.item = item

    def redo(self):
        if self.item.scene() is None:
            self.window.scene.addItem(self.item)
        self.window.ensure_layer_visible(self.item.layer_id)
        self.item.setVisible(True)
        self.window.refresh_layer_tree()

    def undo(self):
        self.item.setSelected(False)
        if self.item.scene() is not None:
            self.window.scene.removeItem(self.item)
        self.window.refresh_layer_tree()


class DeleteMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", items: list[MarkerItem]):
        super().__init__(window.tr("cmd.delete_markers", count=len(items)))
        self.window = window
        self.items = list(items)

    def redo(self):
        for item in self.items:
            item.setSelected(False)
            if item.scene() is not None:
                self.window.scene.removeItem(item)
        self.window.refresh_layer_tree()

    def undo(self):
        for item in self.items:
            if item.scene() is None:
                self.window.scene.addItem(item)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.refresh_layer_tree()


class MoveMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", moves: list[tuple[MarkerItem, QPointF, QPointF]], merge_id: int = -1):
        super().__init__(window.tr("cmd.move_markers"))
        self.moves = moves
        self._merge_id = merge_id

    def id(self) -> int:
        return self._merge_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, MoveMarkersCommand):
            return False
        if len(self.moves) != len(other.moves):
            return False
        if [m[0] for m in self.moves] != [m[0] for m in other.moves]:
            return False
        self.moves = [(m1[0], m1[1], m2[2]) for m1, m2 in zip(self.moves, other.moves)]
        return True

    def redo(self):
        for item, _, new_pos in self.moves:
            item.setPos(new_pos)

    def undo(self):
        for item, old_pos, _ in self.moves:
            item.setPos(old_pos)


class EditMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", changes: list[tuple[MarkerItem, dict, dict]]):
        super().__init__(window.tr("cmd.edit_markers"))
        self.window = window
        self.changes = changes

    def redo(self):
        for item, _, new_state in self.changes:
            item.apply_state(new_state)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()

    def undo(self):
        for item, old_state, _ in self.changes:
            item.apply_state(old_state)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()


class TransformBackgroundCommand(QUndoCommand):
    """Vratná změna podkladu (otočení, ořez, změna DPI, nahrazení) včetně přepočtu značek."""

    def __init__(
        self,
        window: "MainWindow",
        description: str,
        old_bg_state: dict,
        new_bg_state: dict,
        marker_changes: list[tuple[MarkerItem, dict, dict]],
        removed_markers: list[MarkerItem],
    ):
        super().__init__(description)
        self.window = window
        self.old_bg_state = old_bg_state
        self.new_bg_state = new_bg_state
        self.marker_changes = marker_changes
        self.removed_markers = removed_markers

    def redo(self):
        self.window.apply_background_state(self.new_bg_state)
        for item in self.removed_markers:
            item.setSelected(False)
            if item.scene() is not None:
                self.window.scene.removeItem(item)
        for item, _, new_s in self.marker_changes:
            item.apply_state(new_s)
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()

    def undo(self):
        self.window.apply_background_state(self.old_bg_state)
        for item in self.removed_markers:
            if item.scene() is None:
                self.window.scene.addItem(item)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        for item, old_s, _ in self.marker_changes:
            item.apply_state(old_s)
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()


# --- Dialogy ---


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


# --- Strom vrstev a značek ---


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


# --- Plátno (GraphicsView) ---


class CanvasView(QGraphicsView):
    zoomChanged = Signal(float)
    placeClicked = Signal(QPointF)
    itemsMoved = Signal(list)
    switchToSelectRequested = Signal()
    cropConfirmed = Signal(QRectF)
    cropCancelled = Signal()

    def __init__(self, scene: QGraphicsScene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.viewport().setAcceptDrops(True)
        self.setBackgroundBrush(QBrush(QColor("#2B2B2B")))

        self.mode = "place"  # "place", "select", "crop"
        self.ghost_item = GhostPreviewItem()
        self.ghost_item.setVisible(False)
        self.scene().addItem(self.ghost_item)

        self.crop_item: CropOverlayItem | None = None
        self._crop_action: str | None = None
        self._crop_drag_start = QPointF()
        self._crop_rect_start = QRectF()

        self._panning = False
        self._pan_button: Qt.MouseButton | None = None
        self._pan_start = QPoint()
        self._drag_start_positions: dict[MarkerItem, QPointF] = {}

    def set_mode(self, mode: str):
        if self.mode == "crop" and mode != "crop":
            self._remove_crop_overlay()

        self.mode = mode
        if mode == "place":
            self.scene().clearSelection()
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            ctrl_held = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor if ctrl_held else Qt.CursorShape.CrossCursor)
            self.ghost_item.setVisible(not ctrl_held)
        elif mode == "select":
            self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            self.ghost_item.setVisible(False)
        elif mode == "crop":
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            self.ghost_item.setVisible(False)
            self.scene().clearSelection()
            self._create_crop_overlay()

    def _stop_panning(self):
        if not self._panning:
            return
        self._panning = False
        self._pan_button = None
        self.viewport().unsetCursor()
        self.set_mode(self.mode)

    def _create_crop_overlay(self):
        self._remove_crop_overlay()
        sr = self.scene().sceneRect()
        if sr.width() > 2 and sr.height() > 2:
            self.crop_item = CropOverlayItem(sr)
            self.scene().addItem(self.crop_item)

    def _remove_crop_overlay(self):
        if self.crop_item is not None:
            if self.crop_item.scene() is not None:
                self.scene().removeItem(self.crop_item)
            self.crop_item = None
        self._crop_action = None

    def current_zoom(self) -> float:
        return self.transform().m11()

    def set_zoom(self, factor: float):
        factor = max(0.05, min(20.0, factor))
        current = self.current_zoom()
        if current > 0:
            self.scale(factor / current, factor / current)
            self.zoomChanged.emit(self.current_zoom())

    def wheelEvent(self, event):
        angle = event.angleDelta().y()
        if angle != 0:
            step = 1.15 if angle > 0 else 1.0 / 1.15
            self.set_zoom(self.current_zoom() * step)
            event.accept()
        else:
            super().wheelEvent(event)

    def enterEvent(self, event):
        if self.mode == "place" and not self._panning:
            ctrl_held = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
            self.ghost_item.setVisible(not ctrl_held)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.ghost_item.setVisible(False)
        super().leaveEvent(event)

    def contextMenuEvent(self, event):
        event.accept()

    def focusOutEvent(self, event):
        self._stop_panning()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Control and self.mode == "place" and not self._panning:
            self.ghost_item.setVisible(False)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        elif self.mode == "crop" and self.crop_item is not None:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.cropConfirmed.emit(QRectF(self.crop_item.crop_rect))
                event.accept()
                return
            if event.key() == Qt.Key.Key_Escape:
                self.cropCancelled.emit()
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Control and self.mode == "place" and not self._panning:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            if self.underMouse():
                self.ghost_item.setVisible(True)
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._panning = True
            self._pan_button = event.button()
            self._pan_start = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            self.ghost_item.setVisible(False)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.position().toPoint())

            if self.mode == "crop" and self.crop_item is not None:
                tol = 8.0 / max(self.current_zoom(), 0.05)
                self._crop_action = self.crop_item.hit_test(scene_pos, tol)
                self._crop_drag_start = scene_pos
                self._crop_rect_start = QRectF(self.crop_item.crop_rect)
                if self._crop_action == "new":
                    self.crop_item.set_crop_rect(QRectF(scene_pos, scene_pos))
                event.accept()
                return

            if self.mode == "place":
                if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                    self.switchToSelectRequested.emit()
                    clicked_item = self.itemAt(event.position().toPoint())
                    if isinstance(clicked_item, MarkerItem) and not clicked_item.isSelected():
                        self.scene().clearSelection()
                        clicked_item.setSelected(True)
                    super().mousePressEvent(event)
                    self._drag_start_positions = {
                        item: QPointF(item.pos())
                        for item in self.scene().selectedItems()
                        if isinstance(item, MarkerItem)
                    }
                    return
                else:
                    self.placeClicked.emit(scene_pos)
                    event.accept()
                    return

            if self.mode == "select":
                super().mousePressEvent(event)
                self._drag_start_positions = {
                    item: QPointF(item.pos())
                    for item in self.scene().selectedItems()
                    if isinstance(item, MarkerItem)
                }
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning:
            if not (event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton)):
                self._stop_panning()
                return
            pos = event.position().toPoint()
            delta = pos - self._pan_start
            self._pan_start = pos
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return

        scene_pos = self.mapToScene(event.position().toPoint())

        if self.mode == "crop" and self.crop_item is not None and self._crop_action is not None:
            sr = self.scene().sceneRect()
            cx = max(sr.left(), min(sr.right(), scene_pos.x()))
            cy = max(sr.top(), min(sr.bottom(), scene_pos.y()))
            clamped = QPointF(cx, cy)

            if self._crop_action == "new":
                self.crop_item.set_crop_rect(QRectF(self._crop_drag_start, clamped).normalized())
            elif self._crop_action == "move":
                delta = clamped - self._crop_drag_start
                r = QRectF(self._crop_rect_start)
                dx = max(sr.left() - r.left(), min(sr.right() - r.right(), delta.x()))
                dy = max(sr.top() - r.top(), min(sr.bottom() - r.bottom(), delta.y()))
                r.translate(dx, dy)
                self.crop_item.set_crop_rect(r)
            else:
                r = QRectF(self._crop_rect_start)
                if "l" in self._crop_action:
                    r.setLeft(min(clamped.x(), r.right() - 4.0))
                if "r" in self._crop_action:
                    r.setRight(max(clamped.x(), r.left() + 4.0))
                if "t" in self._crop_action:
                    r.setTop(min(clamped.y(), r.bottom() - 4.0))
                if "b" in self._crop_action:
                    r.setBottom(max(clamped.y(), r.top() + 4.0))
                self.crop_item.set_crop_rect(r)
            event.accept()
            return

        if self.mode == "place":
            ctrl_held = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            self.ghost_item.setPos(scene_pos)
            if ctrl_held:
                self.ghost_item.setVisible(False)
                hover_item = self.itemAt(event.position().toPoint())
                self.viewport().setCursor(
                    Qt.CursorShape.PointingHandCursor
                    if isinstance(hover_item, MarkerItem)
                    else Qt.CursorShape.ArrowCursor
                )
            else:
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
                if not self.ghost_item.isVisible():
                    self.ghost_item.setVisible(True)

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._panning and (
            event.button() == self._pan_button
            or not (event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton))
        ):
            self._stop_panning()
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self.mode == "crop":
            self._crop_action = None
            event.accept()
            return

        super().mouseReleaseEvent(event)

        if event.button() == Qt.MouseButton.LeftButton and self._drag_start_positions:
            moves = []
            for item, old_pos in self._drag_start_positions.items():
                new_pos = QPointF(item.pos())
                if old_pos != new_pos:
                    moves.append((item, old_pos, new_pos))
            self._drag_start_positions.clear()
            if moves:
                self.itemsMoved.emit(moves)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.mode == "crop" and self.crop_item is not None:
                self.cropConfirmed.emit(QRectF(self.crop_item.crop_rect))
                event.accept()
                return
            item = self.itemAt(event.position().toPoint())
            if isinstance(item, MarkerItem):
                self.window().quick_edit_marker_text(item)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def _extract_valid_drop_path(self, mime_data) -> str | None:
        if not mime_data.hasUrls():
            return None
        for url in mime_data.urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in SUPPORTED_DROP_EXTS:
                    return str(p)
        return None

    def dragEnterEvent(self, event):
        if self._extract_valid_drop_path(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if self._extract_valid_drop_path(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event):
        path = self._extract_valid_drop_path(event.mimeData())
        if path:
            event.acceptProposedAction()
            QTimer.singleShot(0, lambda p=path: self.window().handle_dropped_file(p))
            return
        super().dropEvent(event)


# --- Hlavní okno aplikace ---


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.resize(1400, 900)
        self.setAcceptDrops(True)
        self.settings = get_app_settings()
        self.loc = LocaleManager(self.settings)
        self.current_theme = str(self.settings.value("ui/theme", "system"))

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
        self.bg_dpi: int = 150
        self.pdf_bytes: bytes | None = None
        self.pdf_page_index: int = 0
        self.pdf_rotation: int = 0
        self.pdf_crop_norm: tuple[float, float, float, float] | None = None

        self.source_filename: str = ""
        self.source_stem: str = "projekt"
        self.source_dir: str = ""
        self.current_project_path: str | None = None
        self._mode_before_crop: str = "place"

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
        self._slider_start_states: list[tuple[MarkerItem, dict]] | None = None

        self._init_default_layers()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_right_dock()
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
        self.set_editor_mode("place")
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

    def _update_window_title(self):
        dirty = "*" if not self.undo_stack.isClean() else ""
        proj_name = Path(self.current_project_path).name if self.current_project_path else self.tr("window.untitled")
        bg_name = self.source_filename if self.source_filename else self.tr("window.no_bg")
        self.setWindowTitle(
            f"{proj_name}{dirty} — {self.tr('window.bg_prefix')}: {bg_name} — {self.tr('app.title')}"
        )

    def _update_undo_redo_texts(self):
        u_txt = self.undo_stack.undoText()
        self.act_undo.setText(f"{self.tr('act.undo')} {u_txt}".strip())
        r_txt = self.undo_stack.redoText()
        self.act_redo.setText(f"{self.tr('act.redo')} {r_txt}".strip())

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

        # Akce - Soubor
        self.act_new_proj.setText(self.tr("act.new_proj"))
        self.act_open.setText(self.tr("act.open"))
        self.act_paste_bg.setText(self.tr("act.paste_bg"))
        self.act_open_proj.setText(self.tr("act.open_proj"))
        self.act_save_proj.setText(self.tr("act.save_proj"))
        self.act_save_proj_as.setText(self.tr("act.save_proj_as"))
        self.act_export.setText(self.tr("act.export"))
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

        # Režimy
        self.act_mode_place.setText(self.tr("act.mode_place"))
        self.act_mode_place.setToolTip(self.tr("tip.mode_place"))
        self.act_mode_select.setText(self.tr("act.mode_select"))
        self.act_mode_select.setToolTip(self.tr("tip.mode_select"))
        self.act_mode_crop.setText(self.tr("act.mode_crop"))
        self.act_mode_crop.setToolTip(self.tr("tip.mode_crop"))

        # Zobrazení & lišta
        self.act_zoom_in.setText(self.tr("act.zoom_in"))
        self.act_zoom_out.setText(self.tr("act.zoom_out"))
        self.act_zoom_100.setText(self.tr("act.zoom_100"))
        self.act_fit.setText(self.tr("act.fit"))

        self.toolbar.setWindowTitle(self.tr("tb.title"))
        self.act_tb_zout.setText(self.tr("tb.zoom_out"))
        self.act_tb_z100.setText(self.tr("tb.zoom_100"))
        self.act_tb_fit.setText(self.tr("tb.fit"))
        self.act_tb_zin.setText(self.tr("tb.zoom_in"))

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

        # Pravý dock panel
        self.dock.setWindowTitle(self.tr("dock.title"))
        self.dock.toggleViewAction().setText(self.tr("dock.title"))
        self.grp_text.setTitle(self.tr("dock.grp_text"))
        self.lbl_marker_text.setText(self.tr("dock.marker_text"))
        self.auto_num_cb.setText(self.tr("dock.auto_num"))
        self.lbl_next_num.setText(self.tr("dock.next_num"))
        self.lbl_pad.setText(self.tr("dock.pad"))
        self.pad_spin.setToolTip(self.tr("tip.pad"))

        self.grp_style.setTitle(self.tr("dock.grp_style"))
        self.lbl_diameter.setText(self.tr("dock.diameter"))
        self.angle_label.setText(self.tr("dock.angle_label"))
        for ang, btn in self.angle_buttons.items():
            key = "compass.none" if ang is None else f"compass.{ang}"
            btn.setToolTip(self.tr(key))

        self.btn_border_color.setText(self.tr("dock.color_border"))
        self.btn_fill_color.setText(self.tr("dock.color_fill"))
        self.btn_text_color.setText(self.tr("dock.color_text"))

        self.grp_layers.setTitle(self.tr("dock.grp_layers"))
        self.layer_tree.setToolTip(self.tr("tip.layer_tree"))
        self.btn_add_layer.setText(self.tr("dock.btn_add_layer"))
        self.btn_del_layer.setText(self.tr("dock.btn_del_layer"))
        self.btn_show_all.setText(self.tr("dock.btn_show_all"))

        for code, act in self.lang_actions.items():
            act.setChecked(code == self.loc.current_lang)

        for theme_id, act in self.theme_actions.items():
            act.setText(self.tr(f"theme.{theme_id}"))
            act.setChecked(theme_id == self.current_theme)

        self.sync_ui_from_selection()
        self.refresh_layer_tree()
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
        style = self.style()

        # Soubor
        self.act_new_proj = QAction(style.standardIcon(QStyle.StandardPixmap.SP_FileIcon), "", self)
        self.act_new_proj.setShortcut(QKeySequence.StandardKey.New)
        self.act_new_proj.triggered.connect(self.new_project)

        self.act_open = QAction(style.standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton), "", self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_open.triggered.connect(self.open_source_file)

        self.act_paste_bg = QAction("", self)
        self.act_paste_bg.setShortcut(QKeySequence.StandardKey.Paste)
        self.act_paste_bg.triggered.connect(self.paste_background_from_clipboard)

        self.act_open_proj = QAction("", self)
        self.act_open_proj.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.act_open_proj.triggered.connect(self.load_project)

        self.act_save_proj = QAction(style.standardIcon(QStyle.StandardPixmap.SP_DialogSaveButton), "", self)
        self.act_save_proj.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save_proj.triggered.connect(lambda: self.save_project(save_as=False))

        self.act_save_proj_as = QAction("", self)
        self.act_save_proj_as.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.act_save_proj_as.triggered.connect(lambda: self.save_project(save_as=True))

        self.act_export = QAction(style.standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView), "", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export.triggered.connect(self.export_document)

        self.act_copy_export = QAction("", self)
        self.act_copy_export.setShortcut(QKeySequence("Ctrl+Shift+C"))
        self.act_copy_export.triggered.connect(self.copy_result_to_clipboard)

        self.act_exit = QAction("", self)
        self.act_exit.setShortcut(QKeySequence("Alt+F4"))
        self.act_exit.triggered.connect(self.close)

        # Úpravy
        self.act_undo = self.undo_stack.createUndoAction(self, "")
        self.act_undo.setIcon(style.standardIcon(QStyle.StandardPixmap.SP_ArrowBack))
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)

        self.act_redo = self.undo_stack.createRedoAction(self, "")
        self.act_redo.setIcon(style.standardIcon(QStyle.StandardPixmap.SP_ArrowForward))
        self.act_redo.setShortcut(QKeySequence.StandardKey.Redo)

        self.act_select_all = QAction("", self)
        self.act_select_all.setShortcut(QKeySequence.StandardKey.SelectAll)
        self.act_select_all.triggered.connect(self.select_all_markers)

        self.act_duplicate = QAction("", self)
        self.act_duplicate.setShortcut(QKeySequence("Ctrl+D"))
        self.act_duplicate.triggered.connect(self.duplicate_selected_markers)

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

        # Nástroje / režimy
        self.mode_group = QActionGroup(self)
        self.act_mode_place = QAction("", self)
        self.act_mode_place.setCheckable(True)
        self.act_mode_place.setChecked(True)
        self.act_mode_place.triggered.connect(lambda: self.set_editor_mode("place"))

        self.act_mode_select = QAction("", self)
        self.act_mode_select.setCheckable(True)
        self.act_mode_select.triggered.connect(lambda: self.set_editor_mode("select"))

        self.act_mode_crop = QAction("", self)
        self.act_mode_crop.setCheckable(True)
        self.act_mode_crop.triggered.connect(self.start_crop_mode)

        self.mode_group.addAction(self.act_mode_place)
        self.mode_group.addAction(self.act_mode_select)
        self.mode_group.addAction(self.act_mode_crop)

        # Zobrazení
        self.act_zoom_in = QAction("", self)
        self.act_zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self.act_zoom_in.triggered.connect(lambda: self.view.set_zoom(self.view.current_zoom() * 1.25))

        self.act_zoom_out = QAction("", self)
        self.act_zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        self.act_zoom_out.triggered.connect(lambda: self.view.set_zoom(self.view.current_zoom() / 1.25))

        self.act_zoom_100 = QAction("", self)
        self.act_zoom_100.setShortcut(QKeySequence("Ctrl+0"))
        self.act_zoom_100.triggered.connect(lambda: self.view.set_zoom(1.0))

        self.act_fit = QAction("", self)
        self.act_fit.setShortcut(QKeySequence("Ctrl+9"))
        self.act_fit.triggered.connect(self.fit_to_view)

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

    def _build_toolbar(self):
        self.toolbar = QToolBar("", self)
        self.toolbar.setMovable(False)
        self.toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(self.toolbar)

        self.toolbar.addAction(self.act_new_proj)
        self.toolbar.addAction(self.act_open)
        self.toolbar.addAction(self.act_save_proj)
        self.toolbar.addAction(self.act_export)
        self.toolbar.addSeparator()

        self.toolbar.addAction(self.act_undo)
        self.toolbar.addAction(self.act_redo)
        self.toolbar.addSeparator()

        self.toolbar.addAction(self.act_mode_place)
        self.toolbar.addAction(self.act_mode_select)
        self.toolbar.addAction(self.act_mode_crop)
        self.toolbar.addSeparator()

        for act in (self.act_align_left, self.act_align_right, self.act_align_top, self.act_align_bottom):
            self.toolbar.addAction(act)
            btn = self.toolbar.widgetForAction(act)
            if btn is not None:
                btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.toolbar.addSeparator()

        self.act_tb_zout = QAction("", self)
        self.act_tb_zout.triggered.connect(self.act_zoom_out.trigger)
        self.toolbar.addAction(self.act_tb_zout)

        self.act_tb_z100 = QAction("", self)
        self.act_tb_z100.triggered.connect(self.act_zoom_100.trigger)
        self.toolbar.addAction(self.act_tb_z100)

        self.act_tb_fit = QAction("", self)
        self.act_tb_fit.triggered.connect(self.act_fit.trigger)
        self.toolbar.addAction(self.act_tb_fit)

        self.act_tb_zin = QAction("", self)
        self.act_tb_zin.triggered.connect(self.act_zoom_in.trigger)
        self.toolbar.addAction(self.act_tb_zin)

        self.bg_info_label = QLabel("")
        self.zoom_label = QLabel(" 100 % ")
        self.statusBar().addPermanentWidget(self.bg_info_label)
        self.statusBar().addPermanentWidget(self.zoom_label)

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

    def _connect_signals(self):
        self.undo_stack.cleanChanged.connect(lambda _: self._update_window_title())
        self.undo_stack.undoTextChanged.connect(lambda _: self._update_undo_redo_texts())
        self.undo_stack.redoTextChanged.connect(lambda _: self._update_undo_redo_texts())

        self.view.zoomChanged.connect(lambda z: self.zoom_label.setText(f" {int(round(z * 100))} % "))
        self.view.placeClicked.connect(self.on_canvas_place_clicked)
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

    # --- Přepínání režimů ---

    def set_editor_mode(self, mode: str):
        if mode == "place":
            self.act_mode_place.setChecked(True)
            self.view.set_mode("place")
            self.statusBar().showMessage(self.tr("status.mode_place"))
        elif mode == "select":
            self.act_mode_select.setChecked(True)
            self.view.set_mode("select")
            self.statusBar().showMessage(self.tr("status.mode_select"))
        elif mode == "crop":
            self.act_mode_crop.setChecked(True)
            self.view.set_mode("crop")
            self.statusBar().showMessage(self.tr("status.mode_crop"))

    def start_crop_mode(self):
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("act.crop_bg"), self.tr("msg.warn.no_bg_crop"))
            self.set_editor_mode("place" if self.act_mode_place.isChecked() else "select")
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

    def on_angle_selected(self, angle: int | None):
        self.cur_angle = None if angle is None else (angle % 360)
        for ang, btn in self.angle_buttons.items():
            btn.setChecked(ang == self.cur_angle)
        self._sync_ghost()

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
        for item in reversed(selected):
            dup = MarkerItem(
                text=item.text,
                diameter=item.diameter,
                angle=item.angle,
                border_color=item.border_color.name(),
                fill_color=item.fill_color.name(),
                text_color=item.text_color.name(),
                layer_id=item.layer_id,
            )
            dup.setPos(item.pos() + QPointF(16.0, 16.0))
            self.undo_stack.push(AddMarkerCommand(self, dup))
            dup.setSelected(True)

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

    def on_canvas_place_clicked(self, scene_pos: QPointF):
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
        in_text_input = isinstance(focus_w, (QLineEdit, QSpinBox))

        if not in_text_input:
            key = event.key()
            mods = event.modifiers()

            if key == Qt.Key.Key_P and not mods:
                self.set_editor_mode("place")
                return
            if key == Qt.Key.Key_V and not mods:
                self.set_editor_mode("select")
                return
            if key == Qt.Key.Key_C and not mods:
                self.start_crop_mode()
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
        self.source_filename = state.get("source_filename", self.source_filename)
        self.source_stem = state.get("source_stem", self.source_stem)
        self.source_dir = state.get("source_dir", self.source_dir)
        self._set_background_pixmap(state["pixmap"], fit=False)
        self._update_window_title()

    def _render_pdf_page(
        self, pdf_bytes: bytes, page_idx: int, dpi: int, rotation: int, crop_norm: tuple | None
    ) -> QPixmap:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        try:
            page = doc.load_page(page_idx)
            page.set_rotation((page.rotation + rotation) % 360)
            clip = None
            if crop_norm is not None:
                nx, ny, nw, nh = crop_norm
                r = page.rect
                clip = fitz.Rect(
                    r.x0 + nx * r.width,
                    r.y0 + ny * r.height,
                    r.x0 + (nx + nw) * r.width,
                    r.y0 + (ny + nh) * r.height,
                )
            pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
            qimg = QImage(
                pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888
            ).copy()
            return QPixmap.fromImage(qimg)
        finally:
            doc.close()

    def _load_raster_or_pdf_file(self, path: str):
        p = Path(path)
        ext = p.suffix.lower()
        pdf_bytes: bytes | None = None
        pdf_page_idx = 0
        dpi = 150

        if ext == ".pdf":
            pdf_bytes = p.read_bytes()
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            total = doc.page_count
            dlg = PageImportDialog(self.loc, total, is_pdf=True, parent=self)
            if dlg.exec() != QDialog.DialogCode.Accepted:
                doc.close()
                return None
            pdf_page_idx = dlg.selected_page_index()
            dpi = dlg.selected_dpi()
            doc.close()
            pixmap = self._render_pdf_page(pdf_bytes, pdf_page_idx, dpi, 0, None)
        else:
            img = Image.open(path)
            total = getattr(img, "n_frames", 1)
            page_idx = 0
            if total > 1:
                dlg = PageImportDialog(self.loc, total, is_pdf=False, parent=self)
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    img.close()
                    return None
                page_idx = dlg.selected_page_index()
            img.seek(page_idx)
            dpi_info = img.info.get("dpi")
            if isinstance(dpi_info, tuple) and len(dpi_info) >= 1 and dpi_info[0] > 10:
                dpi = int(round(dpi_info[0]))
            rgba = img.convert("RGBA")
            data = rgba.tobytes("raw", "RGBA")
            qimg = QImage(
                data, rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888
            ).copy()
            img.close()
            pixmap = QPixmap.fromImage(qimg)

        return {
            "pixmap": pixmap,
            "dpi": dpi,
            "pdf_bytes": pdf_bytes,
            "pdf_page_index": pdf_page_idx,
            "pdf_rotation": 0,
            "pdf_crop_norm": None,
            "source_filename": p.name,
            "source_stem": p.stem,
            "source_dir": str(p.parent),
        }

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
            new_bg = self._load_raster_or_pdf_file(path)
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.open.title"), self.tr("err.open.msg", err=exc))
            return

        if new_bg is None:
            return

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
            "source_filename": self.source_filename,
            "source_stem": self.source_stem,
            "source_dir": self.source_dir,
        }

        marker_changes = []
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
            self.loc, cur_w, cur_h, self.bg_dpi, is_pdf=(self.pdf_bytes is not None), parent=self
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        new_dpi = dlg.dpi_spin.value()
        if new_dpi == self.bg_dpi:
            return

        ratio = new_dpi / float(self.bg_dpi)
        scale_diameter = dlg.scale_markers_cb.isChecked()
        old_bg = self._capture_background_state()

        try:
            if self.pdf_bytes is not None:
                new_pixmap = self._render_pdf_page(
                    self.pdf_bytes,
                    self.pdf_page_index,
                    new_dpi,
                    self.pdf_rotation,
                    self.pdf_crop_norm,
                )
            else:
                nw = max(1, int(round(cur_w * ratio)))
                nh = max(1, int(round(cur_h * ratio)))
                new_pixmap = self.bg_pixmap.scaled(
                    nw, nh, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.dpi.title"), self.tr("err.dpi.msg", err=exc))
            return

        new_bg = {
            "pixmap": new_pixmap,
            "dpi": new_dpi,
            "pdf_bytes": self.pdf_bytes,
            "pdf_page_index": self.pdf_page_index,
            "pdf_rotation": self.pdf_rotation,
            "pdf_crop_norm": self.pdf_crop_norm,
            "source_filename": self.source_filename,
            "source_stem": self.source_stem,
            "source_dir": self.source_dir,
        }

        marker_changes = []
        for m in self._all_markers():
            old_s = m.get_state()
            new_s = copy.deepcopy(old_s)
            new_s["x"] = old_s["x"] * ratio
            new_s["y"] = old_s["y"] * ratio
            if scale_diameter:
                new_s["diameter"] = max(14.0, old_s["diameter"] * ratio)
            marker_changes.append((m, old_s, new_s))

        if scale_diameter:
            self.cur_diameter = max(14, int(round(self.cur_diameter * ratio)))
            self._set_diameter_controls(self.cur_diameter)
            self._sync_ghost()

        cmd = TransformBackgroundCommand(
            self, self.tr("cmd.change_dpi", dpi=new_dpi), old_bg, new_bg, marker_changes, []
        )
        self.undo_stack.push(cmd)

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
                    if ok and new_name.strip():
                        layer["name"] = new_name.strip()
                        self.refresh_layer_tree()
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
            new_id = str(uuid.uuid4())
            self.layers.append({"id": new_id, "name": name.strip(), "visible": True})
            self.active_layer_id = new_id
            self._expanded_layer_ids.add(new_id)
            self.refresh_layer_tree()

    def delete_active_layer(self):
        if len(self.layers) <= 1:
            QMessageBox.information(
                self, self.tr("dlg.del_layer.min_title"), self.tr("dlg.del_layer.min_msg")
            )
            return
        target_id = self.active_layer_id
        markers_in_layer = [m for m in self._all_markers() if m.layer_id == target_id]
        if markers_in_layer:
            ans = QMessageBox.question(
                self,
                self.tr("dlg.del_layer.confirm_title"),
                self.tr("dlg.del_layer.confirm_msg", count=len(markers_in_layer)),
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
            for m in markers_in_layer:
                self.scene.removeItem(m)
            self.undo_stack.clear()

        self.layers = [l for l in self.layers if l["id"] != target_id]
        self._expanded_layer_ids.discard(target_id)
        self.active_layer_id = self.layers[-1]["id"]
        self.refresh_layer_tree()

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
            event.accept()
        else:
            event.ignore()

    def new_project(self):
        if not self._confirm_discard_changes():
            return

        if self.view.mode == "crop":
            self.set_editor_mode("place")

        for m in self._all_markers():
            self.scene.removeItem(m)

        self.undo_stack.clear()
        self.undo_stack.setClean()

        self.bg_pixmap = QPixmap()
        self.bg_item.setPixmap(QPixmap())
        self.bg_item.setVisible(False)
        self.scene.setSceneRect(QRectF(0.0, 0.0, 0.0, 0.0))
        self.bg_dpi = 150
        self.pdf_bytes = None
        self.pdf_page_index = 0
        self.pdf_rotation = 0
        self.pdf_crop_norm = None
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
        self._sync_ghost()
        self.set_editor_mode("place")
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
        self.bg_dpi = loaded["dpi"]
        self.source_filename = loaded["source_filename"]
        self.source_stem = loaded["source_stem"]
        self.source_dir = loaded["source_dir"]
        self.current_project_path = None
        self.bg_visible = True

        self._set_background_pixmap(loaded["pixmap"], fit=True)
        self.refresh_layer_tree()
        self._sync_ghost()
        self._update_window_title()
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
            loaded = self._load_raster_or_pdf_file(path)
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.open.title"), self.tr("err.open.msg", err=exc))
            return
        if loaded is None:
            return
        self._add_recent_file(path)
        self._apply_loaded_background(loaded, Path(path).name, force_clean=force_clean)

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
            qimg = self.bg_pixmap.toImage()
            buf = QBuffer()
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            ok = qimg.save(buf, "PNG")
            buf.close()
            png_bytes = bytes(buf.data())
            if not ok or not png_bytes:
                raise RuntimeError("Failed to encode background image to PNG.")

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

            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("background.png", png_bytes)
                if self.pdf_bytes is not None:
                    zf.writestr("source.pdf", self.pdf_bytes)
                zf.writestr("annotations.json", json.dumps(meta, ensure_ascii=False, indent=2))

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

        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
                png_bytes = zf.read("background.png") if "background.png" in names else b""
                meta = json.loads(zf.read("annotations.json").decode("utf-8"))
                pdf_bytes = zf.read("source.pdf") if "source.pdf" in names else None

            qimg = QImage.fromData(QByteArray(png_bytes)) if png_bytes else QImage()
            if qimg.isNull() and png_bytes:
                pil_img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
                raw = pil_img.tobytes("raw", "RGBA")
                qimg = QImage(
                    raw, pil_img.width, pil_img.height, pil_img.width * 4, QImage.Format.Format_RGBA8888
                ).copy()
                pil_img.close()

            pixmap = QPixmap.fromImage(qimg) if not qimg.isNull() else QPixmap()
            if pixmap.isNull() and pdf_bytes is not None:
                raw_crop = meta.get("pdf_crop_norm")
                pixmap = self._render_pdf_page(
                    pdf_bytes,
                    int(meta.get("pdf_page_index", 0)),
                    int(meta.get("bg_dpi", 150)),
                    int(meta.get("pdf_rotation", 0)),
                    tuple(raw_crop) if raw_crop else None,
                )
            if pixmap.isNull():
                raise RuntimeError("Background image in .bproj archive is empty or invalid.")

            for m in self._all_markers():
                self.scene.removeItem(m)
            self.undo_stack.clear()
            self.undo_stack.setClean()

            self.source_stem = meta.get("source_stem") or Path(path).stem
            self.source_filename = meta.get("source_filename") or f"{self.source_stem}.png"
            self.source_dir = str(Path(path).parent)
            self.bg_dpi = int(meta.get("bg_dpi", 150))
            self.pdf_bytes = pdf_bytes
            self.pdf_page_index = int(meta.get("pdf_page_index", 0))
            self.pdf_rotation = int(meta.get("pdf_rotation", 0))
            raw_crop = meta.get("pdf_crop_norm")
            self.pdf_crop_norm = tuple(raw_crop) if raw_crop else None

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
            self._set_background_pixmap(pixmap, fit=True)
            self._apply_layer_visibility()
            self.refresh_layer_tree()
            self._sync_ghost()
            self._update_window_title()
            self.statusBar().showMessage(self.tr("status.proj_loaded", name=Path(path).name))
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.load.title"), self.tr("err.load.msg", err=exc))

    def _render_scene_to_image(self) -> QImage:
        w = self.bg_pixmap.width()
        h = self.bg_pixmap.height()
        source_rect = QRectF(0.0, 0.0, float(w), float(h))

        selected_backup = self.scene.selectedItems()
        self.scene.clearSelection()
        ghost_was_visible = self.view.ghost_item.isVisible()
        self.view.ghost_item.setVisible(False)
        crop_was_visible = self.view.crop_item.isVisible() if self.view.crop_item else False
        if self.view.crop_item:
            self.view.crop_item.setVisible(False)

        try:
            image = QImage(w, h, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.white)
            painter = QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            self.scene.render(painter, source_rect, source_rect)
            painter.end()
            return image
        finally:
            for item in selected_backup:
                item.setSelected(True)
            self.view.ghost_item.setVisible(ghost_was_visible)
            if self.view.crop_item:
                self.view.crop_item.setVisible(crop_was_visible)

    def copy_result_to_clipboard(self):
        if self.bg_pixmap.isNull():
            QMessageBox.warning(self, self.tr("act.copy_export"), self.tr("msg.warn.no_bg_clip"))
            return
        image = self._render_scene_to_image()
        QApplication.clipboard().setImage(image)
        self.statusBar().showMessage(self.tr("status.clip_copied"))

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

        w = self.bg_pixmap.width()
        h = self.bg_pixmap.height()
        source_rect = QRectF(0.0, 0.0, float(w), float(h))

        selected_backup = self.scene.selectedItems()
        self.scene.clearSelection()
        ghost_was_visible = self.view.ghost_item.isVisible()
        self.view.ghost_item.setVisible(False)
        crop_was_visible = self.view.crop_item.isVisible() if self.view.crop_item else False
        if self.view.crop_item:
            self.view.crop_item.setVisible(False)

        try:
            if ext == ".pdf":
                writer = QPdfWriter(path)
                writer.setResolution(self.bg_dpi)
                w_pt = float(w) * 72.0 / float(self.bg_dpi)
                h_pt = float(h) * 72.0 / float(self.bg_dpi)
                writer.setPageSize(QPageSize(QSizeF(w_pt, h_pt), QPageSize.Unit.Point))
                writer.setPageMargins(QMarginsF(0.0, 0.0, 0.0, 0.0))
                painter = QPainter(writer)
                target_rect = QRectF(0.0, 0.0, float(writer.width()), float(writer.height()))
                self.scene.render(painter, target_rect, source_rect)
                painter.end()
            else:
                image = QImage(w, h, QImage.Format.Format_ARGB32)
                image.fill(Qt.GlobalColor.white)
                painter = QPainter(image)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                self.scene.render(painter, source_rect, source_rect)
                painter.end()

                if ext in (".tif", ".tiff"):
                    buf = QBuffer()
                    buf.open(QIODevice.OpenModeFlag.WriteOnly)
                    image.save(buf, "PNG")
                    buf.close()
                    pil_img = Image.open(io.BytesIO(bytes(buf.data()))).convert("RGB")
                    pil_img.save(path, format="TIFF", compression="tiff_lzw", dpi=(self.bg_dpi, self.bg_dpi))
                elif ext in (".jpg", ".jpeg"):
                    image.save(path, "JPEG", 95)
                else:
                    image.save(path, "PNG")

            self.statusBar().showMessage(self.tr("status.export_done", path=path))
        except Exception as exc:
            QMessageBox.critical(self, self.tr("err.export.title"), self.tr("err.export.msg", err=exc))
        finally:
            for item in selected_backup:
                item.setSelected(True)
            self.view.ghost_item.setVisible(ghost_was_visible)
            if self.view.crop_item:
                self.view.crop_item.setVisible(crop_was_visible)


def register_bproj_association():
    """Zaregistruje příponu .bproj pro aktuálního uživatele (HKCU, bez admin práv)."""
    if sys.platform != "win32":
        return

    import ctypes
    import winreg

    ext = ".bproj"
    prog_id = "DRW_Ballooning.Project"
    description = "DRW Ballooning Project"

    if getattr(sys, "frozen", False):
        exe_path = str(Path(sys.executable).resolve())
        command = f'"{exe_path}" "%1"'
        icon_value = f'"{exe_path}",0'
    else:
        py_exe = str(Path(sys.executable).resolve())
        script_path = str(Path(__file__).resolve())
        command = f'"{py_exe}" "{script_path}" "%1"'
        ico_path = get_app_dir() / "app_icon.ico"
        icon_value = f'"{ico_path}",0' if ico_path.exists() else f'"{py_exe}",0'

    try:
        # Přeskočí zápis, pokud cesta v registrech už odpovídá aktuálnímu umístění .exe
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\shell\open\command") as k:
                current_cmd, _ = winreg.QueryValueEx(k, "")
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{ext}") as k:
                current_prog, _ = winreg.QueryValueEx(k, "")
            if current_cmd == command and current_prog == prog_id:
                return
        except OSError:
            pass

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{ext}") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, prog_id)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, description)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\DefaultIcon") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, icon_value)

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, rf"Software\Classes\{prog_id}\shell\open\command") as k:
            winreg.SetValueEx(k, "", 0, winreg.REG_SZ, command)

        # Okamžitá aktualizace ikon a asociací ve Windows Exploreru
        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
    except Exception:
        pass


def main():
    register_bproj_association()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setWindowIcon(create_direction_icon(135, QColor("#E51C23"), QColor("#FFFFFF")))
    window = MainWindow()
    window.show()

    if len(sys.argv) > 1:
        arg_path = Path(sys.argv[1])
        if arg_path.is_file():
            QTimer.singleShot(0, lambda p=str(arg_path.resolve()): window.handle_dropped_file(p))

    sys.exit(app.exec())


if __name__ == "__main__":
    main()