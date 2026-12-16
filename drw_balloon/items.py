import math

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QGraphicsItem, QStyleOptionGraphicsItem

from .dimension_detector import (
    DetectedDimension,
    RawOcrBox,
    compose_specification,
    extract_gdt_tolerance_value,
)
from .geometry import build_marker_geometry, paint_marker


class MarkerItem(QGraphicsItem):
    """Editovatelný vektorový objekt značky na plátně včetně volitelně navázaných dat kóty."""

    def __init__(
        self,
        text: str = "1",
        diameter: float = 36.0,
        angle: int | None = 45,
        border_color: str = "#E51C23",
        fill_color: str = "#FFFFFF",
        text_color: str = "#000000",
        layer_id: str = "",
        dim_kind: str = "",
        dim_nominal: str = "",
        dim_tol_upper: str = "",
        dim_tol_lower: str = "",
        dim_spec: str = "",
        dim_spec_custom: bool = False,
        dim_zone: str = "",
        dim_source: str = "manual",
        dim_confidence: float = 0.0,
        dim_raw_text: str = "",
        dim_rect: tuple[float, float, float, float] | None = None,
    ):
        super().__init__()
        self.text = text
        self.diameter = float(diameter)
        self.angle: int | None = None if angle is None else (int(angle) % 360)
        self.border_color = QColor(border_color)
        self.fill_color = QColor(fill_color)
        self.text_color = QColor(text_color)
        self.layer_id = layer_id

        # Metadata navázané detekované (nebo ručně upravené) kóty
        self.dim_kind = str(dim_kind)
        self.dim_nominal = str(dim_nominal)
        self.dim_tol_upper = str(dim_tol_upper)
        self.dim_tol_lower = str(dim_tol_lower)
        self.dim_spec = str(dim_spec) if dim_spec else compose_specification(
            self.dim_kind, self.dim_nominal, self.dim_tol_upper, self.dim_tol_lower
        )
        self.dim_spec_custom = bool(dim_spec_custom)
        self.dim_zone = str(dim_zone)
        self.dim_source = str(dim_source) if dim_source else "manual"
        self.dim_confidence = float(dim_confidence)
        self.dim_raw_text = str(dim_raw_text)
        self.dim_rect: tuple[float, float, float, float] | None = (
            tuple(float(v) for v in dim_rect) if dim_rect is not None else None
        )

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

    def effective_spec(self) -> str:
        if self.dim_spec:
            return self.dim_spec
        return compose_specification(
            self.dim_kind, self.dim_nominal, self.dim_tol_upper, self.dim_tol_lower
        )

    def apply_detected_dimension(self, det: DetectedDimension):
        self.dim_kind = det.kind
        if det.kind == "gdt":
            spec = compose_specification("gdt", det.nominal, det.tol_upper, det.tol_lower)
            self.dim_spec = spec
            self.dim_nominal = "0"
            self.dim_tol_upper = extract_gdt_tolerance_value(spec)
            self.dim_tol_lower = ""
        else:
            self.dim_nominal = det.nominal
            tu = (det.tol_upper or "").strip()
            tl = (det.tol_lower or "").strip()
            if tu.startswith("±") and not tl and len(tu) > 1:
                mag = tu[1:].strip()
                tu, tl = f"+{mag}", f"-{mag}"
            self.dim_tol_upper = tu
            self.dim_tol_lower = tl
            self.dim_spec = det.spec or compose_specification(det.kind, det.nominal, tu, tl)
        self.dim_spec_custom = False
        self.dim_zone = det.zone
        self.dim_source = det.source
        self.dim_confidence = float(det.confidence)
        self.dim_raw_text = det.raw_text
        self.dim_rect = tuple(float(v) for v in det.rect)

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
            "dim_kind": self.dim_kind,
            "dim_nominal": self.dim_nominal,
            "dim_tol_upper": self.dim_tol_upper,
            "dim_tol_lower": self.dim_tol_lower,
            "dim_spec": self.dim_spec,
            "dim_spec_custom": bool(self.dim_spec_custom),
            "dim_zone": self.dim_zone,
            "dim_source": self.dim_source,
            "dim_confidence": float(self.dim_confidence),
            "dim_raw_text": self.dim_raw_text,
            "dim_rect": list(self.dim_rect) if self.dim_rect is not None else None,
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
        if "dim_kind" in state:
            self.dim_kind = str(state["dim_kind"] or "")
        if "dim_nominal" in state:
            self.dim_nominal = str(state["dim_nominal"] or "")
        if "dim_tol_upper" in state:
            self.dim_tol_upper = str(state["dim_tol_upper"] or "")
        if "dim_tol_lower" in state:
            self.dim_tol_lower = str(state["dim_tol_lower"] or "")
        if "dim_spec" in state:
            self.dim_spec = str(state["dim_spec"] or "")
        else:
            self.dim_spec = compose_specification(
                self.dim_kind, self.dim_nominal, self.dim_tol_upper, self.dim_tol_lower
            )
            if self.dim_kind == "gdt" and self.dim_spec:
                self.dim_nominal = "0"
                self.dim_tol_upper = extract_gdt_tolerance_value(self.dim_spec)
                self.dim_tol_lower = ""
        if "dim_spec_custom" in state:
            self.dim_spec_custom = bool(state["dim_spec_custom"])
        else:
            self.dim_spec_custom = False
        if "dim_zone" in state:
            self.dim_zone = str(state["dim_zone"] or "")
        if "dim_source" in state:
            self.dim_source = str(state["dim_source"] or "manual")
        if "dim_confidence" in state:
            self.dim_confidence = float(state["dim_confidence"] or 0.0)
        if "dim_raw_text" in state:
            self.dim_raw_text = str(state["dim_raw_text"] or "")
        if "dim_rect" in state:
            raw_rect = state["dim_rect"]
            if isinstance(raw_rect, (list, tuple)) and len(raw_rect) == 4:
                self.dim_rect = (
                    float(raw_rect[0]),
                    float(raw_rect[1]),
                    float(raw_rect[2]),
                    float(raw_rect[3]),
                )
            else:
                self.dim_rect = None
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
        self.disabled_gray: bool = False
        self.setZValue(1000.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._bounds = QRectF()
        self.sync_props(self.text, self.diameter, self.angle, self.border_color, self.fill_color, self.text_color)

    @staticmethod
    def _to_grayscale(color: QColor) -> QColor:
        lum = int(round(0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()))
        return QColor(lum, lum, lum, color.alpha())

    def sync_props(self, text, diameter, angle, border_color, fill_color, text_color, disabled_gray: bool = False):
        self.prepareGeometryChange()
        self.text = text
        self.diameter = float(diameter)
        self.angle = None if angle is None else (int(angle) % 360)
        self.border_color = QColor(border_color)
        self.fill_color = QColor(fill_color)
        self.text_color = QColor(text_color)
        self.disabled_gray = bool(disabled_gray)
        outer_path, _, _ = build_marker_geometry(self.diameter, self.angle)
        self._bounds = outer_path.boundingRect().adjusted(-4.0, -4.0, 4.0, 4.0)
        self.update()

    def boundingRect(self) -> QRectF:
        return self._bounds

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        if self.disabled_gray:
            border_c = self._to_grayscale(self.border_color)
            fill_c = self._to_grayscale(self.fill_color)
            text_c = self._to_grayscale(self.text_color)
            opacity = 0.32
        else:
            border_c = self.border_color
            fill_c = self.fill_color
            text_c = self.text_color
            opacity = 0.6
        paint_marker(
            painter,
            self.diameter,
            self.angle,
            self.text,
            border_c,
            fill_c,
            text_c,
            opacity=opacity,
        )


class AwareTargetOverlayItem(QGraphicsItem):
    """
    Interaktivní vrstva pro Aware Ballooning a obousměrné zvýraznění vybraných značek:
    - Tónuje přímo tmavé tahy textu kóty / GD&T na podkladu (bílý papír zůstává čistý,
      žádné ohraničující rámečky ani plovoucí štítky přes výkres).
    - 90° kužel detekční oblasti je ve výchozím stavu skrytý a zobrazí se pouze pokud
      uživatel zapne nastavení v menu Zobrazení.
    """

    def __init__(self):
        super().__init__()
        self.setZValue(950.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

        self._bg_pixmap: QPixmap = QPixmap()
        self._tint_cache: dict[tuple[int, int, int, int, str], QPixmap] = {}
        self._show_cone: bool = False

        # Stav pro živé zaměřování při vkládání v režimu Place Aware Balloon
        self._live_active: bool = False
        self._tip_pos: QPointF = QPointF()
        self._angle_deg: int | None = 45
        self._cone_radius: float = 96.0
        self._matched: DetectedDimension | None = None
        self._snapped_pos: QPointF | None = None

        # Navázané regiony pro aktuálně vybrané značky (obousměrná vazba plátno <-> levý panel)
        self._selected_links: list[tuple[QPointF, tuple[float, float, float, float], str]] = []
        self._bounds = QRectF()

    def set_background_pixmap(self, pixmap: QPixmap):
        self._bg_pixmap = pixmap
        self._tint_cache.clear()
        self.update()

    def set_show_cone(self, show: bool):
        show_b = bool(show)
        if self._show_cone != show_b:
            self.prepareGeometryChange()
            self._show_cone = show_b
            self._recompute_bounds()
            self.update()

    def set_live_state(
        self,
        active: bool,
        tip_pos: QPointF | None = None,
        angle_deg: int | None = None,
        diameter: float = 36.0,
        matched: DetectedDimension | None = None,
        snapped_pos: tuple[float, float] | None = None,
    ):
        self.prepareGeometryChange()
        self._live_active = active and tip_pos is not None
        if tip_pos is not None:
            self._tip_pos = QPointF(tip_pos)
        self._angle_deg = angle_deg
        self._cone_radius = max(float(diameter) * 3.2, 96.0)
        self._matched = matched if self._live_active else None
        self._snapped_pos = QPointF(snapped_pos[0], snapped_pos[1]) if (self._live_active and snapped_pos) else None
        self._recompute_bounds()
        self.update()

    def clear_live_state(self):
        if not self._live_active and self._matched is None:
            return
        self.prepareGeometryChange()
        self._live_active = False
        self._matched = None
        self._snapped_pos = None
        self._recompute_bounds()
        self.update()

    def set_selected_links(self, links: list[tuple[QPointF, tuple[float, float, float, float], str]]):
        self.prepareGeometryChange()
        self._selected_links = list(links)
        self._recompute_bounds()
        self.update()

    def _recompute_bounds(self):
        bounds = QRectF()
        if self._live_active:
            if self._show_cone:
                r = self._cone_radius + 16.0
                bounds = bounds.united(
                    QRectF(self._tip_pos.x() - r, self._tip_pos.y() - r, 2.0 * r, 2.0 * r)
                )
            if self._matched is not None:
                x, y, w, h = self._matched.rect
                bounds = bounds.united(QRectF(x - 6.0, y - 6.0, w + 12.0, h + 12.0))
        for _, rect, _ in self._selected_links:
            x, y, w, h = rect
            bounds = bounds.united(QRectF(x - 6.0, y - 6.0, w + 12.0, h + 12.0))
        self._bounds = bounds

    def boundingRect(self) -> QRectF:
        return self._bounds

    def _get_tinted_text_patch(
        self, rect_t: tuple[float, float, float, float], color_hex: str
    ) -> tuple[QRectF, QPixmap] | None:
        """
        Vytvoří (a kešuje) obarvenou masku tmavých tahů textu z podkladového výkresu
        v zadaném regionu. Světlý papír má alpha=0, takže se zbarví pouze samotné znaky a čáry.
        """
        if self._bg_pixmap.isNull():
            return None

        bw = self._bg_pixmap.width()
        bh = self._bg_pixmap.height()
        rx, ry, rw, rh = rect_t
        pad = 2
        ix0 = max(0, int(math.floor(rx)) - pad)
        iy0 = max(0, int(math.floor(ry)) - pad)
        ix1 = min(bw, int(math.ceil(rx + rw)) + pad)
        iy1 = min(bh, int(math.ceil(ry + rh)) + pad)
        pw = ix1 - ix0
        ph = iy1 - iy0
        if pw <= 0 or ph <= 0:
            return None

        key = (ix0, iy0, pw, ph, color_hex)
        cached = self._tint_cache.get(key)
        if cached is not None:
            return QRectF(float(ix0), float(iy0), float(pw), float(ph)), cached

        crop_img = self._bg_pixmap.copy(QRect(ix0, iy0, pw, ph)).toImage().convertToFormat(
            QImage.Format.Format_RGBA8888
        )
        bpl = crop_img.bytesPerLine()
        raw = bytes(crop_img.constBits())
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((ph, bpl))[:, : pw * 4].reshape((ph, pw, 4))

        # Jas pixelu -> tmavý inkoust dostane plnou barvu, světlý papír zůstane plně průhledný
        lum = (
            0.299 * arr[:, :, 0].astype(np.float32)
            + 0.587 * arr[:, :, 1].astype(np.float32)
            + 0.114 * arr[:, :, 2].astype(np.float32)
        )
        ink = np.clip((235.0 - lum) / 145.0, 0.0, 1.0)
        alpha = (ink * 255.0).astype(np.uint8)

        c = QColor(color_hex)
        out = np.empty((ph, pw, 4), dtype=np.uint8)
        out[:, :, 0] = c.red()
        out[:, :, 1] = c.green()
        out[:, :, 2] = c.blue()
        out[:, :, 3] = alpha

        out_bytes = out.tobytes()
        tinted_img = QImage(out_bytes, pw, ph, pw * 4, QImage.Format.Format_RGBA8888).copy()
        pm = QPixmap.fromImage(tinted_img)

        if len(self._tint_cache) > 256:
            self._tint_cache.clear()
        self._tint_cache[key] = pm
        return QRectF(float(ix0), float(iy0), float(pw), float(ph)), pm

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        if not self._live_active and not self._selected_links:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # 1. Obousměrné barevné zvýraznění textu kót pro vybrané značky (modrý odstín)
        for _, rect_t, _ in self._selected_links:
            patch = self._get_tinted_text_patch(rect_t, "#0078D7")
            if patch is not None:
                target_rect, pm = patch
                painter.drawPixmap(target_rect.topLeft(), pm)

        # 2. Volitelný 90° kužel detekce (ve výchozím stavu skrytý, zapíná se v menu Zobrazení)
        if self._live_active and self._show_cone:
            anchor_pt = self._snapped_pos if self._snapped_pos is not None else self._tip_pos
            if self._angle_deg is not None:
                r = self._cone_radius
                theta_rad = math.radians(self._angle_deg % 360)
                start_rad = theta_rad - math.pi * 0.25
                qt_start_deg = -(self._angle_deg - 45.0)

                cone = QPainterPath()
                cone.moveTo(anchor_pt)
                cone.lineTo(
                    anchor_pt.x() + r * math.cos(start_rad),
                    anchor_pt.y() + r * math.sin(start_rad),
                )
                cone.arcTo(
                    QRectF(anchor_pt.x() - r, anchor_pt.y() - r, 2.0 * r, 2.0 * r),
                    qt_start_deg,
                    -90.0,
                )
                cone.closeSubpath()

                cone_color = QColor("#16A34A") if self._matched is not None else QColor("#64748B")
                cone_fill = (
                    QColor(22, 163, 74, 22) if self._matched is not None else QColor(100, 116, 139, 16)
                )
                cone_pen = QPen(cone_color, 1.1, Qt.PenStyle.DashLine)
                cone_pen.setCosmetic(True)
                painter.setPen(cone_pen)
                painter.setBrush(QBrush(cone_fill))
                painter.drawPath(cone)
            else:
                r = max(self._cone_radius * 0.5, 52.0)
                cone_color = QColor("#16A34A") if self._matched is not None else QColor("#64748B")
                cone_pen = QPen(cone_color, 1.1, Qt.PenStyle.DashLine)
                cone_pen.setCosmetic(True)
                painter.setPen(cone_pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(anchor_pt, r, r)

        # 3. Živé tónování textu zaměřené kóty při Place Aware Balloon (smaragdově zelený odstín)
        if self._live_active and self._matched is not None:
            patch = self._get_tinted_text_patch(self._matched.rect, "#16A34A")
            if patch is not None:
                target_rect, pm = patch
                if self._matched.quad and len(self._matched.quad) >= 3:
                    painter.save()
                    clip_path = QPainterPath()
                    clip_path.addPolygon(QPolygonF([QPointF(px, py) for px, py in self._matched.quad]))
                    clip_path.closeSubpath()
                    painter.setClipPath(clip_path)
                    painter.drawPixmap(target_rect.topLeft(), pm)
                    painter.restore()
                else:
                    painter.drawPixmap(target_rect.topLeft(), pm)

        painter.restore()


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


class DebugDetectionsOverlayItem(QGraphicsItem):
    """Debug vrstva zobrazující detekované bounding boxy kót, tolerancí a GD&T na plátně."""

    _KIND_COLORS: dict[str, tuple[QColor, QColor]] = {
        "dimension": (QColor(0, 120, 215, 42), QColor("#0078D7")),
        "gdt": (QColor(142, 36, 170, 48), QColor("#8E24AA")),
        "thread": (QColor(27, 138, 75, 42), QColor("#1B8A4B")),
        "surface": (QColor(230, 126, 0, 42), QColor("#E67E00")),
        "chamfer": (QColor(0, 137, 150, 42), QColor("#008996")),
    }

    def __init__(self):
        super().__init__()
        self.setZValue(850.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._detections: list[DetectedDimension] = []
        self._hovered_uid: str | None = None
        self._bounds = QRectF()

    def set_detections(self, detections: list[DetectedDimension]):
        self.prepareGeometryChange()
        self._detections = list(detections)
        self._hovered_uid = None
        bounds = QRectF()
        for det in self._detections:
            x, y, w, h = det.rect
            bounds = bounds.united(QRectF(x - 6.0, y - 28.0, w + 240.0, h + 36.0))
        self._bounds = bounds
        self.update()

    def set_hovered_uid(self, uid: str | None):
        if self._hovered_uid != uid:
            self._hovered_uid = uid
            self.update()

    def hit_test(self, pos: QPointF, pad: float = 3.0) -> DetectedDimension | None:
        """Vrátí nejmenší detekci pod kurzorem (pro hover zvýraznění a kliknutí)."""
        best: DetectedDimension | None = None
        best_area = 1e18
        for det in self._detections:
            x, y, w, h = det.rect
            r = QRectF(x - pad, y - pad, w + 2.0 * pad, h + 2.0 * pad)
            if not r.contains(pos):
                continue
            if det.quad and len(det.quad) >= 3:
                poly = QPolygonF([QPointF(px, py) for px, py in det.quad])
                if not poly.containsPoint(pos, Qt.FillRule.OddEvenFill):
                    # Malá tolerance okolo hran otočeného polygonu
                    if not poly.boundingRect().adjusted(-pad, -pad, pad, pad).contains(pos):
                        continue
            area = w * h
            if area < best_area:
                best_area = area
                best = det
        return best

    def detections(self) -> list[DetectedDimension]:
        return self._detections

    def boundingRect(self) -> QRectF:
        return self._bounds

    def _paint_single(
        self,
        painter: QPainter,
        det: DetectedDimension,
        inv_lod: float,
        fm: QFontMetricsF,
        is_hovered: bool,
    ):
        fill_c, stroke_c = self._KIND_COLORS.get(
            det.kind, (QColor(0, 120, 215, 42), QColor("#0078D7"))
        )
        if is_hovered:
            fill_c = QColor(stroke_c.red(), stroke_c.green(), stroke_c.blue(), 95)

        x, y, w, h = det.rect
        box = QRectF(x, y, w, h)

        pen = QPen(stroke_c, 3.0 if is_hovered else 1.8)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill_c))
        if det.quad and len(det.quad) >= 3:
            painter.drawPolygon(QPolygonF([QPointF(px, py) for px, py in det.quad]))
        else:
            painter.drawRect(box)

        if det.tol_upper or det.tol_lower:
            tol_part = f" [{det.tol_upper} / {det.tol_lower}]" if det.tol_lower else f" [{det.tol_upper}]"
        else:
            tol_part = ""

        conf_pct = f" {det.confidence * 100:.0f}%"
        label_main = det.spec if det.spec else f"{det.nominal}{tol_part}"
        if is_hovered:
            tag = f"{label_main} ({det.zone}) | {det.source.upper()}{conf_pct}"
        else:
            tag = f"{label_main} ({det.zone}){conf_pct}"

        pad_x = 4.0 * inv_lod
        pad_y = 1.5 * inv_lod
        tw = fm.horizontalAdvance(tag) + 2.0 * pad_x
        th = fm.height() + 2.0 * pad_y
        tag_y = y - th - 1.5 * inv_lod
        if tag_y < 0.0:
            tag_y = y + h + 1.5 * inv_lod
        tag_rect = QRectF(x, tag_y, tw, th)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(stroke_c))
        painter.drawRoundedRect(tag_rect, 2.5 * inv_lod, 2.5 * inv_lod)

        painter.setPen(QPen(QColor("#FFFFFF")))
        painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, tag)

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        if not self._detections:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        lod = option.levelOfDetailFromTransform(painter.worldTransform())
        inv_lod = 1.0 / max(lod, 0.15)

        font = QFont("Segoe UI", 8)
        font.setBold(True)
        font.setPointSizeF(8.0 * inv_lod)
        painter.setFont(font)
        fm = QFontMetricsF(font)

        hovered_det: DetectedDimension | None = None
        for det in self._detections:
            if det.uid == self._hovered_uid:
                hovered_det = det
                continue
            self._paint_single(painter, det, inv_lod, fm, is_hovered=False)

        if hovered_det is not None:
            self._paint_single(painter, hovered_det, inv_lod, fm, is_hovered=True)

        painter.restore()


class RawOcrDebugOverlayItem(QGraphicsItem):
    """
    Tajná debug vrstva (Ctrl+D) vykreslující VŠECHNY surové OCR boxy ze všech průchodů
    (0°, 90°, +45°, -45°) včetně jejich přesného textu, jistoty (%) a stavu (kept/replaced/bp/low).
    """

    _PASS_COLORS: dict[str, tuple[QColor, QColor]] = {
        "0°": (QColor("#C026D3"), QColor(192, 38, 211, 26)),
        "90°": (QColor("#0284C7"), QColor(2, 132, 199, 26)),
        "+45°": (QColor("#059669"), QColor(5, 150, 105, 28)),
        "-45°": (QColor("#D97706"), QColor(217, 119, 6, 28)),
    }
    _DROPPED_COLOR = (QColor("#94A3B8"), QColor(148, 163, 184, 16))
    _VECTOR_COLOR = (QColor("#64748B"), QColor(100, 116, 139, 18))
    _STATUS_SHORT: dict[str, str] = {
        "replaced": "repl",
        "boilerplate": "bp",
        "low_conf": "low",
        "vector": "vec",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._boxes: list[RawOcrBox] = []
        self._bounds = QRectF()
        self.setZValue(980.0)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def set_boxes(self, boxes: list[RawOcrBox]):
        self.prepareGeometryChange()
        self._boxes = list(boxes)
        if not self._boxes:
            self._bounds = QRectF()
        else:
            x0 = min(b.rect[0] for b in self._boxes) - 80.0
            y0 = min(b.rect[1] for b in self._boxes) - 80.0
            x1 = max(b.rect[0] + b.rect[2] for b in self._boxes) + 240.0
            y1 = max(b.rect[1] + b.rect[3] for b in self._boxes) + 80.0
            self._bounds = QRectF(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0))
        self.update()

    def box_count(self) -> int:
        return len(self._boxes)

    def boundingRect(self) -> QRectF:
        return self._bounds

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None):
        if not self._boxes:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        lod = option.levelOfDetailFromTransform(painter.worldTransform())
        inv_lod = 1.0 / max(lod, 0.15)

        font = QFont("Consolas", 7)
        font.setBold(True)
        font.setPointSizeF(7.5 * inv_lod)
        painter.setFont(font)
        fm = QFontMetricsF(font)

        # Nejprve vyřazené boxy (přerušovaně a tlumeně), potom ponechané (plně navrchu)
        ordered = [b for b in self._boxes if b.status != "kept"] + [
            b for b in self._boxes if b.status == "kept"
        ]
        for b in ordered:
            is_kept = b.status == "kept"
            if is_kept:
                stroke_c, fill_c = self._PASS_COLORS.get(
                    b.pass_label, (QColor("#C026D3"), QColor(192, 38, 211, 24))
                )
            elif b.status == "vector":
                stroke_c, fill_c = self._VECTOR_COLOR
            else:
                stroke_c, fill_c = self._DROPPED_COLOR
            pen_style = Qt.PenStyle.SolidLine if is_kept else Qt.PenStyle.DashLine
            pen_w = (1.5 if is_kept else 1.0) * inv_lod
            painter.setPen(QPen(stroke_c, pen_w, pen_style))
            painter.setBrush(QBrush(fill_c))

            if len(b.quad) >= 3:
                poly = QPolygonF([QPointF(px, py) for px, py in b.quad])
                painter.drawPolygon(poly)
            else:
                rx, ry, rw, rh = b.rect
                painter.drawRect(QRectF(rx, ry, rw, rh))

            pct = int(round(b.confidence * 100.0))
            st_tag = self._STATUS_SHORT.get(b.status, "")
            suffix = f"{b.pass_label}·{st_tag}" if st_tag else b.pass_label
            label = f"{b.raw_text} ({pct}% {suffix})"

            pad_x = 3.5 * inv_lod
            pad_y = 1.2 * inv_lod
            tw = fm.horizontalAdvance(label) + 2.0 * pad_x
            th = fm.height() + 2.0 * pad_y
            rx, ry, _, rh = b.rect
            tag_y = ry - th - 1.0 * inv_lod if is_kept else ry + rh + 1.0 * inv_lod
            if tag_y < 0.0:
                tag_y = ry + rh + 1.0 * inv_lod
            tag_rect = QRectF(rx, tag_y, tw, th)

            pill_bg = QColor(stroke_c)
            if not is_kept:
                pill_bg.setAlpha(185)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(pill_bg))
            painter.drawRoundedRect(tag_rect, 2.0 * inv_lod, 2.0 * inv_lod)

            painter.setPen(QPen(QColor("#FFFFFF")))
            painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, label)

        painter.restore()
