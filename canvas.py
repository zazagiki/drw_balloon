from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter
from PySide6.QtWidgets import QApplication, QGraphicsScene, QGraphicsView

from config import SUPPORTED_DROP_EXTS
from items import CropOverlayItem, GhostPreviewItem, MarkerItem


class CanvasView(QGraphicsView):
    zoomChanged = Signal(float)
    diameterWheelRequested = Signal(int)
    placeClicked = Signal(QPointF)
    hoverMoved = Signal(QPointF)
    hoverLeft = Signal()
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

        self.mode = "place_aware"  # "crop", "select", "place", "place_aware"
        self.ghost_item = GhostPreviewItem()
        self.ghost_item.setVisible(False)
        self.scene().addItem(self.ghost_item)

        self.snapped_place_pos: QPointF | None = None
        self.last_hover_scene_pos: QPointF | None = None

        self.crop_item: CropOverlayItem | None = None
        self._crop_action: str | None = None
        self._crop_drag_start = QPointF()
        self._crop_rect_start = QRectF()

        self._panning = False
        self._pan_button: Qt.MouseButton | None = None
        self._pan_start = QPoint()
        self._drag_start_positions: dict[MarkerItem, QPointF] = {}

    def is_place_mode(self) -> bool:
        return self.mode in ("place", "place_aware")

    def set_mode(self, mode: str):
        if self.mode == "crop" and mode != "crop":
            self._remove_crop_overlay()

        self.mode = mode
        self.snapped_place_pos = None
        if mode in ("place", "place_aware"):
            self.scene().clearSelection()
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            ctrl_held = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor if ctrl_held else Qt.CursorShape.CrossCursor)
            self.ghost_item.setVisible(not ctrl_held and self.underMouse())
            if mode == "place":
                self.hoverLeft.emit()
        elif mode == "select":
            self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
            self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            self.ghost_item.setVisible(False)
            self.hoverLeft.emit()
        elif mode == "crop":
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            self.ghost_item.setVisible(False)
            self.scene().clearSelection()
            self.hoverLeft.emit()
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
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            delta = event.angleDelta().y() or event.angleDelta().x()
            if delta != 0:
                self.diameterWheelRequested.emit(1 if delta > 0 else -1)
            event.accept()
            return

        angle = event.angleDelta().y()
        if angle != 0:
            step = 1.15 if angle > 0 else 1.0 / 1.15
            self.set_zoom(self.current_zoom() * step)
            event.accept()
        else:
            super().wheelEvent(event)

    def enterEvent(self, event):
        if self.is_place_mode() and not self._panning:
            ctrl_held = bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.ControlModifier)
            self.ghost_item.setVisible(not ctrl_held)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.ghost_item.setVisible(False)
        self.snapped_place_pos = None
        self.last_hover_scene_pos = None
        self.hoverLeft.emit()
        super().leaveEvent(event)

    def contextMenuEvent(self, event):
        event.accept()

    def focusOutEvent(self, event):
        self._stop_panning()
        super().focusOutEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Control and self.is_place_mode() and not self._panning:
            self.ghost_item.setVisible(False)
            self.snapped_place_pos = None
            self.hoverLeft.emit()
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
        if event.key() == Qt.Key.Key_Control and self.is_place_mode() and not self._panning:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            if self.underMouse():
                self.ghost_item.setVisible(True)
                if self.last_hover_scene_pos is not None:
                    self.hoverMoved.emit(self.last_hover_scene_pos)
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event):
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._panning = True
            self._pan_button = event.button()
            self._pan_start = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            self.ghost_item.setVisible(False)
            self.snapped_place_pos = None
            self.hoverLeft.emit()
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

            if self.is_place_mode():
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
                    place_pt = (
                        self.snapped_place_pos
                        if (self.mode == "place_aware" and self.snapped_place_pos is not None)
                        else scene_pos
                    )
                    self.placeClicked.emit(place_pt)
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
        self.last_hover_scene_pos = scene_pos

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

        if self.is_place_mode():
            ctrl_held = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            if ctrl_held:
                self.ghost_item.setVisible(False)
                self.snapped_place_pos = None
                self.hoverLeft.emit()
                hover_item = self.itemAt(event.position().toPoint())
                self.viewport().setCursor(
                    Qt.CursorShape.PointingHandCursor
                    if isinstance(hover_item, MarkerItem)
                    else Qt.CursorShape.ArrowCursor
                )
            else:
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
                self.ghost_item.setPos(scene_pos)
                if not self.ghost_item.isVisible():
                    self.ghost_item.setVisible(True)
                self.hoverMoved.emit(scene_pos)
        elif self.mode == "select":
            self.hoverMoved.emit(scene_pos)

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
