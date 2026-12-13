from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF
from PySide6.QtGui import QUndoCommand

from items import MarkerItem

if TYPE_CHECKING:
    from main_window import MainWindow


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
        self.window.refresh_dimensions_table()

    def undo(self):
        self.item.setSelected(False)
        if self.item.scene() is not None:
            self.window.scene.removeItem(self.item)
        self.window.refresh_layer_tree()
        self.window.refresh_dimensions_table()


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
        self.window.refresh_dimensions_table()

    def undo(self):
        for item in self.items:
            if item.scene() is None:
                self.window.scene.addItem(item)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.refresh_layer_tree()
        self.window.refresh_dimensions_table()


class MoveMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", moves: list[tuple[MarkerItem, QPointF, QPointF]], merge_id: int = -1):
        super().__init__(window.tr("cmd.move_markers"))
        self.window = window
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
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()

    def undo(self):
        for item, old_pos, _ in self.moves:
            item.setPos(old_pos)
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()


class EditMarkersCommand(QUndoCommand):
    def __init__(self, window: "MainWindow", changes: list[tuple[MarkerItem, dict, dict]], merge_id: int = -1):
        super().__init__(window.tr("cmd.edit_markers"))
        self.window = window
        self.changes = changes
        self._merge_id = merge_id

    def id(self) -> int:
        return self._merge_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, EditMarkersCommand):
            return False
        if len(self.changes) != len(other.changes):
            return False
        if [c[0] for c in self.changes] != [c[0] for c in other.changes]:
            return False
        self.changes = [(c1[0], c1[1], c2[2]) for c1, c2 in zip(self.changes, other.changes)]
        return True

    def redo(self):
        for item, _, new_state in self.changes:
            item.apply_state(new_state)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()

    def undo(self):
        for item, old_state, _ in self.changes:
            item.apply_state(old_state)
            item.setVisible(self.window.is_layer_visible(item.layer_id))
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()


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
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()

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
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()


class AddLayerCommand(QUndoCommand):
    """Vratné přidání nové vrstvy značek."""

    def __init__(self, window: "MainWindow", layer_dict: dict, prev_active_layer_id: str):
        super().__init__(window.tr("cmd.add_layer", name=layer_dict["name"]))
        self.window = window
        self.layer_dict = dict(layer_dict)
        self.prev_active_layer_id = prev_active_layer_id

    def redo(self):
        if not any(l["id"] == self.layer_dict["id"] for l in self.window.layers):
            self.window.layers.append(self.layer_dict)
        self.window.active_layer_id = self.layer_dict["id"]
        self.window._expanded_layer_ids.add(self.layer_dict["id"])
        self.window._apply_layer_visibility()
        self.window.refresh_layer_tree()

    def undo(self):
        self.window.layers = [l for l in self.window.layers if l["id"] != self.layer_dict["id"]]
        self.window._expanded_layer_ids.discard(self.layer_dict["id"])
        if any(l["id"] == self.prev_active_layer_id for l in self.window.layers):
            self.window.active_layer_id = self.prev_active_layer_id
        elif self.window.layers:
            self.window.active_layer_id = self.window.layers[-1]["id"]
        self.window._apply_layer_visibility()
        self.window.refresh_layer_tree()


class RenameLayerCommand(QUndoCommand):
    """Vratné přejmenování vrstvy značek."""

    def __init__(self, window: "MainWindow", layer_id: str, old_name: str, new_name: str):
        super().__init__(window.tr("cmd.rename_layer", name=new_name))
        self.window = window
        self.layer_id = layer_id
        self.old_name = old_name
        self.new_name = new_name

    def redo(self):
        for layer in self.window.layers:
            if layer["id"] == self.layer_id:
                layer["name"] = self.new_name
                break
        self.window.refresh_layer_tree()

    def undo(self):
        for layer in self.window.layers:
            if layer["id"] == self.layer_id:
                layer["name"] = self.old_name
                break
        self.window.refresh_layer_tree()


class DeleteLayerCommand(QUndoCommand):
    """Vratné smazání vrstvy včetně jejích značek (bez mazání historie Undo/Redo)."""

    def __init__(
        self,
        window: "MainWindow",
        layer_index: int,
        layer_dict: dict,
        markers: list[MarkerItem],
        was_expanded: bool,
    ):
        super().__init__(window.tr("cmd.delete_layer", name=layer_dict["name"]))
        self.window = window
        self.layer_index = layer_index
        self.layer_dict = dict(layer_dict)
        self.markers = list(markers)
        self.was_expanded = was_expanded

    def redo(self):
        for item in self.markers:
            item.setSelected(False)
            if item.scene() is not None:
                self.window.scene.removeItem(item)
        self.window.layers = [l for l in self.window.layers if l["id"] != self.layer_dict["id"]]
        self.window._expanded_layer_ids.discard(self.layer_dict["id"])
        if self.window.layers:
            self.window.active_layer_id = self.window.layers[-1]["id"]
        self.window._apply_layer_visibility()
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()

    def undo(self):
        if not any(l["id"] == self.layer_dict["id"] for l in self.window.layers):
            idx = max(0, min(self.layer_index, len(self.window.layers)))
            self.window.layers.insert(idx, self.layer_dict)
        self.window.active_layer_id = self.layer_dict["id"]
        if self.was_expanded:
            self.window._expanded_layer_ids.add(self.layer_dict["id"])
        visible = bool(self.layer_dict.get("visible", True))
        for item in self.markers:
            if item.scene() is None:
                self.window.scene.addItem(item)
            item.setVisible(visible)
        self.window._apply_layer_visibility()
        self.window.sync_ui_from_selection()
        self.window.refresh_layer_tree()
        self.window.refresh_dimensions_table()
        self.window.update_selected_aware_links()
