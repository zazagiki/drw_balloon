import math

from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)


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


def create_mode_icon(mode: str) -> QIcon:
    """Vygeneruje vektorovou ikonu režimu editoru (place, select, crop)."""
    size = 24
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if mode == "place":
        outer_path, center, r_in = build_marker_geometry(10.0, 135)
        painter.save()
        painter.translate(5.0, 19.0)
        painter.setPen(QPen(QColor("#1E1E1E"), 1.0))
        painter.setBrush(QBrush(QColor("#E51C23")))
        painter.drawPath(outer_path)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        painter.drawEllipse(center, r_in, r_in)
        painter.restore()

        plus_poly = QPolygonF([
            QPointF(5.0, 2.5), QPointF(7.2, 2.5), QPointF(7.2, 5.0),
            QPointF(9.7, 5.0), QPointF(9.7, 7.2), QPointF(7.2, 7.2),
            QPointF(7.2, 9.7), QPointF(5.0, 9.7), QPointF(5.0, 7.2),
            QPointF(2.5, 7.2), QPointF(2.5, 5.0), QPointF(5.0, 5.0),
        ])
        painter.setPen(QPen(QColor("#1E1E1E"), 0.9))
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        painter.drawPolygon(plus_poly)

    elif mode == "select":
        sel_pen = QPen(QColor("#2B8CE6"), 1.4, Qt.PenStyle.DashLine)
        painter.setPen(sel_pen)
        painter.setBrush(QBrush(QColor(56, 152, 236, 55)))
        painter.drawRect(QRectF(10.5, 10.5, 10.0, 10.0))

        arrow = QPolygonF([
            QPointF(4.0, 3.0),
            QPointF(4.0, 16.5),
            QPointF(7.5, 13.2),
            QPointF(10.2, 18.8),
            QPointF(12.2, 17.8),
            QPointF(9.5, 12.2),
            QPointF(14.0, 12.2),
        ])
        painter.setPen(
            QPen(
                QColor("#1E1E1E"),
                1.2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        painter.drawPolygon(arrow)

    elif mode == "crop":
        crop_pen = QPen(QColor("#00A2E8"), 1.2, Qt.PenStyle.DashLine)
        painter.setPen(crop_pen)
        painter.setBrush(QBrush(QColor(0, 162, 232, 60)))
        painter.drawRect(QRectF(7.6, 7.6, 8.8, 8.8))

        tl_crop = QPolygonF([
            QPointF(6.5, 3.0), QPointF(8.7, 3.0), QPointF(8.7, 6.5),
            QPointF(18.0, 6.5), QPointF(18.0, 8.7), QPointF(8.7, 8.7),
            QPointF(8.7, 18.0), QPointF(6.5, 18.0), QPointF(6.5, 8.7),
            QPointF(3.0, 8.7), QPointF(3.0, 6.5), QPointF(6.5, 6.5),
        ])
        br_crop = QPolygonF([
            QPointF(15.3, 6.0), QPointF(17.5, 6.0), QPointF(17.5, 15.3),
            QPointF(21.0, 15.3), QPointF(21.0, 17.5), QPointF(17.5, 17.5),
            QPointF(17.5, 21.0), QPointF(15.3, 21.0), QPointF(15.3, 17.5),
            QPointF(6.0, 17.5), QPointF(6.0, 15.3), QPointF(15.3, 15.3),
        ])
        painter.setPen(QPen(QColor("#1E1E1E"), 0.9))
        painter.setBrush(QBrush(QColor("#F2F2F2")))
        painter.drawPolygon(tl_crop)
        painter.drawPolygon(br_crop)

    painter.end()
    return QIcon(pm)


def create_zoom_icon(kind: str) -> QIcon:
    """Vygeneruje vektorovou ikonu lupy a zobrazení (in, out, 100, fit)."""
    size = 24
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if kind == "fit":
        frame = QRectF(3.5, 4.5, 17.0, 15.0)
        painter.setPen(QPen(QColor("#1E1E1E"), 1.4))
        painter.setBrush(QBrush(QColor("#EBF4FC")))
        painter.drawRoundedRect(frame, 1.5, 1.5)

        arrow_pen = QPen(
            QColor("#0078D7"),
            1.6,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(arrow_pen)
        painter.drawLine(QLineF(9.5, 9.5, 6.0, 6.8))
        painter.drawPolyline(QPolygonF([QPointF(6.0, 9.4), QPointF(6.0, 6.8), QPointF(8.8, 6.8)]))
        painter.drawLine(QLineF(14.5, 9.5, 18.0, 6.8))
        painter.drawPolyline(QPolygonF([QPointF(15.2, 6.8), QPointF(18.0, 6.8), QPointF(18.0, 9.4)]))
        painter.drawLine(QLineF(9.5, 14.5, 6.0, 17.2))
        painter.drawPolyline(QPolygonF([QPointF(6.0, 14.6), QPointF(6.0, 17.2), QPointF(8.8, 17.2)]))
        painter.drawLine(QLineF(14.5, 14.5, 18.0, 17.2))
        painter.drawPolyline(QPolygonF([QPointF(15.2, 17.2), QPointF(18.0, 17.2), QPointF(18.0, 14.6)]))
    else:
        painter.setPen(QPen(QColor("#1E1E1E"), 3.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QLineF(15.2, 15.2, 20.4, 20.4))
        painter.setPen(QPen(QColor("#D0E6FA"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QLineF(15.2, 15.2, 20.4, 20.4))

        lens = QRectF(3.2, 3.2, 13.6, 13.6)
        painter.setPen(QPen(QColor("#1E1E1E"), 1.5))
        painter.setBrush(QBrush(QColor("#EBF4FC")))
        painter.drawEllipse(lens)

        sym_pen = QPen(QColor("#005A9E"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(sym_pen)
        if kind == "out":
            painter.drawLine(QLineF(7.0, 10.0, 13.0, 10.0))
        elif kind == "in":
            painter.drawLine(QLineF(7.0, 10.0, 13.0, 10.0))
            painter.drawLine(QLineF(10.0, 7.0, 10.0, 13.0))
        elif kind == "100":
            font = QFont()
            font.setFamilies(["Segoe UI", "Arial"])
            font.setBold(True)
            font.setPixelSize(7)
            painter.setFont(font)
            painter.drawText(lens, Qt.AlignmentFlag.AlignCenter, "1:1")

    painter.end()
    return QIcon(pm)


def create_debug_detect_icon() -> QIcon:
    """Vygeneruje vektorovou ikonu detekce kót (bounding box + zaměřovač)."""
    size = 24
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    box = QRectF(3.5, 5.5, 17.0, 13.0)
    painter.setPen(QPen(QColor("#0078D7"), 1.6, Qt.PenStyle.DashLine))
    painter.setBrush(QBrush(QColor(0, 120, 215, 55)))
    painter.drawRoundedRect(box, 2.0, 2.0)

    corner_pen = QPen(QColor("#1E1E1E"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap)
    painter.setPen(corner_pen)
    painter.drawLine(QLineF(3.0, 8.5, 3.0, 5.0))
    painter.drawLine(QLineF(3.0, 5.0, 6.5, 5.0))
    painter.drawLine(QLineF(21.0, 15.5, 21.0, 19.0))
    painter.drawLine(QLineF(21.0, 19.0, 17.5, 19.0))

    font = QFont("Segoe UI", 8)
    font.setBold(True)
    font.setPixelSize(9)
    painter.setFont(font)
    painter.setPen(QPen(QColor("#005A9E")))
    painter.drawText(box, Qt.AlignmentFlag.AlignCenter, "Ø±")

    painter.end()
    return QIcon(pm)


def create_aware_balloon_icon() -> QIcon:
    """Vygeneruje vektorovou ikonu pro Aware Ballooning (kapka + 90° kužel detekce)."""
    size = 24
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # 90° detekční výseč vpravo dolů od špičky (11.5, 11.5)
    cone_path = QPainterPath()
    cone_path.moveTo(11.5, 11.5)
    cone_path.lineTo(21.5, 11.5)
    cone_path.arcTo(QRectF(1.5, 1.5, 20.0, 20.0), 0.0, -90.0)
    cone_path.closeSubpath()
    painter.setPen(QPen(QColor("#16A34A"), 1.2, Qt.PenStyle.DashLine))
    painter.setBrush(QBrush(QColor(22, 163, 74, 65)))
    painter.drawPath(cone_path)

    # Zvýrazněný cíl uvnitř kužele
    painter.setPen(QPen(QColor("#15803D"), 1.2))
    painter.setBrush(QBrush(QColor("#DCFCE7")))
    painter.drawRoundedRect(QRectF(14.0, 14.5, 7.2, 5.2), 1.0, 1.0)

    # Značka (kapka mířící pod úhlem 45° do výseče)
    outer_path, center, r_in = build_marker_geometry(8.2, 45)
    painter.save()
    painter.translate(11.5, 11.5)
    painter.setPen(QPen(QColor("#1E1E1E"), 0.9))
    painter.setBrush(QBrush(QColor("#E51C23")))
    painter.drawPath(outer_path)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor("#FFFFFF")))
    painter.drawEllipse(center, r_in, r_in)
    painter.restore()

    painter.end()
    return QIcon(pm)


def create_table_list_icon() -> QIcon:
    """Vygeneruje vektorovou ikonu tabulky / seznamu zakótovaných značek."""
    size = 24
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    frame = QRectF(3.0, 4.0, 18.0, 16.0)
    painter.setPen(QPen(QColor("#1E1E1E"), 1.4))
    painter.setBrush(QBrush(QColor("#FFFFFF")))
    painter.drawRoundedRect(frame, 1.8, 1.8)

    # Hlavička tabulky
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor("#0078D7")))
    painter.drawRect(QRectF(3.7, 4.7, 16.6, 4.0))

    # Mřížka řádků a sloupců
    grid_pen = QPen(QColor("#64748B"), 1.0)
    painter.setPen(grid_pen)
    painter.drawLine(QLineF(3.5, 12.5, 20.5, 12.5))
    painter.drawLine(QLineF(3.5, 16.2, 20.5, 16.2))
    painter.drawLine(QLineF(8.5, 8.7, 8.5, 19.5))
    painter.drawLine(QLineF(14.5, 8.7, 14.5, 19.5))

    painter.end()
    return QIcon(pm)
