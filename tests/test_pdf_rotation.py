import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
import zipfile

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from drw_balloon.project_io import load_bproj_archive_image, render_pdf_page_image, save_bproj_archive


def marked_page(rotation):
    """A non-square sheet with a black square near the top left before rotation."""
    doc = pdfium.PdfDocument.new()
    try:
        page = doc.new_page(120, 80)
        square = pdfium_c.FPDFPageObj_CreateNewRect(10, 50, 20, 20)
        pdfium_c.FPDFPageObj_SetFillColor(square, 0, 0, 0, 255)
        pdfium_c.FPDFPath_SetDrawMode(square, pdfium_c.FPDF_FILLMODE_WINDING, 0)
        pdfium_c.FPDFPage_InsertObject(page, square)
        page.gen_content()
        page.set_rotation(rotation)
        buf = io.BytesIO()
        doc.save(buf)
        return buf.getvalue()
    finally:
        doc.close()


class PdfRotationTests(unittest.TestCase):
    def test_page_rotation_and_manual_turn_are_each_applied_once(self):
        corners = {0: (20, 20), 90: (60, 20), 180: (100, 60), 270: (20, 100)}
        for embedded in corners:
            pdf = marked_page(embedded)
            for manual in corners:
                with self.subTest(embedded=embedded, manual=manual):
                    angle = (embedded + manual) % 360
                    image = render_pdf_page_image(pdf, 0, 72, manual, None)
                    size = (80, 120) if angle in (90, 270) else (120, 80)
                    self.assertEqual((image.width(), image.height()), size)
                    self.assertEqual(image.pixelColor(*corners[angle]).value(), 0)

    def test_crop_uses_the_displayed_orientation(self):
        image = render_pdf_page_image(marked_page(90), 0, 144, 0, (0.5, 0, 0.5, 0.5))
        self.assertEqual((image.width(), image.height()), (80, 120))
        self.assertEqual(image.pixelColor(40, 40).value(), 0)

    def test_existing_drawings_keep_their_saved_coordinate_system(self):
        # The original renderer and the later PDFium renderer both saved v4.
        cases = [
            ({"version": 4, "markers": [{"x": 20}]}, 0),
            ({"version": 4, "markers": [{"dim_kind": "manual"}]}, 90),
            ({"version": 4, "pdf_min_line_width_mm": 0.0}, 90),
            ({"version": 4, "pdf_min_line_width_mm": 0.0, "pdf_rotation": 270}, 0),
            ({"version": 5, "pdf_min_line_width_mm": 0.0}, 0),
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "drawing.bproj"
            for meta, expected in cases:
                with self.subTest(meta=meta):
                    meta.update(bg_dpi=72, pdf_page_index=0)
                    meta.setdefault("pdf_rotation", 0)
                    with zipfile.ZipFile(path, "w") as archive:
                        archive.writestr("annotations.json", json.dumps(meta))
                        archive.writestr("source.pdf", marked_page(90))
                    image, _, _, loaded, pdf = load_bproj_archive_image(str(path))
                    self.assertEqual(loaded["pdf_rotation"], expected)
                    self.assertEqual(image.width(), 120 if expected else 80)

                    # Use the real PNG encoder without requiring a GUI session.
                    pixmap = Mock()
                    pixmap.toImage.return_value = image
                    save_bproj_archive(str(path), pixmap, pdf, loaded)
                    _, _, _, reopened, _ = load_bproj_archive_image(str(path))
                    self.assertEqual(reopened["version"], 5)
                    self.assertEqual(reopened["pdf_rotation"], expected)
