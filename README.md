<p align="center">
  <img src="docs/images/logo.svg" width="52" height="52" alt="DRW Ballooning logo" />
</p>

<h1 align="center">DRW Ballooning</h1>

<p align="center">
  Offline desktop editor for ballooning engineering drawings (PDF &amp; images) with live dimension / GD&amp;T detection, a synchronized inspection table, and PDF / PNG / XLSX / CSV export.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/UI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PySide6" />
  <img src="https://img.shields.io/badge/Export-PDF%20%7C%20PNG%20%7C%20XLSX%20%7C%20CSV-E51C23?style=flat-square" alt="Exports" />
  <img src="https://img.shields.io/badge/Languages-EN%20%7C%20CS%20%7C%20DE%20%7C%20TR-64748B?style=flat-square" alt="Languages" />
  <img src="https://img.shields.io/badge/License-GPLv3-blue?style=flat-square" alt="License GPLv3" />
</p>

<p align="center">
  <img src="docs/images/hero.png" alt="DRW Ballooning workspace showing live Aware Ballooning and the Ballooned Dimensions table" width="100%" />
</p>

---

## Highlights

<table>
  <tr>
    <td width="50%" valign="top">
      <h3><img src="docs/images/icons/icon-aware.svg" width="20" align="absmiddle" alt="" /> Aware Ballooning</h3>
      <p>
        Detects dimensions, tolerances, roughness, threads, chamfers, and GD&amp;T frames locally (vector PDF + offline OCR/CNN). Hovering tints the targeted ink green with a live readout in the status bar while linking the balloon automatically.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3><img src="docs/images/icons/icon-table.svg" width="20" align="absmiddle" alt="" /> Synchronized Dimensions Table</h3>
      <p>
        Two-way selection connects canvas balloons and table rows. Edit specs inline with ASCII short codes (<code>POS</code>, <code>CONC</code>, <code>DIA</code>, <code>RA</code>, <code>PM</code>…) that convert to Unicode symbols and keep <code>Nom</code>, <code>Tol+</code>, and <code>Tol-</code> in sync.
      </p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3><img src="docs/images/icons/icon-export.svg" width="20" align="absmiddle" alt="" /> Drawing &amp; Inspection Export</h3>
      <p>
        Export the ordered 13-column inspection list to <strong>XLSX</strong> (Unicode symbols, custom notes highlighted) or <strong>CSV</strong> (ASCII short codes), and export ballooned drawings to PDF, PNG, TIFF, JPEG, or clipboard.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3><img src="docs/images/icons/icon-layers.svg" width="20" align="absmiddle" alt="" /> Vector Editing &amp; Projects</h3>
      <p>
        Multi-layer organization, auto-numbering, alignment &amp; distribution tools, background rotation/crop/DPI control, full Undo/Redo, Light &amp; Dark Grey themes, and portable <code>.bproj</code> project files.
      </p>
    </td>
  </tr>
</table>

---

## Closer Look

<table>
  <tr>
    <td width="52%" valign="top">
      <img src="docs/images/aware-ballooning.png" alt="Aware Ballooning and detection boxes showing tolerances, threads, chamfers, roughness, and ISO drawing zones" width="100%" />
      <p align="center"><sub><strong>Aware Ballooning &amp; Detection</strong> — live targeting, type-coded debug boxes, and ISO drawing zones</sub></p>
    </td>
    <td width="48%" valign="top">
      <img src="docs/images/table-shortcodes.png" alt="Ballooned Dimensions table with inline shortcode editing and collapsible Short Codes reference drawer" width="100%" />
      <p align="center"><sub><strong>Dimensions Table &amp; Short Codes</strong> — inline shortcode editing and collapsible symbol reference</sub></p>
    </td>
  </tr>
</table>

---

## Getting Started

### Windows Portable Build (No Python Required)
Download the latest **`DRW_Ballooning_v1.2.0_win64.zip`** from [**GitHub Releases**](https://github.com/zazagiki/drw_balloon/releases), extract it anywhere, and run **`DRW_Ballooning\DRW_Ballooning.exe`**.

### Run from Source
```bash
git clone https://github.com/zazagiki/drw_balloon.git
cd drw_balloon
pip install -r requirements.txt
python drw_balloon.py
# or: python -m drw_balloon
```

**Supported inputs:** `.pdf`, `.png`, `.tif` / `.tiff`, `.jpg` / `.jpeg`, `.bmp`, clipboard images (`Ctrl+V`), and `.bproj` project files (drag-and-drop supported).

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `B` | Activate placement (press again to toggle **Place** ↔ **Place Aware**) |
| `V` | Select / move / multi-select balloons |
| `C` | Crop background drawing |
| `R` | Cycle balloon arrow direction (45° steps) |
| `Shift` + Scroll | Step balloon diameter through presets |
| `Ctrl` + Click *(in Place mode)* | Temporarily switch to Select and grab a balloon |
| `D` | Toggle debug detection boxes |
| `Ctrl+E` / `Ctrl+Shift+E` | Export ballooned drawing / Export dimensions list (XLSX or CSV) |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+0` / `Ctrl+9` | Zoom 100% / Fit to window |

---

## Exported Inspection Columns

**XLSX** and **CSV** exports include 13 columns in balloon order:

`Index` · `Balloon` · `Specification` · `Nom` · `Tol+` · `Tol-` · `Zone` · `Kind` · `Source` · `Confidence (%)` · `X (px)` · `Y (px)` · `Layer`

---

## Development Tools & Packaging

```bash
# Visually map GD&T glyphs across fonts (updates tools/gdt_font_map.json)
python tools/map_gdt_fonts.py

# Train and export the GD&T classifier to assets/gdt_classifier.onnx (requires PyTorch)
python tools/train_gdt_cnn.py

# Build a portable Windows --onedir release inside an isolated .venv-release
python packaging/build_release.py --clean-venv --version v1.2.0

# Optional: build a single-file EXE instead
python packaging/build_release.py --clean-venv --onefile --version v1.2.0
```
