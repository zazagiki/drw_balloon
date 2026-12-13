<p align="center">
  <img src="docs/images/logo.svg" width="52" height="52" alt="DRW Ballooning logo" />
</p>

<h1 align="center">DRW Ballooning</h1>

<p align="center">
  Desktop editor for ballooning engineering drawings (PDF &amp; images) with live dimension / GD&amp;T detection, synchronized inspection table, and XLSX / CSV export.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/UI-PySide6-41CD52?style=flat-square&logo=qt&logoColor=white" alt="PySide6" />
  <img src="https://img.shields.io/badge/Export-PDF%20%7C%20PNG%20%7C%20XLSX%20%7C%20CSV-E51C23?style=flat-square" alt="Exports" />
  <img src="https://img.shields.io/badge/Languages-EN%20%7C%20CS%20%7C%20DE-64748B?style=flat-square" alt="Languages" />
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
        Targets dimensions, tolerances, roughness, threads, chamfers, and GD&amp;T frames inside the balloon arrow's 90° tangent cone. Dark drawing ink tints green live on hover (with readout in the status bar), while balloons track freely and smoothly avoid overlapping dimension text.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3><img src="docs/images/icons/icon-table.svg" width="20" align="absmiddle" alt="" /> Synchronized Dimensions Table</h3>
      <p>
        Two-way selection links canvas balloons and table rows with blue ink highlights. Edit specifications inline using short codes (<code>POS</code>, <code>CONC</code>, <code>DIA</code>, <code>RA</code>, <code>PM</code>…) that automatically render as Unicode symbols and sync <code>Nom</code>, <code>Tol+</code>, and <code>Tol-</code> — or enter free-text engineering notes.
      </p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3><img src="docs/images/icons/icon-export.svg" width="20" align="absmiddle" alt="" /> Inspection List &amp; Drawing Export</h3>
      <p>
        Export the ordered 13-column dimensions list to <strong>XLSX</strong> (with Unicode GD&amp;T symbols and soft-yellow flags on custom notes) or <strong>CSV</strong> (with clean ASCII short codes), and export ballooned drawings to PDF, PNG, or clipboard.
      </p>
    </td>
    <td width="50%" valign="top">
      <h3><img src="docs/images/icons/icon-layers.svg" width="20" align="absmiddle" alt="" /> Vector Editing &amp; Projects</h3>
      <p>
        Multi-layer organization, auto-numbering, alignment &amp; distribution tools, background rotation/crop/DPI adjustment, full Undo/Redo, and portable <code>.bproj</code> project files preserving all balloon-to-dimension links.
      </p>
    </td>
  </tr>
</table>

---

## Closer Look

<table>
  <tr>
    <td width="42%" valign="top">
      <img src="docs/images/aware-ballooning.png" alt="Live Aware Ballooning highlighting a perpendicularity GD&T frame in green" width="100%" />
      <p align="center"><sub><strong>Aware Ballooning</strong> — live green ink-tint highlight, overlap avoidance, and status bar readout</sub></p>
    </td>
    <td width="58%" valign="top">
      <img src="docs/images/table-shortcodes.png" alt="Ballooned Dimensions table with inline shortcode editing, Short Codes drawer, and blue canvas highlight" width="100%" />
      <p align="center"><sub><strong>Dimensions Table &amp; Short Codes</strong> — inline shortcode editing, collapsible reference drawer, and two-way blue selection</sub></p>
    </td>
  </tr>
</table>

---

## Quick Start

```bash
git clone <your-repo-url>
cd drw_balloon
pip install -r requirements.txt
python drw_balloon.py
```

**Supported inputs:** `.pdf`, `.png`, `.tif` / `.tiff`, `.jpg` / `.jpeg`, `.bmp`, clipboard images, and `.bproj` project files (drag-and-drop supported).

---

## Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `C` | Crop background drawing |
| `V` | Select / move / multi-select balloons |
| `B` | Activate placement (restores last mode; press again to toggle **Place** ↔ **Place Aware**) |
| `R` | Cycle balloon arrow direction (45° steps + circle-only) |
| `Shift` + Scroll | Step balloon diameter through standard presets |
| `Ctrl` + Click (in Place mode) | Temporarily switch to Select and grab a balloon |
| `D` | Toggle debug detection boxes (also in **View** menu) |
| `Ctrl+E` / `Ctrl+Shift+E` | Export ballooned drawing / Export dimensions list (XLSX or CSV) |

---

## Exported Dimensions Columns

Both **XLSX** and **CSV** exports include 13 columns in balloon order:

`Index` · `Balloon` · `Specification` · `Nom` · `Tol+` · `Tol-` · `Zone` · `Kind` · `Source` · `Confidence (%)` · `X (px)` · `Y (px)` · `Layer`

- **GD&T rows** export `Nom = 0`, `Tol+ = tolerance value`, and an empty `Tol-`.
- **XLSX** formats `Specification` with `Segoe UI Symbol` and tints custom free-text rows in soft yellow.
- **CSV** transcribes symbols to portable ASCII short codes (`POS`, `FLAT`, `PERP`, `DIA`, `PM`, `DEG`, `RA`, etc.) while keeping custom notes verbatim.
