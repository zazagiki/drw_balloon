# DRW Ballooning (`drw_balloon`)

Lightweight standalone desktop tool for annotating engineering and technical drawings with inspection balloons (position markers). Built with Python, PySide6, and PyMuPDF.

## What It Does

* **Drawing Inputs & Drag-and-Drop:** Opens multi-page PDFs (with page and DPI selection), multi-frame TIFFs, PNG, JPG, BMP, or images pasted directly from the clipboard (`Ctrl+V`).
* **Fast Balloon Placement:** Places tangent teardrop arrows (8 directions, `R` rotates 45°) or plain circles with a live cursor preview, auto-incrementing zero-padded numbering, customizable colors/diameters, and auto-scaling `Bahnschrift Light` typography.
* **Revision Swapping:** Drop in a new drawing revision and select **Replace Background** to automatically remap existing balloon positions to the new dimensions (proportional or uniform width scaling). Also supports 90°/180° rotation, interactive cropping (`C`), and lossless PDF DPI rescaling.
* **Batch Editing & Layers:** Supports multi-select property editing, alignment and distribution tools, layer visibility toggles, drag-and-drop marker reassignment between layers, and a full Undo/Redo stack.
* **Self-Contained Projects (`.bproj`):** Packs the background image, original PDF data, layers, and vector coordinates into a single `.bproj` archive with automatic Windows Explorer file association.
* **Export Options:** Exports flattened PNG, LZW-compressed TIFF, JPEG, PDF, or copies the annotated drawing directly to the clipboard (`Ctrl+Shift+C`).
* **Portable & Customizable:** Stores configuration locally in `settings.ini`, includes System / Light / Dark Grey themes, and supports JSON-based UI translations (`locales/` — English, Czech, German).

<img width="1453" height="1053" alt="obrazek" src="https://github.com/user-attachments/assets/24df3492-5299-4839-9129-e40359364fa0" />

## Installation & Usage

### Option 1: Windows Standalone (`.exe`)
1. Download the latest `.zip` archive from the **[Releases](../../releases)** page.
2. Extract the folder anywhere and run `DRW_Ballooning.exe` (no installation or admin rights required).

### Option 2: Run from Source (`.py`)
Requires Python 3.10+.

```bash
pip install -r requirements.txt
python drw_balloon.py
```

## Keyboard & Mouse Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `P` | Place balloons mode |
| `V` | Select / batch-edit mode |
| `C` | Crop background mode (`Enter` to confirm, `Esc` to cancel) |
| `R` | Rotate arrow direction by 45° |
| `Ctrl + Click` | Temporarily switch to Select mode while placing |
| `Double-click` | Quick-edit balloon text or rename layer |
| `Right / Middle Drag` | Pan canvas |
| `Mouse Wheel` | Zoom in / out |
| `Arrow Keys` (`+ Shift`) | Nudge selected balloons by 1 px (10 px with `Shift`) |
| `Ctrl + D` | Duplicate selected balloons |
| `Ctrl + O` / `Ctrl + V` | Open drawing / Paste background from clipboard |
| `Ctrl + S` / `Ctrl + Shift + S` | Save / Save As `.bproj` project |
| `Ctrl + E` / `Ctrl + Shift + C` | Export drawing / Copy result to clipboard |
````[cite: 1]
