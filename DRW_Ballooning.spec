# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['drw_balloon.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'unittest', 'pydoc', 'PySide6.QtWebEngineCore', 'PySide6.QtWebEngineWidgets', 'PySide6.QtQml', 'PySide6.QtQuick', 'PySide6.QtMultimedia', 'PySide6.Qt3DCore', 'PySide6.QtCharts', 'PySide6.QtSql', 'PySide6.QtNetwork'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

EXCLUDE_PREFIXES = (
    "PySide6/Qt6WebEngine",
    "PySide6/Qt6Quick",
    "PySide6/Qt6Qml",
    "PySide6/Qt6Multimedia",
    "PySide6/Qt63D",
    "PySide6/Qt6Charts",
    "PySide6/Qt6Sql",
    "PySide6/Qt6Network",
    "PySide6/Qt6Test",
    "PySide6/Qt6Designer",
    "PySide6/Qt6Help",
    "PySide6/Qt6Sensors",
    "PySide6/Qt6SerialPort",
    "PySide6/Qt6Positioning",
    "PySide6/Qt6Bluetooth",
    "PySide6/Qt6RemoteObjects",
    "PySide6/Qt6Scxml",
    "PySide6/Qt6StateMachine",
    "PySide6/Qt6WebSockets",
    "PySide6/Qt6WebChannel",
    "PySide6/opengl32sw.dll",
    "PySide6/translations",
    "PySide6/qml",
)

a.binaries = [b for b in a.binaries if not b[0].replace("\\", "/").startswith(EXCLUDE_PREFIXES)]
a.datas = [d for d in a.datas if not d[0].replace("\\", "/").startswith(EXCLUDE_PREFIXES)]

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='DRW_Ballooning',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['app_icon.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='DRW_Ballooning',
)
