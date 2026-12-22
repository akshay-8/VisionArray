# Author: Akshay Sunil Bhadage
# Date: 22-Kartik-2083

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-size: 12.5px;
}
QScrollArea {
    border: none;
    background: transparent;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    border-radius: 6px;
    background-color: #0f172a;
}
QTabBar::tab {
    background-color: #1e293b;
    color: #94a3b8;
    padding: 7px 15px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #0ea5e9;
    color: #ffffff;
}
QTabBar::tab:hover:!selected {
    background-color: #334155;
    color: #f8fafc;
}
QGroupBox {
    border: 1px solid #334155;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 600;
    color: #38bdf8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
QFrame[manualHeader="true"][manualActive="false"] {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 7px;
}
QFrame[manualHeader="true"][manualActive="false"] QCheckBox {
    color: #cbd5e1;
    font-weight: 600;
    background: transparent;
}
QFrame[manualHeader="true"][manualActive="true"] {
    background-color: #13384c;
    border: 1.5px solid #06b6d4;
    border-radius: 7px;
}
QFrame[manualHeader="true"][manualActive="true"] QCheckBox {
    color: #67e8f9;
    font-weight: 700;
    background: transparent;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 12px;
    color: #f8fafc;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #334155;
    border-color: #0ea5e9;
}
QPushButton:pressed {
    background-color: #0284c7;
}
QPushButton:disabled {
    background-color: #161f30;
    border-color: #233044;
    color: #64748b;
}
QPushButton[primary="true"] {
    background-color: #0ea5e9;
    border: none;
    color: #ffffff;
}
QPushButton[primary="true"]:hover {
    background-color: #0284c7;
}
QPushButton[accent="true"] {
    background-color: #8b5cf6;
    border: none;
    color: #ffffff;
}
QPushButton[accent="true"]:hover {
    background-color: #7c3aed;
}
QPushButton[autoAdj="true"] {
    background-color: #d97706;
    border: none;
    color: #ffffff;
}
QPushButton[autoAdj="true"]:hover {
    background-color: #b45309;
}
QPushButton[danger="true"] {
    background-color: #dc2626;
    border: none;
    color: #ffffff;
}
QPushButton[danger="true"]:hover {
    background-color: #b91c1c;
}
QPushButton[danger="true"]:disabled {
    background-color: #2c1d24;
    color: #64748b;
}
QPushButton[success="true"] {
    background-color: #10b981;
    border: none;
    color: #ffffff;
}
QPushButton[success="true"]:hover {
    background-color: #059669;
}
QPushButton[dpad="true"] {
    padding: 0px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 700;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 4px 7px;
    color: #f8fafc;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border-color: #38bdf8;
}
QSpinBox:disabled {
    color: #64748b;
    background-color: #161f30;
    border-color: #233044;
}
QProgressBar {
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    background-color: #1e293b;
    color: #f8fafc;
    font-weight: 600;
    min-height: 20px;
}
QProgressBar::chunk {
    background-color: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #0ea5e9, stop:1 #10b981
    );
    border-radius: 5px;
}
"""

LIGHT_QSS = """
QMainWindow, QWidget {
    background-color: #f8fafc;
    color: #0f172a;
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-size: 12.5px;
}
QScrollArea {
    border: none;
    background: transparent;
}
QTabWidget::pane {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    background-color: #ffffff;
}
QTabBar::tab {
    background-color: #e2e8f0;
    color: #475569;
    padding: 7px 15px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #0284c7;
    color: #ffffff;
}
QGroupBox {
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 600;
    color: #0369a1;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
QFrame[manualHeader="true"][manualActive="false"] {
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
}
QFrame[manualHeader="true"][manualActive="false"] QCheckBox {
    color: #475569;
    font-weight: 600;
    background: transparent;
}
QFrame[manualHeader="true"][manualActive="true"] {
    background-color: #ecfeff;
    border: 1.5px solid #0891b2;
    border-radius: 7px;
}
QFrame[manualHeader="true"][manualActive="true"] QCheckBox {
    color: #0e7490;
    font-weight: 700;
    background: transparent;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 12px;
    color: #0f172a;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #f1f5f9;
    border-color: #0284c7;
}
QPushButton:disabled {
    background-color: #f1f5f9;
    border-color: #e2e8f0;
    color: #94a3b8;
}
QPushButton[primary="true"] {
    background-color: #0284c7;
    border: none;
    color: #ffffff;
}
QPushButton[accent="true"] {
    background-color: #7c3aed;
    border: none;
    color: #ffffff;
}
QPushButton[accent="true"]:hover {
    background-color: #6d28d9;
}
QPushButton[autoAdj="true"] {
    background-color: #d97706;
    border: none;
    color: #ffffff;
}
QPushButton[autoAdj="true"]:hover {
    background-color: #b45309;
}
QPushButton[danger="true"] {
    background-color: #dc2626;
    border: none;
    color: #ffffff;
}
QPushButton[danger="true"]:hover {
    background-color: #b91c1c;
}
QPushButton[danger="true"]:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
}
QPushButton[success="true"] {
    background-color: #059669;
    border: none;
    color: #ffffff;
}
QPushButton[dpad="true"] {
    padding: 0px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 700;
}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 4px 7px;
    color: #0f172a;
}
QSpinBox:disabled {
    color: #94a3b8;
    background-color: #f1f5f9;
}
QProgressBar {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    text-align: center;
    background-color: #e2e8f0;
    color: #0f172a;
    font-weight: 600;
    min-height: 20px;
}
QProgressBar::chunk {
    background-color: qlineargradient(
        x1:0, y1:0, x2:1, y2:0,
        stop:0 #0284c7, stop:1 #059669
    );
    border-radius: 5px;
}
"""


def get_stylesheet(theme: str) -> str:
    return LIGHT_QSS if theme == "light" else DARK_QSS