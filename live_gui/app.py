"""Entry point for the live filament GUI."""

import sys


def main():
    try:
        import pyqtgraph  # noqa: F401
    except ImportError:
        print(
            "Missing dependency: pyqtgraph.\n"
            "Install it with:  python3 -m pip install pyqtgraph\n"
            "(PySide6, numpy and scipy are required as well.)",
            file=sys.stderr,
        )
        return 2

    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow
    from .theme import apply_app_theme

    app = QApplication(sys.argv)
    app.setApplicationName("Live Viscoelastic Filament Simulator")
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    apply_app_theme(app)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
