"""Entry point for the inverse GUI."""

import sys


def main():
    try:
        import pyqtgraph  # noqa: F401
    except ImportError:
        print("Missing dependency: pyqtgraph.", file=sys.stderr)
        return 2

    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow
    from .theme import apply_app_theme

    app = QApplication(sys.argv)
    app.setApplicationName("Inverse Viscoelastic Filament")
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    apply_app_theme(app)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
