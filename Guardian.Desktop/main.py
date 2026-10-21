"""Punkt wejścia aplikacji desktopowej Guardian."""

from app.bootstrap import bootstrap_application
from app.views.main_window import GuardianApp
from app.views.theme import apply_theme
from core.logger import get_logger


def main() -> None:
    context = bootstrap_application()
    get_logger(__name__).info("Starting Guardian Desktop application")
    apply_theme()  # kolory, font i ikony wspólne z aplikacją mobilną — przed utworzeniem okna
    app = GuardianApp(context)
    app.mainloop()


if __name__ == "__main__":
    main()
