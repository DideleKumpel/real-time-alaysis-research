"""Punkt wejścia aplikacji desktopowej Guardian."""

from app.bootstrap import bootstrap_application
from app.views.main_window import GuardianApp
from core.logger import get_logger


def main() -> None:
    context = bootstrap_application()
    get_logger(__name__).info("Starting Guardian Desktop application")
    app = GuardianApp(context)
    app.mainloop()


if __name__ == "__main__":
    main()
