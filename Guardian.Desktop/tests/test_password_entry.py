"""Pole hasła: maskowanie po wylogowaniu i ponownym wejściu na ekran logowania oraz przycisk „pokaż hasło”."""

import pytest

ctk = pytest.importorskip("customtkinter")


@pytest.fixture
def root():
    try:
        window = ctk.CTk()
    except Exception as exc:  # brak środowiska graficznego
        pytest.skip(f"Tk niedostępne: {exc}")
    window.withdraw()
    yield window
    window.destroy()


def test_password_stays_masked_after_logout_and_can_be_revealed(root):
    from app.views.components import PasswordEntry

    entry = PasswordEntry(root, placeholder_text="Hasło")
    show = lambda: entry._entry.cget("show")  # noqa: E731

    # Logowanie → udane (pole czyszczone) → panel → wylogowanie (LoginView.refresh czyści puste pole) → kolejne logowanie.
    entry._entry_focus_in()
    entry.insert("end", "tajne")
    assert show() == PasswordEntry.MASK
    entry.delete(0, "end")
    entry._entry_focus_out()
    entry.delete(0, "end")
    assert entry._placeholder_text_active and entry._entry.get() == "Hasło"  # podpowiedź nie została skasowana
    entry._entry_focus_in()
    entry.insert("end", "tajne")
    assert show() == PasswordEntry.MASK and entry.get() == "tajne"

    entry.toggle_reveal()  # „oko”
    assert entry.revealed and show() == ""
    entry.delete(0, "end")
    entry._entry_focus_out()
    assert show() == ""  # podpowiedź czytelna
    entry._entry_focus_in()
    assert show() == ""  # nadal odsłonięte, bo użytkownik tak wybrał
    entry.hide_password()
    assert not entry.revealed and show() == PasswordEntry.MASK
