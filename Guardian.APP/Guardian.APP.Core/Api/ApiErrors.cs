namespace Guardian.APP.Core.Api;

/// <summary>Odpowiedź 4xx z ProblemDetails; <see cref="Code"/> to stały identyfikator błędu z API (np. <c>email_taken</c>).</summary>
public sealed class ApiException(int status, string code, string message, IReadOnlyDictionary<string, string[]>? errors = null)
    : Exception(message)
{
    public int Status { get; } = status;
    public string Code { get; } = code;
    public IReadOnlyDictionary<string, string[]> Errors { get; } = errors ?? new Dictionary<string, string[]>();
}

/// <summary>Rejestracja przyjęta (202), ale konto trzeba aktywować linkiem z e-maila — potem logowanie.</summary>
public sealed class ConfirmationRequiredException(string email)
    : Exception($"Konto założone. Na adres {email} wysłaliśmy link aktywacyjny — kliknij go, a potem się zaloguj.")
{
    public string Email { get; } = email;
}

/// <summary>Brak połączenia, przekroczony czas albo błąd serwera (5xx) — operację można ponowić.</summary>
public sealed class ApiUnavailableException(string message, Exception? inner = null) : Exception(message, inner);

/// <summary>Komunikaty dla użytkownika (te same kody co w Guardian.Desktop: app/api/errors.py).</summary>
public static class ErrorMessages
{
    private static readonly Dictionary<string, string> Known = new()
    {
        ["invalid_credentials"] = "Nieprawidłowy e-mail lub hasło.",
        ["account_disabled"] = "Konto zostało zablokowane.",
        ["email_taken"] = "Konto z tym adresem e-mail już istnieje.",
        ["insufficient_role"] = "Brak uprawnień do tej operacji.",
        ["last_owner"] = "W rodzinie musi zostać co najmniej jeden właściciel.",
        ["already_member"] = "Już należysz do tej rodziny.",
        ["invitation_expired"] = "Kod zaproszenia wygasł albo został już użyty.",
        ["invalid_refresh_token"] = "Sesja wygasła — zaloguj się ponownie.",
        ["unauthorized"] = "Sesja wygasła — zaloguj się ponownie.",
        ["consent_required"] = "Najpierw wyraź zgodę na przetwarzanie danych twarzy.",
        ["sample_limit"] = "Osiągnięto limit zdjęć twarzy — usuń któreś z obecnych.",
        ["owner_must_transfer"] = "Przekaż rolę właściciela innemu członkowi rodziny przed usunięciem konta.",
        ["too_many_requests"] = "Zbyt wiele prób — spróbuj ponownie za chwilę.",
        ["file_too_large"] = "Plik jest za duży.",
        ["unsupported_media_type"] = "Niedozwolony typ pliku.",
        ["not_found"] = "Nie znaleziono — mogło zostać usunięte.",
        ["email_not_confirmed"] = "Konto nie zostało aktywowane — kliknij link z e-maila aktywacyjnego.",
        ["invalid_token"] = "Link jest nieprawidłowy, wygasł albo został już użyty.",
    };

    public static string Describe(Exception error) => error switch
    {
        ApiUnavailableException => "Brak połączenia z serwerem Guardian. Sprawdź internet i adres serwera.",
        ApiException { Code: "validation_failed" } api when api.Errors.Count > 0 =>
            string.Join(" ", api.Errors.Values.SelectMany(messages => messages)),
        ApiException api => Known.GetValueOrDefault(api.Code, api.Message),
        _ => "Wystąpił nieoczekiwany błąd.",
    };
}
