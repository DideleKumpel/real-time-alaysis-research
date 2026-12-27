using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Infrastructure.Options;

/// <summary>
/// Powiadomienia push (Firebase Cloud Messaging). Włączone domyślnie: gdy plik klucza konta serwisowego
/// (<see cref="CredentialsPath"/>) istnieje, wysyłka idzie przez FCM; gdy go brak, API startuje normalnie,
/// a wiadomości trafiają tylko do logu (z ostrzeżeniem przy starcie).
/// </summary>
public sealed class PushOptions
{
    public const string Section = "Push";

    public bool Enabled { get; set; }

    /// <summary>
    /// Plik klucza konta serwisowego Firebase (JSON) — poza repozytorium (katalog <c>secrets/</c> jest w .gitignore).
    /// Ścieżka względna liczona jest od katalogu aplikacji (content root).
    /// </summary>
    public string? CredentialsPath { get; set; }

    [Required]
    public string AndroidChannelId { get; set; } = "alerts";

    /// <summary>Pełna ścieżka pliku klucza (względna → od <paramref name="contentRoot"/>) albo null, gdy nie podano.</summary>
    public static string? ResolveCredentialsPath(string? path, string contentRoot) =>
        string.IsNullOrWhiteSpace(path) ? null : Path.GetFullPath(path, contentRoot);

    /// <summary>Czy wysyłać przez FCM: włączone i plik klucza istnieje.</summary>
    public bool CanUseFcm => Enabled && CredentialsPath is not null && File.Exists(CredentialsPath);
}
