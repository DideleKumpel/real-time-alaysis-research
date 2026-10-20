using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Infrastructure.Options;

/// <summary>Powiadomienia push (Firebase Cloud Messaging). Wyłączone → wiadomości trafiają tylko do logu.</summary>
public sealed class PushOptions : IValidatableObject
{
    public const string Section = "Push";

    public bool Enabled { get; set; }

    /// <summary>Plik klucza konta serwisowego Firebase (JSON) — poza repozytorium.</summary>
    public string? CredentialsPath { get; set; }

    [Required]
    public string AndroidChannelId { get; set; } = "alerts";

    public IEnumerable<ValidationResult> Validate(ValidationContext validationContext)
    {
        if (Enabled && (string.IsNullOrWhiteSpace(CredentialsPath) || !File.Exists(CredentialsPath)))
            yield return new ValidationResult(
                $"Push:Enabled = true wymaga istniejącego pliku Push:CredentialsPath (klucz konta serwisowego Firebase): '{CredentialsPath}'.",
                [nameof(CredentialsPath)]);
    }
}
