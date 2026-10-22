using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Infrastructure.Options;

/// <summary>
/// E-maile z linkami: aktywacja konta i reset hasła.
/// <para><c>Delivery = Pickup</c> (domyślnie) — wiadomości zapisywane jako pliki .eml w <see cref="PickupDirectory"/>
/// (testy lokalne bez skrzynki; plik otwiera się w Outlooku / Thunderbirdzie).</para>
/// <para><c>Delivery = Smtp</c> — wysyłka przez serwer SMTP (np. Gmail: smtp.gmail.com:587 + hasło aplikacji).</para>
/// </summary>
public sealed class EmailOptions : IValidatableObject
{
    public const string Section = "Email";

    /// <summary>Logowanie dopiero po kliknięciu linku aktywacyjnego (nowe konta).</summary>
    public bool RequireConfirmation { get; set; } = true;

    /// <summary><c>Pickup</c> albo <c>Smtp</c>.</summary>
    [Required]
    public string Delivery { get; set; } = "Pickup";

    public string PickupDirectory { get; set; } = "mail-outbox";

    [Required, EmailAddress]
    public string FromAddress { get; set; } = "guardian@localhost";

    public string FromName { get; set; } = "Guardian";

    /// <summary>Adres API widoczny dla użytkownika — z niego budowane są linki w e-mailach.</summary>
    [Required, Url]
    public string PublicBaseUrl { get; set; } = "http://localhost:5138";

    [Range(1, 24 * 14)]
    public int ConfirmationTokenHours { get; set; } = 48;

    [Range(5, 24 * 60)]
    public int ResetTokenMinutes { get; set; } = 60;

    public SmtpOptions Smtp { get; set; } = new();

    public bool UsesSmtp => string.Equals(Delivery, "Smtp", StringComparison.OrdinalIgnoreCase);

    public IEnumerable<ValidationResult> Validate(ValidationContext validationContext)
    {
        if (!UsesSmtp && !string.Equals(Delivery, "Pickup", StringComparison.OrdinalIgnoreCase))
            yield return new ValidationResult("Email:Delivery musi mieć wartość Pickup albo Smtp.", [nameof(Delivery)]);
        if (UsesSmtp && string.IsNullOrWhiteSpace(Smtp.Host))
            yield return new ValidationResult("Email:Delivery = Smtp wymaga Email:Smtp:Host.", [nameof(Smtp)]);
    }
}

public sealed class SmtpOptions
{
    public string? Host { get; set; }
    public int Port { get; set; } = 587;

    /// <summary>STARTTLS (port 587). Port 465 → połączenie SSL od początku (ustawiane automatycznie).</summary>
    public bool UseStartTls { get; set; } = true;

    public string? UserName { get; set; }

    /// <summary>Hasło (dla Gmaila: hasło aplikacji) — tylko w appsettings.Local.json, poza repozytorium.</summary>
    public string? Password { get; set; }
}
