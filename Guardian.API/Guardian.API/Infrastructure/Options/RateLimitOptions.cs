using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Infrastructure.Options;

/// <summary>Limit prób logowania, rejestracji, odświeżania tokenu i dołączania kodem (na adres IP).</summary>
public sealed class RateLimitOptions
{
    public const string Section = "RateLimit";
    public const string AuthPolicy = "auth";

    [Range(1, 100_000)]
    public int AuthPermitLimit { get; set; } = 10;

    [Range(1, 3600)]
    public int AuthWindowSeconds { get; set; } = 60;
}
