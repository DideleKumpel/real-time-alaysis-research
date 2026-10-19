using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Infrastructure.Options;

public sealed class JwtOptions
{
    public const string Section = "Jwt";

    [Required]
    public string Issuer { get; set; } = "Guardian.API";

    [Required]
    public string Audience { get; set; } = "Guardian";

    [Required(ErrorMessage = "Brak Jwt:SigningKey (ustaw w appsettings.Local.json).")]
    [MinLength(32, ErrorMessage = "Jwt:SigningKey musi mieć co najmniej 32 znaki.")]
    public string SigningKey { get; set; } = string.Empty;

    [Range(1, 1440)]
    public int AccessTokenMinutes { get; set; } = 15;

    [Range(1, 365)]
    public int RefreshTokenDays { get; set; } = 30;
}
