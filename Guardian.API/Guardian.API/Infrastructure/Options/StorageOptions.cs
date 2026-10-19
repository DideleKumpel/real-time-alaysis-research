using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Infrastructure.Options;

public sealed class StorageOptions
{
    public const string Section = "Storage";

    /// <summary>Katalog plików; ścieżka względna liczona od katalogu aplikacji.</summary>
    [Required]
    public string RootPath { get; set; } = "storage";

    [Required(ErrorMessage = "Brak Storage:SigningKey (ustaw w appsettings.Local.json).")]
    [MinLength(32, ErrorMessage = "Storage:SigningKey musi mieć co najmniej 32 znaki.")]
    public string SigningKey { get; set; } = string.Empty;

    [Range(1, 1440)]
    public int UrlLifetimeMinutes { get; set; } = 15;

    [Range(1, long.MaxValue)]
    public long MaxVideoBytes { get; set; } = 200L * 1024 * 1024;

    [Range(1, long.MaxValue)]
    public long MaxImageBytes { get; set; } = 5L * 1024 * 1024;

    [Range(1, long.MaxValue)]
    public long MaxThumbnailBytes { get; set; } = 2L * 1024 * 1024;
}
