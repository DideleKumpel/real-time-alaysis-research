using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Entities;

/// <summary>
/// Plik w magazynie (nagranie, miniatura, zdjęcie twarzy). Zapisujemy klucz, nie URL —
/// URL (podpisany, krótko ważny) generuje API na żądanie.
/// </summary>
public class StoredFile
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public StorageProvider Provider { get; set; } = StorageProvider.Local;
    public string? Bucket { get; set; }
    public string ObjectKey { get; set; } = string.Empty;
    public string ContentType { get; set; } = string.Empty;
    public long SizeBytes { get; set; }
    public string? Sha256 { get; set; }
    public double? DurationSeconds { get; set; }

    /// <summary>Null dopóki upload nie zostanie zakończony.</summary>
    public DateTime? UploadedAt { get; set; }

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}
