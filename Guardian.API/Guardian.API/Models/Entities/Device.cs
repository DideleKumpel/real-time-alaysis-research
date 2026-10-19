namespace Guardian.API.Models.Entities;

/// <summary>Stacja Guardian.Desktop przypisana do rodziny (uwierzytelnia się kluczem API).</summary>
public class Device
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid FamilyId { get; set; }
    public string Name { get; set; } = string.Empty;
    public string ApiKeyHash { get; set; } = string.Empty;
    public DateTime? LastSeenAt { get; set; }
    public string? AppVersion { get; set; }

    /// <summary>Ustawienia AI stacji (czułość, model) jako JSON.</summary>
    public string? Settings { get; set; }

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    /// <summary>Odłączenie stacji: klucz przestaje działać, historia zdarzeń zostaje.</summary>
    public DateTime? RevokedAt { get; set; }

    public Family Family { get; set; } = null!;
    public ICollection<Camera> Cameras { get; set; } = [];
}
