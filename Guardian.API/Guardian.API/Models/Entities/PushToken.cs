using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Entities;

/// <summary>Token FCM telefonu użytkownika.</summary>
public class PushToken
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid UserId { get; set; }
    public PushPlatform Platform { get; set; }
    public string Token { get; set; } = string.Empty;

    /// <summary>Nazwa telefonu podana przez aplikację (np. „Pixel 8”) — do listy urządzeń użytkownika.</summary>
    public string? DeviceLabel { get; set; }

    public string? AppVersion { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public DateTime LastSeenAt { get; set; } = DateTime.UtcNow;

    public User User { get; set; } = null!;
}
