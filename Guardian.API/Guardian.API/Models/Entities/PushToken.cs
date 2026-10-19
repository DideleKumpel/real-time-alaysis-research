using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Entities;

/// <summary>Token FCM telefonu użytkownika.</summary>
public class PushToken
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid UserId { get; set; }
    public PushPlatform Platform { get; set; }
    public string Token { get; set; } = string.Empty;
    public DateTime LastSeenAt { get; set; } = DateTime.UtcNow;

    public User User { get; set; } = null!;
}
