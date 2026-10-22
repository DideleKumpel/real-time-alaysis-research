namespace Guardian.API.Models.Entities;

public class User
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public string Email { get; set; } = string.Empty;
    public string PasswordHash { get; set; } = string.Empty;
    public string FirstName { get; set; } = string.Empty;
    public string LastName { get; set; } = string.Empty;
    public bool IsActive { get; set; } = true;
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
    public DateTime? LastLoginAt { get; set; }

    /// <summary>Kliknięcie linku aktywacyjnego (albo reset hasła z e-maila). Null = adres niepotwierdzony.</summary>
    public DateTime? EmailConfirmedAt { get; set; }

    public ICollection<FamilyMember> Memberships { get; set; } = [];
    public ICollection<RefreshToken> RefreshTokens { get; set; } = [];
    public ICollection<PushToken> PushTokens { get; set; } = [];
    public ICollection<AccountToken> AccountTokens { get; set; } = [];
    public FaceIdentity? FaceIdentity { get; set; }
}
