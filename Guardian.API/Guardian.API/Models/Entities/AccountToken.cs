namespace Guardian.API.Models.Entities;

public enum AccountTokenPurpose
{
    EmailConfirmation,
    PasswordReset,
}

/// <summary>Jednorazowy token z linku w e-mailu (aktywacja konta, reset hasła). W bazie tylko skrót SHA-256.</summary>
public class AccountToken
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid UserId { get; set; }
    public AccountTokenPurpose Purpose { get; set; }
    public string TokenHash { get; set; } = string.Empty;
    public DateTime ExpiresAt { get; set; }
    public DateTime? UsedAt { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public User User { get; set; } = null!;
}
