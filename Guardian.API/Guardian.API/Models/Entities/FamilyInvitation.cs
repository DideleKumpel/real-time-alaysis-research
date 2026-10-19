using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Entities;

public class FamilyInvitation
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid FamilyId { get; set; }
    public string Code { get; set; } = string.Empty;
    public string? Email { get; set; }
    public FamilyRole Role { get; set; } = FamilyRole.Member;
    public Guid InvitedById { get; set; }
    public DateTime ExpiresAt { get; set; }
    public Guid? AcceptedById { get; set; }
    public DateTime? AcceptedAt { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public Family Family { get; set; } = null!;
    public User InvitedBy { get; set; } = null!;
    public User? AcceptedBy { get; set; }
}
