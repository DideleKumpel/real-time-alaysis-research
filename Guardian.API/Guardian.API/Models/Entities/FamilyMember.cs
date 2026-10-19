using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Entities;

/// <summary>Członkostwo użytkownika w rodzinie wraz z rolą (rola zależy od rodziny).</summary>
public class FamilyMember
{
    public Guid FamilyId { get; set; }
    public Guid UserId { get; set; }
    public FamilyRole Role { get; set; } = FamilyRole.Member;
    public bool NotificationsEnabled { get; set; } = true;
    public DateTime JoinedAt { get; set; } = DateTime.UtcNow;

    public Family Family { get; set; } = null!;
    public User User { get; set; } = null!;
}
