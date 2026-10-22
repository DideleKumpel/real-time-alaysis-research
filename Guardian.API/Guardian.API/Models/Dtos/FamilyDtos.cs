using System.ComponentModel.DataAnnotations;
using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Dtos;

public sealed record FamilyDto(Guid Id, string Name, FamilyRole Role);

public sealed record FamilyRefDto(Guid Id, string Name);

public sealed record FamilyDetailsDto(
    Guid Id,
    string Name,
    FamilyRole Role,
    int MembersCount,
    int DevicesCount,
    int FaceDataVersion,
    DateTime CreatedAt);

public sealed record FamilyNameRequest
{
    [Required, MaxLength(100)]
    public string Name { get; init; } = string.Empty;
}

public sealed record MemberDto(
    Guid UserId,
    string Email,
    string FirstName,
    string LastName,
    FamilyRole Role,
    DateTime JoinedAt,
    bool NotificationsEnabled,
    bool HasFaceProfile,
    bool EmailConfirmed = true);

/// <summary>Administrator zakłada konto domownikowi (zanim powstanie aplikacja mobilna).</summary>
public sealed record CreateMemberRequest
{
    [Required, EmailAddress, MaxLength(256)]
    public string Email { get; init; } = string.Empty;

    [Required, MaxLength(100)]
    public string FirstName { get; init; } = string.Empty;

    [Required, MaxLength(100)]
    public string LastName { get; init; } = string.Empty;

    [Required, MinLength(8), MaxLength(128)]
    public string Password { get; init; } = string.Empty;

    [EnumDataType(typeof(FamilyRole))]
    public FamilyRole Role { get; init; } = FamilyRole.Member;
}

public sealed record UpdateMemberRoleRequest
{
    [Required, EnumDataType(typeof(FamilyRole))]
    public FamilyRole? Role { get; init; }
}

public sealed record UpdateMyMembershipRequest
{
    [Required]
    public bool? NotificationsEnabled { get; init; }
}

public sealed record CreateInvitationRequest
{
    [Required, EnumDataType(typeof(FamilyRole))]
    public FamilyRole? Role { get; init; }

    /// <summary>Opcjonalnie: zaproszenie tylko dla konta z tym adresem.</summary>
    [EmailAddress, MaxLength(256)]
    public string? Email { get; init; }

    [Range(1, 30)]
    public int? ExpiresInDays { get; init; }
}

public sealed record InvitationDto(Guid Id, string Code, FamilyRole Role, string? Email, DateTime ExpiresAt, DateTime CreatedAt);

public sealed record JoinFamilyRequest
{
    [Required, MaxLength(32)]
    public string Code { get; init; } = string.Empty;
}
