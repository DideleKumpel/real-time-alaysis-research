using System.ComponentModel.DataAnnotations;
using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Dtos;

public sealed record CreateIncidentRequest
{
    /// <summary>UUID v7 nadany przez desktop — ponowienie z tym samym id nie tworzy duplikatu.</summary>
    [Required]
    public Guid? Id { get; init; }

    /// <summary>Kamera stacji; nieznana kamera daje incydent bez kamery (bez błędu).</summary>
    [MaxLength(64)]
    public string? CameraLocalId { get; init; }

    [Required, EnumDataType(typeof(IncidentReason))]
    public IncidentReason? Reason { get; init; }

    [Required]
    public DateTime? StartedAt { get; init; }

    [Required]
    public DateTime? EndedAt { get; init; }

    [Range(0, 50)]
    public int PersonsCount { get; init; }

    /// <summary>Rozpoznani domownicy; profile spoza rodziny są pomijane.</summary>
    [MaxLength(50)]
    public List<Guid>? RecognizedIdentityIds { get; init; }
}

/// <summary>Odpowiedź dla stacji po zapisie incydentu.</summary>
public sealed record IncidentDto(
    Guid Id,
    Guid FamilyId,
    Guid? CameraId,
    IncidentReason Reason,
    IncidentStatus Status,
    DateTime StartedAt,
    DateTime EndedAt,
    int PersonsCount,
    bool HasVideo,
    bool HasThumbnail,
    IReadOnlyList<Guid> RecognizedIdentityIds);

public sealed record IncidentListItemDto(
    Guid Id,
    Guid FamilyId,
    string? DeviceName,
    string? CameraName,
    IncidentReason Reason,
    IncidentStatus Status,
    DateTime StartedAt,
    int DurationSeconds,
    int PersonsCount,
    bool HasVideo,
    string? ThumbnailUrl,
    bool IsRead);

/// <summary><c>nextCursor</c> przekazujemy jako <c>before</c> w kolejnym żądaniu; null = ostatnia strona.</summary>
public sealed record IncidentPageDto(IReadOnlyList<IncidentListItemDto> Items, Guid? NextCursor);

public sealed record RecognizedIdentityDto(Guid Id, string DisplayName);

public sealed record ReviewerDto(Guid Id, string FirstName, string LastName);

/// <summary>Domownik, który już otworzył zdarzenie.</summary>
public sealed record IncidentReaderDto(Guid UserId, string FirstName, string LastName, DateTime ReadAt);

public sealed record FamilyUnreadDto(Guid FamilyId, int Count);

public sealed record UnreadCountDto(int Total, IReadOnlyList<FamilyUnreadDto> Families);

public sealed record MarkAllReadResponse(int Marked);

public sealed record IncidentDetailsDto(
    Guid Id,
    Guid FamilyId,
    Guid? DeviceId,
    string? DeviceName,
    Guid? CameraId,
    string? CameraName,
    IncidentReason Reason,
    IncidentStatus Status,
    DateTime StartedAt,
    DateTime EndedAt,
    int DurationSeconds,
    int PersonsCount,
    bool HasVideo,
    string? ThumbnailUrl,
    IReadOnlyList<RecognizedIdentityDto> RecognizedIdentities,
    ReviewerDto? ReviewedBy,
    DateTime? ReviewedAt,
    string? Note,
    DateTime CreatedAt,
    bool IsRead,
    IReadOnlyList<IncidentReaderDto> ReadBy);

public sealed record UpdateIncidentStatusRequest
{
    [Required, EnumDataType(typeof(IncidentStatus))]
    public IncidentStatus? Status { get; init; }

    [MaxLength(1000)]
    public string? Note { get; init; }
}

public sealed record FileUrlDto(string Url, DateTime ExpiresAt);
