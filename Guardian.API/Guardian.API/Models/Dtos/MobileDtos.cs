using System.ComponentModel.DataAnnotations;
using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Dtos;

/// <summary>
/// Stan profilu twarzy użytkownika. <c>stationsAvailable</c>: czy w którejś z jego rodzin działa stacja,
/// która przetworzy zdjęcia oczekujące (bez niej zdjęcie zostaje w stanie Pending).
/// </summary>
public sealed record MyFaceDto(
    bool HasProfile,
    DateTime? ConsentAt,
    int AcceptedCount,
    int PendingCount,
    int RejectedCount,
    int MaxSamples,
    bool StationsAvailable);

public sealed record MyFaceSampleDto(
    Guid Id,
    FaceSampleStatus Status,
    string? RejectionReason,
    DateTime CreatedAt,
    DateTime? ProcessedAt,
    string ImageUrl);

public sealed record RegisterPushTokenRequest
{
    [Required, MaxLength(512)]
    public string Token { get; init; } = string.Empty;

    [Required, EnumDataType(typeof(PushPlatform))]
    public PushPlatform? Platform { get; init; }

    [MaxLength(100)]
    public string? DeviceLabel { get; init; }

    [MaxLength(32)]
    public string? AppVersion { get; init; }
}

public sealed record DeleteAccountRequest
{
    [Required, MaxLength(128)]
    public string Password { get; init; } = string.Empty;
}
