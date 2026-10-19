using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Models.Dtos;

public sealed record DeviceNameRequest
{
    [Required, MaxLength(100)]
    public string Name { get; init; } = string.Empty;
}

/// <summary>Klucz <c>apiKey</c> jest zwracany tylko w tej odpowiedzi — w bazie zostaje wyłącznie jego skrót.</summary>
public sealed record PairDeviceResponse(Guid DeviceId, Guid FamilyId, string Name, string ApiKey);

public sealed record RotateKeyResponse(string ApiKey);

public sealed record DeviceDto(
    Guid Id,
    string Name,
    DateTime? LastSeenAt,
    string? AppVersion,
    DateTime? RevokedAt,
    bool IsOnline,
    DateTime CreatedAt);

public sealed record DeviceMeResponse(Guid DeviceId, string Name, FamilyRefDto Family, int FaceDataVersion);

public sealed record HeartbeatRequest
{
    [MaxLength(32)]
    public string? AppVersion { get; init; }
}

/// <summary>Ustawienia AI stacji (źródłem prawdy jest desktop).</summary>
public sealed record DeviceSettingsDto
{
    [Range(1, 5)]
    public int Sensitivity { get; init; }

    [Required, MaxLength(64)]
    public string FaceModel { get; init; } = string.Empty;

    [Required, MaxLength(64)]
    public string YoloModel { get; init; } = string.Empty;

    public bool Augmentation { get; init; }
}

public sealed record SyncCamerasRequest
{
    [Required, MaxLength(32)]
    public List<CameraItem> Cameras { get; init; } = [];
}

public sealed record CameraItem
{
    [Required, MaxLength(64)]
    public string LocalId { get; init; } = string.Empty;

    [Required, MaxLength(100)]
    public string Name { get; init; } = string.Empty;
}

public sealed record CameraDto(Guid Id, string LocalId, string Name, bool IsActive);
