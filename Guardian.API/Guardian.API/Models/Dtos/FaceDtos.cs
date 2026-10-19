using System.ComponentModel.DataAnnotations;
using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Dtos;

/// <summary><c>kind</c>: "User" (profil konta) albo "Family" (osoba bez konta).</summary>
public sealed record FaceIdentityDto(
    Guid Id,
    string Kind,
    Guid? UserId,
    string DisplayName,
    int SamplesCount,
    int AcceptedCount,
    int PendingCount,
    DateTime? ConsentAt);

/// <summary>Podaj <c>displayName</c> (osoba bez konta) albo <c>userId</c> (członek rodziny).</summary>
public sealed record CreateFaceIdentityRequest
{
    [MaxLength(100)]
    public string? DisplayName { get; init; }

    public Guid? UserId { get; init; }
}

public sealed record UpdateFaceIdentityRequest
{
    [Required, MaxLength(100)]
    public string DisplayName { get; init; } = string.Empty;
}

public sealed record EmbeddingDto
{
    [Required, MaxLength(32)]
    public string Variant { get; init; } = string.Empty;

    [Required]
    public float[] Vector { get; init; } = [];
}

/// <summary>Część <c>metadata</c> żądania multipart <c>POST /devices/me/face-samples</c>.</summary>
public sealed record FaceSampleMetadata
{
    /// <summary>UUID v7 nadany przez desktop (idempotencja).</summary>
    [Required]
    public Guid? Id { get; init; }

    [Required]
    public Guid? IdentityId { get; init; }

    [Required, MaxLength(64)]
    public string Model { get; init; } = string.Empty;

    [Required]
    public List<EmbeddingDto> Embeddings { get; init; } = [];
}

public sealed record FaceSampleDto(
    Guid Id,
    Guid IdentityId,
    FaceSampleStatus Status,
    FaceSampleSource Source,
    string? RejectionReason,
    DateTime CreatedAt,
    DateTime? ProcessedAt);

public sealed record FaceSampleResultRequest
{
    /// <summary><c>Accepted</c> (wymaga model i embeddings) albo <c>Rejected</c> (wymaga rejectionReason).</summary>
    [Required, EnumDataType(typeof(FaceSampleStatus))]
    public FaceSampleStatus? Status { get; init; }

    [MaxLength(256)]
    public string? RejectionReason { get; init; }

    [MaxLength(64)]
    public string? Model { get; init; }

    public List<EmbeddingDto>? Embeddings { get; init; }
}

public sealed record PutEmbeddingsRequest
{
    [Required, MaxLength(64)]
    public string Model { get; init; } = string.Empty;

    [Required]
    public List<EmbeddingDto> Embeddings { get; init; } = [];
}

public sealed record FaceSyncDto(int Version, IReadOnlyList<FaceSyncIdentityDto> Identities);

public sealed record FaceSyncIdentityDto(
    Guid Id,
    string Kind,
    Guid? UserId,
    string DisplayName,
    IReadOnlyList<FaceSyncSampleDto> Samples);

/// <summary><c>needsEmbeddings</c>: zdjęcie czeka na przetworzenie albo brak wektorów żądanego modelu.</summary>
public sealed record FaceSyncSampleDto(
    Guid Id,
    FaceSampleStatus Status,
    DateTime CreatedAt,
    IReadOnlyList<EmbeddingDto> Embeddings,
    bool NeedsEmbeddings);
