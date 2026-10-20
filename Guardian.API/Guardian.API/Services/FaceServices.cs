using System.Text.Json;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Infrastructure.Push;
using Guardian.API.Infrastructure.Storage;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Guardian.API.Repositories;
using Microsoft.Extensions.Options;

namespace Guardian.API.Services;

public static class FaceMapping
{
    public static string Kind(FaceIdentity identity) => identity.FamilyId is null ? "User" : "Family";

    public static FaceIdentityDto ToDto(FaceIdentitySummary s) => new(
        s.Identity.Id, Kind(s.Identity), s.Identity.UserId, s.Identity.DisplayName,
        s.SamplesCount, s.AcceptedCount, s.PendingCount, s.Identity.ConsentAt);

    public static FaceSampleDto ToDto(FaceSample s) => new(
        s.Id, s.IdentityId, s.Status, s.Source, s.RejectionReason, s.CreatedAt, s.ProcessedAt);
}

/// <summary>Profile twarzy zarządzane przez administratora rodziny.</summary>
public sealed class FaceIdentityService(
    FamilyAccessService access,
    FaceIdentityRepository identities,
    FaceSampleRepository samples,
    FamilyMemberRepository members,
    StoredFileRepository storedFiles,
    UnitOfWork uow,
    IFileStorage storage,
    TimeProvider time,
    ILogger<FaceIdentityService> logger)
{
    public async Task<IReadOnlyList<FaceIdentityDto>> ListAsync(Guid familyId, Guid userId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, userId, ct: ct);
        var list = await identities.ListInScopeAsync(familyId, ct);
        return list.Select(FaceMapping.ToDto).ToList();
    }

    /// <summary>
    /// <c>displayName</c> → profil rodzinny (osoba bez konta); <c>userId</c> → profil członka rodziny
    /// (zwraca istniejący, jeśli już jest). Zgodę rejestruje administrator (<c>consent_given_by_id</c>).
    /// </summary>
    public async Task<(FaceIdentityDto Identity, bool Created)> CreateAsync(Guid familyId, Guid actorId,
        CreateFaceIdentityRequest request, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        if ((request.DisplayName is null) == (request.UserId is null))
            throw new ValidationException("displayName", "Podaj displayName (osoba bez konta) albo userId (członek rodziny).");

        var now = time.GetUtcNow().UtcDateTime;
        FaceIdentity identity;
        if (request.UserId is { } userId)
        {
            var member = await members.FindWithUserAsync(familyId, userId, ct) ?? throw new NotFoundException();
            if (member.User.FaceIdentity is { } existing)
                return (FaceMapping.ToDto((await identities.FindSummaryAsync(existing.Id, ct))!), false);

            identity = new FaceIdentity
            {
                UserId = userId,
                DisplayName = $"{member.User.FirstName} {member.User.LastName}".Trim(),
                ConsentAt = now,
                ConsentGivenById = actorId,
            };
        }
        else
        {
            identity = new FaceIdentity
            {
                FamilyId = familyId,
                DisplayName = Guard.Name(request.DisplayName, "displayName"),
                ConsentAt = now,
                ConsentGivenById = actorId,
            };
        }

        identities.Add(identity);
        await uow.SaveChangesAsync(ct);
        await access.BumpForIdentityAsync(identity, ct);
        return (FaceMapping.ToDto(new FaceIdentitySummary(identity, 0, 0, 0)), true);
    }

    public async Task<FaceIdentityDto> RenameAsync(Guid familyId, Guid actorId, Guid identityId, UpdateFaceIdentityRequest request,
        CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var identity = await RequireFamilyProfileAsync(familyId, identityId, ct);
        identity.DisplayName = Guard.Name(request.DisplayName, "displayName");
        await uow.SaveChangesAsync(ct);
        await access.BumpFaceDataVersionAsync(familyId, ct);
        return FaceMapping.ToDto((await identities.FindSummaryAsync(identityId, ct))!);
    }

    public async Task DeleteAsync(Guid familyId, Guid actorId, Guid identityId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var identity = await RequireFamilyProfileAsync(familyId, identityId, ct);
        var files = await samples.ListFilesForIdentityAsync(identityId, ct);

        await using (var transaction = await uow.BeginTransactionAsync(ct))
        {
            identities.Remove(identity);
            await uow.SaveChangesAsync(ct);
            storedFiles.RemoveRange(files);
            await uow.SaveChangesAsync(ct);
            await transaction.CommitAsync(ct);
        }

        await FileCleanup.DeleteAsync(storage, files, logger);
        await access.BumpFaceDataVersionAsync(familyId, ct);
    }

    /// <summary>Administrator rodziny zmienia tylko profile rodzinne; profilem konta zarządza jego właściciel.</summary>
    private async Task<FaceIdentity> RequireFamilyProfileAsync(Guid familyId, Guid identityId, CancellationToken ct)
    {
        var identity = await identities.FindInScopeAsync(familyId, identityId, ct) ?? throw new NotFoundException();
        if (identity.FamilyId is null)
            throw new ForbiddenException("insufficient_role", "Profil konta użytkownika może zmienić tylko jego właściciel.");
        return identity;
    }
}

/// <summary>Zdjęcia twarzy i embeddingi wysyłane przez stację (zasięg = rodzina stacji).</summary>
public sealed class FaceSampleService(
    FamilyAccessService access,
    FaceIdentityRepository identities,
    FaceSampleRepository samples,
    FaceEmbeddingRepository embeddings,
    StoredFileRepository storedFiles,
    UnitOfWork uow,
    IFileStorage storage,
    IOptions<StorageOptions> storageOptions,
    PushQueue push,
    TimeProvider time,
    ILogger<FaceSampleService> logger)
{
    private static readonly Dictionary<string, string> ImageExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ["image/jpeg"] = "jpg",
        ["image/png"] = "png",
    };

    /// <summary>Zdjęcie z desktopu od razu z embeddingami (status Accepted). Idempotentne po <c>metadata.id</c>.</summary>
    public async Task<(FaceSampleDto Sample, bool Created)> UploadAsync(Guid familyId, Guid deviceId, IFormFile? file,
        string? metadataJson, CancellationToken ct)
    {
        var metadata = ParseMetadata(metadataJson);
        if (file is null || file.Length == 0)
            throw new ValidationException("file", "Brak pliku ze zdjęciem.");
        if (!ImageExtensions.TryGetValue(file.ContentType ?? string.Empty, out var extension))
            throw new UnsupportedMediaTypeException("Dozwolone są tylko zdjęcia JPEG i PNG.");
        if (file.Length > storageOptions.Value.MaxImageBytes)
            throw new PayloadTooLargeException();

        var sampleId = metadata.Id!.Value;
        if (await samples.FindAsync(sampleId, ct) is { } existing)
        {
            var inScope = await samples.FindInScopeAsync(familyId, sampleId, ct) is not null;
            if (!inScope || existing.IdentityId != metadata.IdentityId)
                throw new ConflictException("id_conflict", "Zdjęcie o tym id już istnieje.");
            return (FaceMapping.ToDto(existing), false);
        }

        var identity = await identities.FindInScopeAsync(familyId, metadata.IdentityId!.Value, ct) ?? throw new NotFoundException();
        var model = EmbeddingValidator.Validate(metadata.Model, metadata.Embeddings, requireOriginal: true);

        await using var content = file.OpenReadStream();
        if (ImageSignature.Detect(content)?.Extension != extension)  // treść pliku musi zgadzać się z Content-Type
            throw new UnsupportedMediaTypeException("Treść pliku nie jest obrazem JPEG/PNG.");
        var stored = await storage.SaveAsync(FileKeys.FaceSample(identity.Id, sampleId, extension), content, file.ContentType!,
            storageOptions.Value.MaxImageBytes, ct);
        storedFiles.Add(stored);

        var sample = new FaceSample
        {
            Id = sampleId,
            IdentityId = identity.Id,
            File = stored,
            Source = FaceSampleSource.Desktop,
            Status = FaceSampleStatus.Accepted,
            ProcessedAt = time.GetUtcNow().UtcDateTime,
            ProcessedByDeviceId = deviceId,
        };
        foreach (var e in metadata.Embeddings)
            sample.Embeddings.Add(new FaceEmbedding { Model = model, Variant = e.Variant, Vector = e.Vector });
        samples.Add(sample);

        await uow.SaveChangesAsync(ct);
        await access.BumpForIdentityAsync(identity, ct);
        return (FaceMapping.ToDto(sample), true);
    }

    public async Task DeleteAsync(Guid familyId, Guid sampleId, CancellationToken ct)
    {
        var sample = await samples.FindInScopeAsync(familyId, sampleId, ct) ?? throw new NotFoundException();
        var file = sample.File;
        samples.Remove(sample);
        storedFiles.Remove(file);
        await uow.SaveChangesAsync(ct);

        await FileCleanup.DeleteAsync(storage, [file], logger);
        await access.BumpForIdentityAsync(sample.Identity, ct);
    }

    public async Task<(Stream Content, string ContentType)> OpenFileAsync(Guid familyId, Guid sampleId, CancellationToken ct)
    {
        var sample = await samples.FindInScopeAsync(familyId, sampleId, ct) ?? throw new NotFoundException();
        return (await storage.OpenReadAsync(sample.File, ct), sample.File.ContentType);
    }

    /// <summary>Wynik przetworzenia zdjęcia <c>Pending</c> (np. dodanego z telefonu). Ponowne wysłanie → 409.</summary>
    public async Task<FaceSampleDto> SubmitResultAsync(Guid familyId, Guid deviceId, Guid sampleId, FaceSampleResultRequest request,
        CancellationToken ct)
    {
        var sample = await samples.FindInScopeAsync(familyId, sampleId, ct) ?? throw new NotFoundException();
        if (sample.Status != FaceSampleStatus.Pending)
            throw new ConflictException("sample_already_processed", "Zdjęcie zostało już przetworzone.");

        switch (request.Status)
        {
            case FaceSampleStatus.Accepted:
                var model = EmbeddingValidator.Validate(request.Model, request.Embeddings, requireOriginal: true);
                await UpsertEmbeddingsAsync(sample.Id, model, request.Embeddings!, ct);
                sample.RejectionReason = null;
                break;
            case FaceSampleStatus.Rejected:
                sample.RejectionReason = Guard.Name(request.RejectionReason, "rejectionReason", 256);
                break;
            default:
                throw new ValidationException("status", "Dozwolone wartości: Accepted, Rejected.");
        }

        sample.Status = request.Status!.Value;
        sample.ProcessedAt = time.GetUtcNow().UtcDateTime;
        sample.ProcessedByDeviceId = deviceId;
        await uow.SaveChangesAsync(ct);
        await access.BumpForIdentityAsync(sample.Identity, ct);
        if (sample.Source == FaceSampleSource.Mobile)
            push.Enqueue(new FaceSamplePushJob(sample.Id));  // właściciel dowiaduje się o wyniku na telefonie
        return FaceMapping.ToDto(sample);
    }

    /// <summary>Dołożenie embeddingów innego modelu do przyjętego zdjęcia (po zmianie modelu w desktopie).</summary>
    public async Task PutEmbeddingsAsync(Guid familyId, Guid sampleId, PutEmbeddingsRequest request, CancellationToken ct)
    {
        var sample = await samples.FindInScopeAsync(familyId, sampleId, ct) ?? throw new NotFoundException();
        if (sample.Status != FaceSampleStatus.Accepted)
            throw new ConflictException("sample_not_accepted", "Embeddingi można dodać tylko do przyjętego zdjęcia.");

        var model = EmbeddingValidator.Validate(request.Model, request.Embeddings, requireOriginal: false);
        await UpsertEmbeddingsAsync(sample.Id, model, request.Embeddings, ct);
        await uow.SaveChangesAsync(ct);
        await access.BumpForIdentityAsync(sample.Identity, ct);
    }

    /// <summary>Upsert po (zdjęcie, model, wariant) — ponowienie żądania jest bezpieczne.</summary>
    private async Task UpsertEmbeddingsAsync(Guid sampleId, string model, IEnumerable<EmbeddingDto> items, CancellationToken ct)
    {
        var existing = (await embeddings.ListAsync(sampleId, model, ct)).ToDictionary(e => e.Variant, StringComparer.Ordinal);
        foreach (var item in items)
        {
            if (existing.TryGetValue(item.Variant, out var embedding))
                embedding.Vector = item.Vector;
            else
                embeddings.Add(new FaceEmbedding { SampleId = sampleId, Model = model, Variant = item.Variant, Vector = item.Vector });
        }
    }

    private static FaceSampleMetadata ParseMetadata(string? json)
    {
        if (string.IsNullOrWhiteSpace(json))
            throw new ValidationException("metadata", "Brak części metadata (JSON).");
        FaceSampleMetadata? metadata;
        try
        {
            metadata = JsonSerializer.Deserialize<FaceSampleMetadata>(json, JsonSerializerOptions.Web);
        }
        catch (JsonException)
        {
            throw new ValidationException("metadata", "Niepoprawny JSON w części metadata.");
        }
        if (metadata?.Id is null || metadata.IdentityId is null)
            throw new ValidationException("metadata", "Wymagane pola: id, identityId, model, embeddings.");
        return metadata;
    }
}

/// <summary>Migawka bazy twarzy rodziny dla stacji (pełna, bo danych jest mało).</summary>
public sealed class FaceSyncService(FamilyRepository families, FaceIdentityRepository identities)
{
    /// <summary>Zwraca null, gdy stacja ma aktualną wersję (kontroler odpowiada 304).</summary>
    public async Task<FaceSyncDto?> GetSnapshotAsync(Guid familyId, int? knownVersion, string? model, CancellationToken ct)
    {
        var trimmedModel = Guard.Name(model, "model", 64);
        // Wersja czytana przed danymi: migawka jest co najmniej tak świeża jak zwrócona wersja.
        var version = await families.GetFaceDataVersionAsync(familyId, ct);
        if (knownVersion == version)
            return null;

        var snapshot = await identities.GetSnapshotAsync(familyId, trimmedModel, ct);
        var items = snapshot.Select(i => new FaceSyncIdentityDto(
            i.Id, FaceMapping.Kind(i), i.UserId, i.DisplayName,
            i.Samples.Select(s => new FaceSyncSampleDto(
                s.Id, s.Status, s.CreatedAt,
                s.Embeddings.OrderBy(e => e.Variant).Select(e => new EmbeddingDto { Variant = e.Variant, Vector = e.Vector }).ToList(),
                NeedsEmbeddings: s.Status == FaceSampleStatus.Pending || s.Embeddings.Count == 0)).ToList())).ToList();
        return new FaceSyncDto(version, items);
    }
}
