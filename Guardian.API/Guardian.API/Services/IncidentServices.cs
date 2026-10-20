using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Infrastructure.Push;
using Guardian.API.Infrastructure.Storage;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Guardian.API.Repositories;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using Microsoft.Net.Http.Headers;

namespace Guardian.API.Services;

/// <summary>Powiadomienie domowników o nowym incydencie.</summary>
public interface IIncidentNotifier
{
    Task IncidentCreatedAsync(Incident incident, CancellationToken ct);
}

/// <summary>Tylko kolejkuje wysyłkę push — odpowiedź dla stacji nie czeka na FCM.</summary>
public sealed class PushIncidentNotifier(PushQueue queue) : IIncidentNotifier
{
    public Task IncidentCreatedAsync(Incident incident, CancellationToken ct)
    {
        queue.Enqueue(new IncidentPushJob(incident.Id));
        return Task.CompletedTask;
    }
}

public sealed class IncidentService(
    FamilyAccessService access,
    IncidentRepository incidents,
    CameraRepository cameras,
    FaceIdentityRepository identities,
    FamilyMemberRepository members,
    StoredFileRepository storedFiles,
    UserRepository users,
    UnitOfWork uow,
    IFileStorage storage,
    FileUrlSigner signer,
    IIncidentNotifier notifier,
    IOptions<StorageOptions> storageOptions,
    TimeProvider time,
    ILogger<IncidentService> logger)
{
    /// <summary>Tolerancja różnicy zegarów między stacją a serwerem.</summary>
    private static readonly TimeSpan MaxClockSkew = TimeSpan.FromMinutes(5);

    public const int DefaultPageSize = 20;
    public const int MaxPageSize = 100;

    // ---- stacja (klucz urządzenia) ----

    /// <summary>Idempotentne po <c>id</c>: ponowienie przez tę samą stację zwraca istniejący incydent.</summary>
    public async Task<(IncidentDto Incident, bool Created)> CreateAsync(Guid familyId, Guid deviceId, CreateIncidentRequest request,
        CancellationToken ct)
    {
        var id = request.Id!.Value;
        if (await FindExistingAsync(id, deviceId, ct) is { } existing)
            return (existing, false);

        var startedAt = Guard.Utc(request.StartedAt!.Value);
        var endedAt = Guard.Utc(request.EndedAt!.Value);
        if (endedAt < startedAt)
            throw new ValidationException("endedAt", "endedAt nie może być wcześniejsze niż startedAt.");
        if (startedAt > time.GetUtcNow().UtcDateTime + MaxClockSkew)
            throw new ValidationException("startedAt", "startedAt jest w przyszłości.");

        var camera = string.IsNullOrWhiteSpace(request.CameraLocalId)
            ? null
            : await cameras.FindByLocalIdAsync(deviceId, request.CameraLocalId.Trim(), ct);

        var requestedIds = (request.RecognizedIdentityIds ?? []).Distinct().ToList();
        var recognizedIds = requestedIds.Count == 0 ? [] : await identities.FilterInScopeAsync(familyId, requestedIds, ct);
        if (recognizedIds.Count != requestedIds.Count)
            logger.LogWarning("Incydent {IncidentId}: pominięto profile spoza rodziny: {Ids}", id, requestedIds.Except(recognizedIds));

        var incident = new Incident
        {
            Id = id,
            FamilyId = familyId,
            DeviceId = deviceId,
            CameraId = camera?.Id,
            Reason = request.Reason!.Value,
            StartedAt = startedAt,
            EndedAt = endedAt,
            PersonsCount = request.PersonsCount,
        };
        foreach (var identityId in recognizedIds)
            incident.RecognizedIdentities.Add(new IncidentIdentity { IdentityId = identityId });
        incidents.Add(incident);

        try
        {
            await uow.SaveChangesAsync(ct);
        }
        catch (DbUpdateException ex) when (DbErrors.IsUniqueViolation(ex))
        {
            // Równoległe ponowienie tego samego żądania.
            return (await FindExistingAsync(id, deviceId, ct) ?? throw IdConflict(), false);
        }

        try
        {
            await notifier.IncidentCreatedAsync(incident, ct);
        }
        catch (Exception ex)
        {
            logger.LogError(ex, "Nie udało się wysłać powiadomienia o incydencie {IncidentId}", id);
        }
        return (ToDeviceDto(incident), true);
    }

    /// <summary>Upload strumieniowy (bez buforowania w pamięci); kolejna próba nadpisuje poprzednią.</summary>
    public Task UploadVideoAsync(Guid deviceId, Guid incidentId, string? contentType, long? contentLength, Stream body, CancellationToken ct) =>
        UploadAsync(deviceId, incidentId, contentType, contentLength, body, "video/mp4", storageOptions.Value.MaxVideoBytes,
            FileKeys.IncidentVideo, i => i.VideoFile, (i, f) => i.VideoFile = f, ct);

    public Task UploadThumbnailAsync(Guid deviceId, Guid incidentId, string? contentType, long? contentLength, Stream body, CancellationToken ct) =>
        UploadAsync(deviceId, incidentId, contentType, contentLength, body, "image/jpeg", storageOptions.Value.MaxThumbnailBytes,
            FileKeys.IncidentThumbnail, i => i.ThumbnailFile, (i, f) => i.ThumbnailFile = f, ct);

    // ---- użytkownik (JWT) ----

    public async Task<IncidentPageDto> ListAsync(Guid userId, Guid? familyId, IncidentStatus? status, bool unreadOnly, Guid? before,
        int? limit, CancellationToken ct)
    {
        var pageSize = limit ?? DefaultPageSize;
        if (pageSize is < 1 or > MaxPageSize)
            throw new ValidationException("limit", $"limit: 1–{MaxPageSize}.");

        var joined = await JoinedAtAsync(userId, familyId, ct);
        var rows = await incidents.ListAsync(userId, [.. joined.Keys], status, unreadOnly, before, pageSize + 1, ct);
        var hasMore = rows.Count > pageSize;
        var page = rows.Take(pageSize).Select(i => ToListItem(i, IsRead(i, userId, joined[i.FamilyId]))).ToList();
        return new IncidentPageDto(page, hasMore ? page[^1].Id : null);
    }

    public async Task<IncidentDetailsDto> GetAsync(Guid userId, Guid incidentId, CancellationToken ct)
    {
        var incident = await RequireIncidentAsync(userId, incidentId, FamilyRole.Member, details: true, ct);
        return await ToDetailsAsync(incident, userId, ct);
    }

    // ---- odczyty (aplikacja mobilna) ----

    /// <summary>Idempotentne: ponowne oznaczenie nie jest błędem.</summary>
    public async Task MarkReadAsync(Guid userId, Guid incidentId, CancellationToken ct)
    {
        await RequireIncidentAsync(userId, incidentId, FamilyRole.Member, details: false, ct);
        if (await incidents.IsReadAsync(incidentId, userId, ct))
            return;
        incidents.AddReads([new IncidentRead { IncidentId = incidentId, UserId = userId, ReadAt = time.GetUtcNow().UtcDateTime }]);
        try
        {
            await uow.SaveChangesAsync(ct);
        }
        catch (DbUpdateException ex) when (DbErrors.IsUniqueViolation(ex))
        {
            // równoległe oznaczenie z drugiego telefonu tego samego użytkownika
        }
    }

    public async Task<MarkAllReadResponse> MarkAllReadAsync(Guid userId, Guid? familyId, CancellationToken ct)
    {
        var joined = await JoinedAtAsync(userId, familyId, ct);
        var ids = await incidents.ListUnreadIdsAsync(userId, [.. joined.Keys], ct);
        var now = time.GetUtcNow().UtcDateTime;
        incidents.AddReads(ids.Select(id => new IncidentRead { IncidentId = id, UserId = userId, ReadAt = now }));
        await uow.SaveChangesAsync(ct);
        return new MarkAllReadResponse(ids.Count);
    }

    public async Task<UnreadCountDto> UnreadCountAsync(Guid userId, CancellationToken ct)
    {
        var familyIds = await members.ListFamilyIdsForUserAsync(userId, ct);
        var counts = await incidents.CountUnreadAsync(userId, familyIds, ct);
        return new UnreadCountDto(counts.Sum(c => c.Count), counts);
    }

    /// <summary>Rodziny, z których użytkownik widzi zdarzenia, i data dołączenia do każdej z nich.</summary>
    private async Task<Dictionary<Guid, DateTime>> JoinedAtAsync(Guid userId, Guid? familyId, CancellationToken ct)
    {
        if (familyId is { } id)
        {
            var member = await access.RequireMemberAsync(id, userId, ct: ct);
            return new Dictionary<Guid, DateTime> { [id] = member.JoinedAt };
        }
        var memberships = await members.ListForUserAsync(userId, ct);
        return memberships.ToDictionary(m => m.FamilyId, m => m.JoinedAt);
    }

    /// <summary>Zdarzenia zapisane przed dołączeniem do rodziny traktujemy jak przeczytane.</summary>
    private static bool IsRead(Incident incident, Guid userId, DateTime joinedAt) =>
        incident.CreatedAt < joinedAt || incident.Reads.Any(r => r.UserId == userId);

    public async Task<FileUrlDto> GetVideoUrlAsync(Guid userId, Guid incidentId, CancellationToken ct)
    {
        var incident = await RequireIncidentAsync(userId, incidentId, FamilyRole.Member, details: false, ct);
        if (incident.VideoFile?.UploadedAt is null)
            throw new NotFoundException("Nagranie nie zostało jeszcze wgrane.");
        var url = signer.CreateUrl(incident.VideoFile.Id);
        return new FileUrlDto(url.Url, url.ExpiresAt);
    }

    public async Task<IncidentDetailsDto> UpdateStatusAsync(Guid userId, Guid incidentId, UpdateIncidentStatusRequest request,
        CancellationToken ct)
    {
        var incident = await RequireIncidentAsync(userId, incidentId, FamilyRole.Member, details: true, ct);
        incident.Status = request.Status!.Value;
        if (incident.Status == IncidentStatus.New)
        {
            incident.ReviewedById = null;
            incident.ReviewedBy = null;
            incident.ReviewedAt = null;
        }
        else
        {
            incident.ReviewedBy = await users.FindByIdAsync(userId, ct);
            incident.ReviewedAt = time.GetUtcNow().UtcDateTime;
        }
        if (request.Note is not null)
            incident.Note = string.IsNullOrWhiteSpace(request.Note) ? null : request.Note.Trim();

        await uow.SaveChangesAsync(ct);
        return await ToDetailsAsync(incident, userId, ct);
    }

    public async Task DeleteAsync(Guid userId, Guid incidentId, CancellationToken ct)
    {
        var incident = await RequireIncidentAsync(userId, incidentId, FamilyRole.Admin, details: false, ct);
        List<StoredFile> files = [.. new[] { incident.VideoFile, incident.ThumbnailFile }.OfType<StoredFile>()];
        incidents.Remove(incident);
        storedFiles.RemoveRange(files);
        await uow.SaveChangesAsync(ct);
        await FileCleanup.DeleteAsync(storage, files, logger);
    }

    // ---- pomocnicze ----

    private async Task<IncidentDto?> FindExistingAsync(Guid id, Guid deviceId, CancellationToken ct)
    {
        var existing = await incidents.FindWithDetailsAsync(id, ct);
        if (existing is null)
            return null;
        if (existing.DeviceId != deviceId)
            throw IdConflict();
        return ToDeviceDto(existing);
    }

    /// <summary>Incydent spoza rodzin użytkownika → 404; za niska rola → 403.</summary>
    private async Task<Incident> RequireIncidentAsync(Guid userId, Guid incidentId, FamilyRole minRole, bool details, CancellationToken ct)
    {
        var incident = (details ? await incidents.FindWithDetailsAsync(incidentId, ct) : await incidents.FindAsync(incidentId, ct))
            ?? throw new NotFoundException();
        await access.RequireMemberAsync(incident.FamilyId, userId, minRole, ct);
        return incident;
    }

    private async Task UploadAsync(Guid deviceId, Guid incidentId, string? contentType, long? contentLength, Stream body,
        string expectedType, long maxBytes, Func<Guid, Guid, string> key,
        Func<Incident, StoredFile?> getFile, Action<Incident, StoredFile> setFile, CancellationToken ct)
    {
        if (!MediaTypeHeaderValue.TryParse(contentType, out var mediaType)
            || !string.Equals(mediaType.MediaType.Value, expectedType, StringComparison.OrdinalIgnoreCase))
            throw new UnsupportedMediaTypeException($"Wymagany Content-Type: {expectedType}.");
        if (contentLength > maxBytes)
            throw new PayloadTooLargeException();

        var incident = await incidents.FindAsync(incidentId, ct);
        if (incident is null || incident.DeviceId != deviceId)
            throw new NotFoundException();

        var saved = await storage.SaveAsync(key(incident.FamilyId, incident.Id), body, expectedType, maxBytes, ct);
        if (getFile(incident) is { } current)
        {
            current.SizeBytes = saved.SizeBytes;
            current.Sha256 = saved.Sha256;
            current.ContentType = saved.ContentType;
            current.UploadedAt = saved.UploadedAt;
        }
        else
        {
            storedFiles.Add(saved);
            setFile(incident, saved);
        }
        await uow.SaveChangesAsync(ct);
    }

    private static int DurationSeconds(Incident i) => (int)Math.Round((i.EndedAt - i.StartedAt).TotalSeconds);

    private static bool IsUploaded(StoredFile? file) => file?.UploadedAt is not null;

    private string? ThumbnailUrl(Incident i) => IsUploaded(i.ThumbnailFile) ? signer.CreateUrl(i.ThumbnailFile!.Id).Url : null;

    private static IncidentDto ToDeviceDto(Incident i) => new(
        i.Id, i.FamilyId, i.CameraId, i.Reason, i.Status, i.StartedAt, i.EndedAt, i.PersonsCount,
        IsUploaded(i.VideoFile), IsUploaded(i.ThumbnailFile),
        i.RecognizedIdentities.Select(r => r.IdentityId).ToList());

    private IncidentListItemDto ToListItem(Incident i, bool isRead) => new(
        i.Id, i.FamilyId, i.Device?.Name, i.Camera?.Name, i.Reason, i.Status, i.StartedAt, DurationSeconds(i),
        i.PersonsCount, IsUploaded(i.VideoFile), ThumbnailUrl(i), isRead);

    private async Task<IncidentDetailsDto> ToDetailsAsync(Incident i, Guid userId, CancellationToken ct)
    {
        var member = await access.RequireMemberAsync(i.FamilyId, userId, ct: ct);
        return new IncidentDetailsDto(
            i.Id, i.FamilyId, i.DeviceId, i.Device?.Name, i.CameraId, i.Camera?.Name, i.Reason, i.Status,
            i.StartedAt, i.EndedAt, DurationSeconds(i), i.PersonsCount, IsUploaded(i.VideoFile), ThumbnailUrl(i),
            i.RecognizedIdentities.Select(r => new RecognizedIdentityDto(r.IdentityId, r.Identity.DisplayName)).ToList(),
            i.ReviewedBy is null ? null : new ReviewerDto(i.ReviewedBy.Id, i.ReviewedBy.FirstName, i.ReviewedBy.LastName),
            i.ReviewedAt, i.Note, i.CreatedAt,
            IsRead(i, userId, member.JoinedAt),
            i.Reads.OrderBy(r => r.ReadAt).Select(r => new IncidentReaderDto(r.UserId, r.User.FirstName, r.User.LastName, r.ReadAt)).ToList());
    }

    private static ConflictException IdConflict() =>
        new("id_conflict", "Incydent o tym id został zgłoszony przez inną stację.");
}

/// <summary>Pobieranie plików przez podpisane URL-e.</summary>
public sealed class FileService(StoredFileRepository storedFiles, IFileStorage storage, FileUrlSigner signer, TimeProvider time)
{
    /// <summary>Błędny lub wygasły podpis → 404 (nie zdradzamy powodu).</summary>
    public async Task<(Stream Content, string ContentType, TimeSpan MaxAge)> OpenSignedAsync(Guid fileId, long exp, string? sig,
        CancellationToken ct)
    {
        if (!signer.Verify(fileId, exp, sig))
            throw new NotFoundException();
        var file = await storedFiles.FindUploadedAsync(fileId, ct) ?? throw new NotFoundException();
        var maxAge = DateTimeOffset.FromUnixTimeSeconds(exp) - time.GetUtcNow();
        return (await storage.OpenReadAsync(file, ct), file.ContentType, maxAge);
    }
}
