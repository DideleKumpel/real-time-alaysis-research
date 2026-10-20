using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Infrastructure.Storage;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Guardian.API.Repositories;
using Microsoft.AspNetCore.Identity;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;

namespace Guardian.API.Services;

/// <summary>
/// „Moja twarz” w aplikacji mobilnej: zgoda, zdjęcia (przetwarza je stacja), usunięcie danych biometrycznych.
/// Profil konta jest jeden i rozpoznawany we wszystkich rodzinach użytkownika.
/// </summary>
public sealed class MyFaceService(
    FamilyAccessService access,
    FaceIdentityRepository identities,
    FaceSampleRepository samples,
    StoredFileRepository storedFiles,
    DeviceRepository devices,
    UserRepository users,
    UnitOfWork uow,
    IFileStorage storage,
    FileUrlSigner signer,
    IOptions<StorageOptions> storageOptions,
    TimeProvider time,
    ILogger<MyFaceService> logger)
{
    public const int MaxSamples = 10;

    public async Task<MyFaceDto> GetAsync(Guid userId, CancellationToken ct)
    {
        var identity = await identities.FindByUserIdAsync(userId, ct);
        var summary = identity is null ? null : await identities.FindSummaryAsync(identity.Id, ct);
        var rejected = identity is null ? 0 : await samples.CountByStatusAsync(identity.Id, FaceSampleStatus.Rejected, ct);
        var online = time.GetUtcNow().UtcDateTime - DeviceService.OnlineWindow;
        return new MyFaceDto(
            identity is not null,
            identity?.ConsentAt,
            summary?.AcceptedCount ?? 0,
            summary?.PendingCount ?? 0,
            rejected,
            MaxSamples,
            await devices.AnyOnlineForUserAsync(userId, online, ct));
    }

    /// <summary>Zgoda użytkownika; tworzy profil albo potwierdza profil założony wcześniej przez administratora.</summary>
    public async Task<MyFaceDto> ConsentAsync(Guid userId, CancellationToken ct)
    {
        var now = time.GetUtcNow().UtcDateTime;
        var identity = await identities.FindByUserIdAsync(userId, ct);
        if (identity is null)
        {
            var user = await users.FindByIdAsync(userId, ct) ?? throw new NotFoundException();
            identity = new FaceIdentity { UserId = userId, DisplayName = $"{user.FirstName} {user.LastName}".Trim() };
            identities.Add(identity);
        }
        if (identity.ConsentGivenById != userId)
        {
            identity.ConsentAt = now;
            identity.ConsentGivenById = userId;
        }
        await uow.SaveChangesAsync(ct);
        await access.BumpForIdentityAsync(identity, ct);
        return await GetAsync(userId, ct);
    }

    public async Task<IReadOnlyList<MyFaceSampleDto>> ListSamplesAsync(Guid userId, CancellationToken ct)
    {
        var identity = await identities.FindByUserIdAsync(userId, ct);
        if (identity is null)
            return [];
        var list = await samples.ListForIdentityAsync(identity.Id, ct);
        return list.Select(ToDto).ToList();
    }

    /// <summary>Zdjęcie trafia jako Pending — wektory policzy pierwsza stacja z rodzin użytkownika. Idempotentne po <c>id</c>.</summary>
    public async Task<(MyFaceSampleDto Sample, bool Created)> UploadAsync(Guid userId, IFormFile? file, Guid? sampleId, CancellationToken ct)
    {
        var identity = await identities.FindByUserIdAsync(userId, ct);
        if (identity?.ConsentAt is null)
            throw new ForbiddenException("consent_required", "Najpierw wyraź zgodę na przetwarzanie danych twarzy.");

        var id = sampleId ?? Guid.CreateVersion7();
        if (await samples.FindAsync(id, ct) is { } existing)
        {
            if (existing.IdentityId != identity.Id)
                throw new ConflictException("id_conflict", "Zdjęcie o tym id już istnieje.");
            await samples.LoadFileAsync(existing, ct);
            return (ToDto(existing), false);
        }

        if (await samples.CountActiveAsync(identity.Id, ct) >= MaxSamples)
            throw new ConflictException("sample_limit", $"Można dodać najwyżej {MaxSamples} zdjęć twarzy — usuń któreś z obecnych.");
        if (file is null || file.Length == 0)
            throw new ValidationException("file", "Brak pliku ze zdjęciem.");
        var maxBytes = storageOptions.Value.MaxImageBytes;
        if (file.Length > maxBytes)
            throw new PayloadTooLargeException();

        await using var content = file.OpenReadStream();
        var type = ImageSignature.Detect(content) ?? throw new UnsupportedMediaTypeException("Dozwolone są tylko zdjęcia JPEG i PNG.");
        var stored = await storage.SaveAsync(FileKeys.FaceSample(identity.Id, id, type.Extension), content, type.ContentType, maxBytes, ct);
        storedFiles.Add(stored);

        var sample = new FaceSample
        {
            Id = id,
            IdentityId = identity.Id,
            File = stored,
            Source = FaceSampleSource.Mobile,
            Status = FaceSampleStatus.Pending,
            CreatedById = userId,
        };
        samples.Add(sample);
        await uow.SaveChangesAsync(ct);
        await access.BumpForIdentityAsync(identity, ct);
        return (ToDto(sample), true);
    }

    public async Task DeleteSampleAsync(Guid userId, Guid sampleId, CancellationToken ct)
    {
        var identity = await identities.FindByUserIdAsync(userId, ct) ?? throw new NotFoundException();
        var sample = await samples.FindAsync(sampleId, ct);
        if (sample is null || sample.IdentityId != identity.Id)
            throw new NotFoundException();
        await samples.LoadFileAsync(sample, ct);

        var file = sample.File;
        samples.Remove(sample);
        storedFiles.Remove(file);
        await uow.SaveChangesAsync(ct);
        await FileCleanup.DeleteAsync(storage, [file], logger);
        await access.BumpForIdentityAsync(identity, ct);
    }

    /// <summary>RODO: profil, wszystkie zdjęcia, pliki i wektory. Zgoda zostaje wycofana.</summary>
    public async Task DeleteAllAsync(Guid userId, CancellationToken ct)
    {
        var identity = await identities.FindByUserIdAsync(userId, ct);
        if (identity is null)
            return;
        var files = await samples.ListFilesForIdentityAsync(identity.Id, ct);

        await using (var transaction = await uow.BeginTransactionAsync(ct))
        {
            identities.Remove(identity);
            await uow.SaveChangesAsync(ct);
            storedFiles.RemoveRange(files);
            await uow.SaveChangesAsync(ct);
            await transaction.CommitAsync(ct);
        }

        await FileCleanup.DeleteAsync(storage, files, logger);
        await access.BumpForIdentityAsync(identity, ct);
        logger.LogInformation("Usunięto dane twarzy użytkownika {UserId}", userId);
    }

    private MyFaceSampleDto ToDto(FaceSample s) =>
        new(s.Id, s.Status, s.RejectionReason, s.CreatedAt, s.ProcessedAt, signer.CreateUrl(s.FileId).Url);
}

/// <summary>Telefony użytkownika zarejestrowane do powiadomień push.</summary>
public sealed class PushTokenService(PushTokenRepository tokens, UnitOfWork uow, TimeProvider time)
{
    /// <summary>Upsert po tokenie; token innego konta (przelogowanie na tym samym telefonie) przechodzi na bieżące.</summary>
    public async Task RegisterAsync(Guid userId, RegisterPushTokenRequest request, CancellationToken ct)
    {
        var now = time.GetUtcNow().UtcDateTime;
        var token = await tokens.FindAsync(request.Token, ct);
        if (token is null)
        {
            token = new PushToken { Token = request.Token, CreatedAt = now };
            tokens.Add(token);
        }
        token.UserId = userId;
        token.Platform = request.Platform!.Value;
        token.DeviceLabel = request.DeviceLabel?.Trim();
        token.AppVersion = request.AppVersion?.Trim();
        token.LastSeenAt = now;
        try
        {
            await uow.SaveChangesAsync(ct);
        }
        catch (DbUpdateException ex) when (DbErrors.IsUniqueViolation(ex))
        {
            // równoległa rejestracja tego samego tokenu — wygrywa pierwsza
        }
    }

    /// <summary>Przy wylogowaniu; idempotentne. Usuwa tylko token należący do użytkownika.</summary>
    public async Task UnregisterAsync(Guid userId, string token, CancellationToken ct)
    {
        var existing = await tokens.FindAsync(token, ct);
        if (existing is null || existing.UserId != userId)
            return;
        tokens.Remove(existing);
        await uow.SaveChangesAsync(ct);
    }
}

/// <summary>Usunięcie konta z aplikacji (RODO, wymóg sklepu Google Play).</summary>
public sealed class AccountDeletionService(
    UserRepository users,
    FamilyMemberRepository members,
    FamilyService families,
    MyFaceService myFace,
    UnitOfWork uow,
    IPasswordHasher<User> hasher,
    ILogger<AccountDeletionService> logger)
{
    /// <summary>
    /// Ostatni Owner rodziny z innymi członkami → 409 <c>owner_must_transfer</c> (najpierw przekaż rolę).
    /// Rodziny, w których użytkownik jest jedynym członkiem, są usuwane razem z kontem.
    /// </summary>
    public async Task DeleteAsync(Guid userId, DeleteAccountRequest request, CancellationToken ct)
    {
        var user = await users.FindByIdAsync(userId, ct) ?? throw new NotFoundException();
        if (hasher.VerifyHashedPassword(user, user.PasswordHash, request.Password) == PasswordVerificationResult.Failed)
            throw new ValidationException("password", "Nieprawidłowe hasło.");

        // Najpierw sprawdzamy wszystkie rodziny, żeby nie usunąć części danych i zatrzymać się w połowie.
        var familiesToDelete = new List<Guid>();
        foreach (var membership in await members.ListForUserAsync(userId, ct))
        {
            var memberCount = await members.CountMembersAsync(membership.FamilyId, ct);
            if (memberCount == 1)
            {
                familiesToDelete.Add(membership.FamilyId);
                continue;
            }
            if (membership.Role == FamilyRole.Owner && await members.CountOwnersAsync(membership.FamilyId, ct) == 1)
                throw new ConflictException("owner_must_transfer",
                    $"Jesteś jedynym właścicielem rodziny „{membership.Family.Name}” — przekaż rolę Owner innemu członkowi.");
        }

        foreach (var familyId in familiesToDelete)
            await families.DeleteAsync(familyId, userId, ct);
        await myFace.DeleteAllAsync(userId, ct);

        var tracked = await users.FindByIdAsync(userId, ct) ?? throw new NotFoundException();
        users.Remove(tracked);
        await uow.SaveChangesAsync(ct);
        logger.LogInformation("Usunięto konto {UserId} (rodzin usuniętych razem z kontem: {Families})", userId, familiesToDelete.Count);
    }
}
