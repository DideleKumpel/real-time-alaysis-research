using System.Security.Cryptography;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.Storage;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Guardian.API.Repositories;

namespace Guardian.API.Services;

/// <summary>Centralny punkt uprawnień w rodzinie — używany przez wszystkie serwisy operujące na danych rodziny.</summary>
public sealed class FamilyAccessService(FamilyMemberRepository members, FamilyRepository families)
{
    /// <summary>Brak członkostwa → 404 (nie zdradzamy, że rodzina istnieje); za niska rola → 403 <c>insufficient_role</c>.</summary>
    public async Task<FamilyMember> RequireMemberAsync(Guid familyId, Guid userId, FamilyRole minRole = FamilyRole.Member,
        CancellationToken ct = default)
    {
        var member = await members.FindAsync(familyId, userId, ct) ?? throw new NotFoundException();
        if (!member.Role.IsAtLeast(minRole))
            throw new ForbiddenException();
        return member;
    }

    /// <summary>Wymusza pobranie nowej migawki twarzy przez stacje rodziny.</summary>
    public Task BumpFaceDataVersionAsync(Guid familyId, CancellationToken ct) =>
        families.BumpFaceDataVersionAsync(familyId, ct);

    /// <summary>Profil rodzinny zmienia jedną rodzinę; profil użytkownika — wszystkie jego rodziny.</summary>
    public Task BumpForIdentityAsync(FaceIdentity identity, CancellationToken ct) =>
        identity.FamilyId is { } familyId
            ? families.BumpFaceDataVersionAsync(familyId, ct)
            : families.BumpFaceDataVersionForUserAsync(identity.UserId!.Value, ct);
}

public sealed class FamilyService(
    FamilyAccessService access,
    FamilyRepository families,
    FamilyMemberRepository members,
    StoredFileRepository storedFiles,
    UnitOfWork uow,
    IFileStorage storage,
    ILogger<FamilyService> logger)
{
    public async Task<FamilyDto> CreateAsync(Guid userId, FamilyNameRequest request, CancellationToken ct)
    {
        var family = new Family { Name = Guard.Name(request.Name, "name") };
        families.Add(family);
        members.Add(new FamilyMember { FamilyId = family.Id, UserId = userId, Role = FamilyRole.Owner });
        await uow.SaveChangesAsync(ct);
        return new FamilyDto(family.Id, family.Name, FamilyRole.Owner);
    }

    public async Task<IReadOnlyList<FamilyDto>> GetMineAsync(Guid userId, CancellationToken ct)
    {
        var memberships = await members.ListForUserAsync(userId, ct);
        return memberships.Select(m => new FamilyDto(m.FamilyId, m.Family.Name, m.Role)).ToList();
    }

    public async Task<FamilyDetailsDto> GetAsync(Guid familyId, Guid userId, CancellationToken ct)
    {
        var member = await access.RequireMemberAsync(familyId, userId, ct: ct);
        var family = await families.FindAsync(familyId, ct) ?? throw new NotFoundException();
        return new FamilyDetailsDto(family.Id, family.Name, member.Role,
            await families.CountMembersAsync(familyId, ct),
            await families.CountActiveDevicesAsync(familyId, ct),
            family.FaceDataVersion, family.CreatedAt);
    }

    public async Task<FamilyDto> RenameAsync(Guid familyId, Guid userId, FamilyNameRequest request, CancellationToken ct)
    {
        var member = await access.RequireMemberAsync(familyId, userId, FamilyRole.Admin, ct);
        var family = await families.FindAsync(familyId, ct) ?? throw new NotFoundException();
        family.Name = Guard.Name(request.Name, "name");
        await uow.SaveChangesAsync(ct);
        return new FamilyDto(family.Id, family.Name, member.Role);
    }

    /// <summary>Usuwa rodzinę (kaskadowo członków, stacje, incydenty, profile rodzinne) oraz jej pliki z magazynu.</summary>
    public async Task DeleteAsync(Guid familyId, Guid userId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, userId, FamilyRole.Owner, ct);
        var family = await families.FindAsync(familyId, ct) ?? throw new NotFoundException();
        var files = await families.ListOwnedFilesAsync(familyId, ct);

        await using (var transaction = await uow.BeginTransactionAsync(ct))
        {
            // Dwa zapisy: najpierw rodzina (baza kasuje zdjęcia), dopiero potem rekordy plików (FK Restrict ze zdjęć).
            families.Remove(family);
            await uow.SaveChangesAsync(ct);
            storedFiles.RemoveRange(files);
            await uow.SaveChangesAsync(ct);
            await transaction.CommitAsync(ct);
        }

        await FileCleanup.DeleteAsync(storage, files, logger);
    }
}

public sealed class MemberService(
    FamilyAccessService access,
    FamilyMemberRepository members,
    UserService userService,
    AccountEmailService accountEmails,
    UnitOfWork uow)
{
    public static MemberDto ToDto(FamilyMember m) => new(
        m.UserId, m.User.Email, m.User.FirstName, m.User.LastName, m.Role, m.JoinedAt, m.NotificationsEnabled,
        m.User.FaceIdentity is not null, m.User.EmailConfirmedAt is not null);

    public async Task<IReadOnlyList<MemberDto>> ListAsync(Guid familyId, Guid userId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, userId, ct: ct);
        var list = await members.ListForFamilyAsync(familyId, ct);
        return list.Select(ToDto).ToList();
    }

    /// <summary>Administrator zakłada konto domownikowi. Istniejący e-mail → 409, wtedy należy użyć zaproszenia.</summary>
    public async Task<MemberDto> CreateAsync(Guid familyId, Guid actorId, CreateMemberRequest request, CancellationToken ct)
    {
        var actor = await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        if (request.Role == FamilyRole.Owner && actor.Role != FamilyRole.Owner)
            throw new ForbiddenException();

        var user = await userService.CreateAccountAsync(request.Email, request.Password, request.FirstName, request.LastName, ct);
        var member = new FamilyMember { FamilyId = familyId, UserId = user.Id, Role = request.Role, User = user };
        members.Add(member);
        // Konto zakłada administrator — domownik i tak potwierdza swój adres linkiem (literówka w adresie = brak dostępu).
        var activation = accountEmails.RequireConfirmation
            ? await accountEmails.PrepareAsync(user, AccountTokenPurpose.EmailConfirmation, ct)
            : null;
        await userService.SaveNewAccountAsync(ct);
        if (activation is not null)
            await accountEmails.SendAsync(activation, ct);
        await access.BumpFaceDataVersionAsync(familyId, ct);
        return ToDto(member);
    }

    public async Task<MemberDto> UpdateRoleAsync(Guid familyId, Guid actorId, Guid targetUserId, UpdateMemberRoleRequest request,
        CancellationToken ct)
    {
        var actor = await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var target = await members.FindWithUserAsync(familyId, targetUserId, ct) ?? throw new NotFoundException();
        var newRole = request.Role!.Value;

        // Nadać lub odebrać rolę Owner (oraz zmienić Ownera) może tylko Owner.
        if ((target.Role == FamilyRole.Owner || newRole == FamilyRole.Owner) && actor.Role != FamilyRole.Owner)
            throw new ForbiddenException();
        if (target.Role == FamilyRole.Owner && newRole != FamilyRole.Owner)
            await EnsureNotLastOwnerAsync(familyId, ct);

        target.Role = newRole;
        await uow.SaveChangesAsync(ct);
        return ToDto(target);
    }

    public async Task<MemberDto> UpdateMyMembershipAsync(Guid familyId, Guid userId, UpdateMyMembershipRequest request,
        CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, userId, ct: ct);
        var member = await members.FindWithUserAsync(familyId, userId, ct) ?? throw new NotFoundException();
        member.NotificationsEnabled = request.NotificationsEnabled!.Value;
        await uow.SaveChangesAsync(ct);
        return ToDto(member);
    }

    public async Task RemoveAsync(Guid familyId, Guid actorId, Guid targetUserId, CancellationToken ct)
    {
        if (actorId == targetUserId)
        {
            await LeaveAsync(familyId, actorId, ct);
            return;
        }

        var actor = await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var target = await members.FindAsync(familyId, targetUserId, ct) ?? throw new NotFoundException();
        if (target.Role == FamilyRole.Owner)
        {
            if (actor.Role != FamilyRole.Owner)
                throw new ForbiddenException();
            await EnsureNotLastOwnerAsync(familyId, ct);
        }

        members.Remove(target);
        await uow.SaveChangesAsync(ct);
        await access.BumpFaceDataVersionAsync(familyId, ct);
    }

    public async Task LeaveAsync(Guid familyId, Guid userId, CancellationToken ct)
    {
        var member = await access.RequireMemberAsync(familyId, userId, ct: ct);
        if (member.Role == FamilyRole.Owner)
            await EnsureNotLastOwnerAsync(familyId, ct);

        members.Remove(member);
        await uow.SaveChangesAsync(ct);
        await access.BumpFaceDataVersionAsync(familyId, ct);
    }

    private async Task EnsureNotLastOwnerAsync(Guid familyId, CancellationToken ct)
    {
        if (await members.CountOwnersAsync(familyId, ct) <= 1)
            throw new ConflictException("last_owner", "W rodzinie musi zostać co najmniej jeden właściciel (Owner).");
    }
}

public sealed class InvitationService(
    FamilyAccessService access,
    InvitationRepository invitations,
    FamilyMemberRepository members,
    UserRepository users,
    UnitOfWork uow,
    TimeProvider time)
{
    /// <summary>Alfabet bez znaków mylących (0/O, 1/I).</summary>
    private const string CodeAlphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    private const int CodeLength = 8;
    private const int DefaultExpiresInDays = 7;

    private static InvitationDto ToDto(FamilyInvitation i) => new(i.Id, i.Code, i.Role, i.Email, i.ExpiresAt, i.CreatedAt);

    public async Task<InvitationDto> CreateAsync(Guid familyId, Guid actorId, CreateInvitationRequest request, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        if (request.Role == FamilyRole.Owner)
            throw new ValidationException("role", "Zaproszenie nie może nadawać roli Owner.");

        var invitation = new FamilyInvitation
        {
            FamilyId = familyId,
            Code = await GenerateUniqueCodeAsync(ct),
            Email = request.Email is null ? null : Guard.NormalizeEmail(request.Email),
            Role = request.Role!.Value,
            InvitedById = actorId,
            ExpiresAt = time.GetUtcNow().UtcDateTime.AddDays(request.ExpiresInDays ?? DefaultExpiresInDays),
        };
        invitations.Add(invitation);
        await uow.SaveChangesAsync(ct);
        return ToDto(invitation);
    }

    public async Task<IReadOnlyList<InvitationDto>> ListActiveAsync(Guid familyId, Guid actorId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var list = await invitations.ListActiveAsync(familyId, time.GetUtcNow().UtcDateTime, ct);
        return list.Select(ToDto).ToList();
    }

    public async Task RevokeAsync(Guid familyId, Guid actorId, Guid invitationId, CancellationToken ct)
    {
        await access.RequireMemberAsync(familyId, actorId, FamilyRole.Admin, ct);
        var invitation = await invitations.FindAsync(familyId, invitationId, ct) ?? throw new NotFoundException();
        invitations.Remove(invitation);
        await uow.SaveChangesAsync(ct);
    }

    /// <summary>Kod jest jednorazowy. Zaproszenie na inny e-mail traktujemy jak nieznane (404).</summary>
    public async Task<FamilyDto> JoinAsync(Guid userId, JoinFamilyRequest request, CancellationToken ct)
    {
        var invitation = await invitations.FindByCodeAsync(request.Code.Trim().ToUpperInvariant(), ct)
            ?? throw new NotFoundException("Nieznany kod zaproszenia.");
        var user = await users.FindByIdAsync(userId, ct) ?? throw new NotFoundException();
        if (invitation.Email is not null && invitation.Email != user.Email)
            throw new NotFoundException("Nieznany kod zaproszenia.");

        var now = time.GetUtcNow().UtcDateTime;
        if (invitation.AcceptedAt is not null || invitation.ExpiresAt <= now)
            throw new GoneException("invitation_expired", "Zaproszenie wygasło lub zostało już użyte.");
        if (await members.IsMemberAsync(invitation.FamilyId, userId, ct))
            throw new ConflictException("already_member", "Jesteś już członkiem tej rodziny.");

        members.Add(new FamilyMember { FamilyId = invitation.FamilyId, UserId = userId, Role = invitation.Role });
        invitation.AcceptedAt = now;
        invitation.AcceptedById = userId;
        await uow.SaveChangesAsync(ct);
        await access.BumpFaceDataVersionAsync(invitation.FamilyId, ct);
        return new FamilyDto(invitation.FamilyId, invitation.Family.Name, invitation.Role);
    }

    private async Task<string> GenerateUniqueCodeAsync(CancellationToken ct)
    {
        while (true)
        {
            var code = RandomNumberGenerator.GetString(CodeAlphabet, CodeLength);
            if (!await invitations.CodeExistsAsync(code, ct))
                return code;
        }
    }
}

/// <summary>Usuwanie plików z magazynu po zatwierdzeniu transakcji — błąd dysku nie cofa zmian w bazie.</summary>
public static class FileCleanup
{
    public static async Task DeleteAsync(IFileStorage storage, IEnumerable<StoredFile> files, ILogger logger)
    {
        foreach (var file in files)
        {
            try
            {
                await storage.DeleteAsync(file, CancellationToken.None);
            }
            catch (Exception ex)
            {
                logger.LogWarning(ex, "Nie udało się usunąć pliku {ObjectKey}", file.ObjectKey);
            }
        }
    }
}
