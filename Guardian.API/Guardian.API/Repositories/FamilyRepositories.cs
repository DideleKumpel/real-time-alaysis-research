using Guardian.API.Data;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Repositories;

public sealed class FamilyRepository(GuardianDbContext db)
{
    public Task<Family?> FindAsync(Guid id, CancellationToken ct) =>
        db.Families.FirstOrDefaultAsync(f => f.Id == id, ct);

    public void Add(Family family) => db.Families.Add(family);

    public void Remove(Family family) => db.Families.Remove(family);

    public Task<int> CountMembersAsync(Guid familyId, CancellationToken ct) =>
        db.FamilyMembers.CountAsync(m => m.FamilyId == familyId, ct);

    public Task<int> CountActiveDevicesAsync(Guid familyId, CancellationToken ct) =>
        db.Devices.CountAsync(d => d.FamilyId == familyId && d.RevokedAt == null, ct);

    public Task<int> GetFaceDataVersionAsync(Guid familyId, CancellationToken ct) =>
        db.Families.Where(f => f.Id == familyId).Select(f => f.FaceDataVersion).FirstAsync(ct);

    /// <summary>Atomowe zwiększenie wersji — bez wyścigu między równoległymi zmianami.</summary>
    public Task<int> BumpFaceDataVersionAsync(Guid familyId, CancellationToken ct) =>
        db.Families.Where(f => f.Id == familyId)
            .ExecuteUpdateAsync(s => s.SetProperty(f => f.FaceDataVersion, f => f.FaceDataVersion + 1), ct);

    /// <summary>Profil użytkownika jest rozpoznawany we wszystkich jego rodzinach.</summary>
    public Task<int> BumpFaceDataVersionForUserAsync(Guid userId, CancellationToken ct) =>
        db.Families.Where(f => f.Members.Any(m => m.UserId == userId))
            .ExecuteUpdateAsync(s => s.SetProperty(f => f.FaceDataVersion, f => f.FaceDataVersion + 1), ct);

    /// <summary>Pliki usuwane razem z rodziną: nagrania i miniatury incydentów oraz zdjęcia profili rodzinnych.</summary>
    public async Task<List<StoredFile>> ListOwnedFilesAsync(Guid familyId, CancellationToken ct)
    {
        var incidents = db.Incidents.Where(i => i.FamilyId == familyId);
        var samples = db.FaceSamples.Where(s => s.Identity.FamilyId == familyId);
        return await db.StoredFiles
            .Where(f => incidents.Any(i => i.VideoFileId == f.Id || i.ThumbnailFileId == f.Id)
                || samples.Any(s => s.FileId == f.Id))
            .ToListAsync(ct);
    }
}

public sealed class FamilyMemberRepository(GuardianDbContext db)
{
    public Task<FamilyMember?> FindAsync(Guid familyId, Guid userId, CancellationToken ct) =>
        db.FamilyMembers.FirstOrDefaultAsync(m => m.FamilyId == familyId && m.UserId == userId, ct);

    public Task<FamilyMember?> FindWithUserAsync(Guid familyId, Guid userId, CancellationToken ct) =>
        db.FamilyMembers
            .Include(m => m.User).ThenInclude(u => u.FaceIdentity)
            .FirstOrDefaultAsync(m => m.FamilyId == familyId && m.UserId == userId, ct);

    public Task<List<FamilyMember>> ListForFamilyAsync(Guid familyId, CancellationToken ct) =>
        db.FamilyMembers.AsNoTracking()
            .Include(m => m.User).ThenInclude(u => u.FaceIdentity)
            .Where(m => m.FamilyId == familyId)
            .OrderBy(m => m.JoinedAt)
            .ToListAsync(ct);

    public Task<List<FamilyMember>> ListForUserAsync(Guid userId, CancellationToken ct) =>
        db.FamilyMembers.AsNoTracking()
            .Include(m => m.Family)
            .Where(m => m.UserId == userId)
            .OrderBy(m => m.JoinedAt)
            .ToListAsync(ct);

    public Task<List<Guid>> ListFamilyIdsForUserAsync(Guid userId, CancellationToken ct) =>
        db.FamilyMembers.Where(m => m.UserId == userId).Select(m => m.FamilyId).ToListAsync(ct);

    public Task<bool> IsMemberAsync(Guid familyId, Guid userId, CancellationToken ct) =>
        db.FamilyMembers.AnyAsync(m => m.FamilyId == familyId && m.UserId == userId, ct);

    public Task<int> CountMembersAsync(Guid familyId, CancellationToken ct) =>
        db.FamilyMembers.CountAsync(m => m.FamilyId == familyId, ct);

    public Task<int> CountOwnersAsync(Guid familyId, CancellationToken ct) =>
        db.FamilyMembers.CountAsync(m => m.FamilyId == familyId && m.Role == FamilyRole.Owner, ct);

    public void Add(FamilyMember member) => db.FamilyMembers.Add(member);

    public void Remove(FamilyMember member) => db.FamilyMembers.Remove(member);
}

public sealed class InvitationRepository(GuardianDbContext db)
{
    public Task<bool> CodeExistsAsync(string code, CancellationToken ct) =>
        db.FamilyInvitations.AnyAsync(i => i.Code == code, ct);

    public Task<FamilyInvitation?> FindByCodeAsync(string code, CancellationToken ct) =>
        db.FamilyInvitations.Include(i => i.Family).FirstOrDefaultAsync(i => i.Code == code, ct);

    public Task<FamilyInvitation?> FindAsync(Guid familyId, Guid invitationId, CancellationToken ct) =>
        db.FamilyInvitations.FirstOrDefaultAsync(i => i.FamilyId == familyId && i.Id == invitationId, ct);

    public Task<List<FamilyInvitation>> ListActiveAsync(Guid familyId, DateTime now, CancellationToken ct) =>
        db.FamilyInvitations.AsNoTracking()
            .Where(i => i.FamilyId == familyId && i.AcceptedAt == null && i.ExpiresAt > now)
            .OrderByDescending(i => i.CreatedAt)
            .ToListAsync(ct);

    public void Add(FamilyInvitation invitation) => db.FamilyInvitations.Add(invitation);

    public void Remove(FamilyInvitation invitation) => db.FamilyInvitations.Remove(invitation);
}
