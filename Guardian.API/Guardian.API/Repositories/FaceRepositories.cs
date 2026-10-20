using Guardian.API.Data;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Repositories;

public sealed class FaceIdentityRepository(GuardianDbContext db)
{
    /// <summary>
    /// Zasięg twarzy rodziny: profile rodzinne (osoby bez konta) oraz profile użytkowników, którzy są jej członkami.
    /// </summary>
    public IQueryable<FaceIdentity> InScope(Guid familyId) =>
        db.FaceIdentities.Where(i => i.FamilyId == familyId
            || (i.UserId != null && db.FamilyMembers.Any(m => m.FamilyId == familyId && m.UserId == i.UserId)));

    public Task<FaceIdentity?> FindInScopeAsync(Guid familyId, Guid identityId, CancellationToken ct) =>
        InScope(familyId).FirstOrDefaultAsync(i => i.Id == identityId, ct);

    public Task<FaceIdentity?> FindByUserIdAsync(Guid userId, CancellationToken ct) =>
        db.FaceIdentities.FirstOrDefaultAsync(i => i.UserId == userId, ct);

    public Task<List<FaceIdentitySummary>> ListInScopeAsync(Guid familyId, CancellationToken ct) =>
        Summaries(InScope(familyId).OrderBy(i => i.CreatedAt)).ToListAsync(ct);

    public Task<FaceIdentitySummary?> FindSummaryAsync(Guid identityId, CancellationToken ct) =>
        Summaries(db.FaceIdentities.Where(i => i.Id == identityId)).FirstOrDefaultAsync(ct);

    private static IQueryable<FaceIdentitySummary> Summaries(IQueryable<FaceIdentity> query) =>
        query.AsNoTracking().Select(i => new FaceIdentitySummary(
            i,
            i.Samples.Count,
            i.Samples.Count(s => s.Status == FaceSampleStatus.Accepted),
            i.Samples.Count(s => s.Status == FaceSampleStatus.Pending)));

    public Task<List<Guid>> FilterInScopeAsync(Guid familyId, IReadOnlyCollection<Guid> identityIds, CancellationToken ct) =>
        InScope(familyId).Where(i => identityIds.Contains(i.Id)).Select(i => i.Id).ToListAsync(ct);

    /// <summary>Migawka dla stacji: zdjęcia bez odrzuconych, embeddingi tylko wskazanego modelu.</summary>
    public Task<List<FaceIdentity>> GetSnapshotAsync(Guid familyId, string model, CancellationToken ct) =>
        InScope(familyId).AsNoTracking().AsSplitQuery()
            .Include(i => i.Samples.Where(s => s.Status != FaceSampleStatus.Rejected).OrderBy(s => s.CreatedAt))
                .ThenInclude(s => s.Embeddings.Where(e => e.Model == model))
            .OrderBy(i => i.CreatedAt)
            .ToListAsync(ct);

    public void Add(FaceIdentity identity) => db.FaceIdentities.Add(identity);

    public void Remove(FaceIdentity identity) => db.FaceIdentities.Remove(identity);
}

public sealed record FaceIdentitySummary(FaceIdentity Identity, int SamplesCount, int AcceptedCount, int PendingCount);

public sealed class FaceSampleRepository(GuardianDbContext db)
{
    public Task<FaceSample?> FindAsync(Guid sampleId, CancellationToken ct) =>
        db.FaceSamples.Include(s => s.Identity).FirstOrDefaultAsync(s => s.Id == sampleId, ct);

    public Task<FaceSample?> FindInScopeAsync(Guid familyId, Guid sampleId, CancellationToken ct) =>
        db.FaceSamples
            .Include(s => s.File)
            .Include(s => s.Identity)
            .Where(s => s.Id == sampleId && (s.Identity.FamilyId == familyId
                || (s.Identity.UserId != null && db.FamilyMembers.Any(m => m.FamilyId == familyId && m.UserId == s.Identity.UserId))))
            .FirstOrDefaultAsync(ct);

    public Task<List<FaceSample>> ListForIdentityAsync(Guid identityId, CancellationToken ct) =>
        db.FaceSamples.AsNoTracking().Where(s => s.IdentityId == identityId).OrderBy(s => s.CreatedAt).ToListAsync(ct);

    public Task<int> CountByStatusAsync(Guid identityId, FaceSampleStatus status, CancellationToken ct) =>
        db.FaceSamples.CountAsync(s => s.IdentityId == identityId && s.Status == status, ct);

    /// <summary>Zdjęcia liczone do limitu: oczekujące i przyjęte (odrzucone nie blokują nowych).</summary>
    public Task<int> CountActiveAsync(Guid identityId, CancellationToken ct) =>
        db.FaceSamples.CountAsync(s => s.IdentityId == identityId && s.Status != FaceSampleStatus.Rejected, ct);

    public Task LoadFileAsync(FaceSample sample, CancellationToken ct) =>
        db.Entry(sample).Reference(s => s.File).LoadAsync(ct);

    public Task<List<StoredFile>> ListFilesForIdentityAsync(Guid identityId, CancellationToken ct) =>
        db.FaceSamples.Where(s => s.IdentityId == identityId).Select(s => s.File).ToListAsync(ct);

    public void Add(FaceSample sample) => db.FaceSamples.Add(sample);

    public void Remove(FaceSample sample) => db.FaceSamples.Remove(sample);
}

public sealed class FaceEmbeddingRepository(GuardianDbContext db)
{
    public Task<List<FaceEmbedding>> ListAsync(Guid sampleId, string model, CancellationToken ct) =>
        db.FaceEmbeddings.Where(e => e.SampleId == sampleId && e.Model == model).ToListAsync(ct);

    public void Add(FaceEmbedding embedding) => db.FaceEmbeddings.Add(embedding);
}

public sealed class StoredFileRepository(GuardianDbContext db)
{
    public Task<StoredFile?> FindUploadedAsync(Guid fileId, CancellationToken ct) =>
        db.StoredFiles.AsNoTracking().FirstOrDefaultAsync(f => f.Id == fileId && f.UploadedAt != null, ct);

    public void Add(StoredFile file) => db.StoredFiles.Add(file);

    public void Remove(StoredFile file) => db.StoredFiles.Remove(file);

    public void RemoveRange(IEnumerable<StoredFile> files) => db.StoredFiles.RemoveRange(files);
}
