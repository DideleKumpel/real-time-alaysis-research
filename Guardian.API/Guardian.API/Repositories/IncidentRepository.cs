using Guardian.API.Data;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Repositories;

public sealed class IncidentRepository(GuardianDbContext db)
{
    public Task<Incident?> FindAsync(Guid id, CancellationToken ct) =>
        db.Incidents
            .Include(i => i.VideoFile)
            .Include(i => i.ThumbnailFile)
            .FirstOrDefaultAsync(i => i.Id == id, ct);

    public Task<Incident?> FindWithDetailsAsync(Guid id, CancellationToken ct) =>
        db.Incidents
            .Include(i => i.Device)
            .Include(i => i.Camera)
            .Include(i => i.VideoFile)
            .Include(i => i.ThumbnailFile)
            .Include(i => i.ReviewedBy)
            .Include(i => i.RecognizedIdentities).ThenInclude(r => r.Identity)
            .Include(i => i.Reads).ThenInclude(r => r.User)
            .AsSplitQuery()
            .FirstOrDefaultAsync(i => i.Id == id, ct);

    /// <summary>
    /// Stronicowanie kursorem: <paramref name="before"/> to id ostatniego elementu poprzedniej strony
    /// (UUID v7 rośnie w czasie, więc sortowanie po id = sortowanie po czasie utworzenia).
    /// </summary>
    public Task<List<Incident>> ListAsync(Guid userId, IReadOnlyCollection<Guid> familyIds, IncidentStatus? status,
        bool unreadOnly, Guid? before, int take, CancellationToken ct)
    {
        var query = db.Incidents.AsNoTracking()
            .Include(i => i.Device)
            .Include(i => i.Camera)
            .Include(i => i.VideoFile)
            .Include(i => i.ThumbnailFile)
            .Include(i => i.Reads.Where(r => r.UserId == userId))
            .Where(i => familyIds.Contains(i.FamilyId));
        if (status is not null)
            query = query.Where(i => i.Status == status);
        if (unreadOnly)
            query = UnreadBy(query, userId);
        if (before is not null)
            query = query.Where(i => i.Id.CompareTo(before.Value) < 0);
        return query.OrderByDescending(i => i.Id).Take(take).ToListAsync(ct);
    }

    /// <summary>
    /// Nieprzeczytane przez użytkownika: bez wpisu w <c>incident_reads</c> i zapisane w API po jego dołączeniu do rodziny
    /// (starsza historia rodziny nie jest dla nowego członka „nowa”). Liczy się czas zapisu w API, nie nagrania —
    /// zdarzenie wysłane przez stację z opóźnieniem (offline) nadal jest nowe.
    /// </summary>
    private IQueryable<Incident> UnreadBy(IQueryable<Incident> query, Guid userId) =>
        query.Where(i => !i.Reads.Any(r => r.UserId == userId)
            && db.FamilyMembers.Any(m => m.FamilyId == i.FamilyId && m.UserId == userId && m.JoinedAt <= i.CreatedAt));

    public Task<List<FamilyUnreadDto>> CountUnreadAsync(Guid userId, IReadOnlyCollection<Guid> familyIds, CancellationToken ct) =>
        UnreadBy(db.Incidents.Where(i => familyIds.Contains(i.FamilyId)), userId)
            .GroupBy(i => i.FamilyId)
            .Select(g => new FamilyUnreadDto(g.Key, g.Count()))
            .ToListAsync(ct);

    public Task<List<Guid>> ListUnreadIdsAsync(Guid userId, IReadOnlyCollection<Guid> familyIds, CancellationToken ct) =>
        UnreadBy(db.Incidents.Where(i => familyIds.Contains(i.FamilyId)), userId).Select(i => i.Id).ToListAsync(ct);

    public Task<bool> IsReadAsync(Guid incidentId, Guid userId, CancellationToken ct) =>
        db.IncidentReads.AnyAsync(r => r.IncidentId == incidentId && r.UserId == userId, ct);

    public void AddReads(IEnumerable<IncidentRead> reads) => db.IncidentReads.AddRange(reads);

    public void Add(Incident incident) => db.Incidents.Add(incident);

    public void Remove(Incident incident) => db.Incidents.Remove(incident);
}
