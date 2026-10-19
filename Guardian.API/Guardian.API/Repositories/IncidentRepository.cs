using Guardian.API.Data;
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
            .AsSplitQuery()
            .FirstOrDefaultAsync(i => i.Id == id, ct);

    /// <summary>
    /// Stronicowanie kursorem: <paramref name="before"/> to id ostatniego elementu poprzedniej strony
    /// (UUID v7 rośnie w czasie, więc sortowanie po id = sortowanie po czasie utworzenia).
    /// </summary>
    public Task<List<Incident>> ListAsync(IReadOnlyCollection<Guid> familyIds, IncidentStatus? status, Guid? before,
        int take, CancellationToken ct)
    {
        var query = db.Incidents.AsNoTracking()
            .Include(i => i.Device)
            .Include(i => i.Camera)
            .Include(i => i.VideoFile)
            .Include(i => i.ThumbnailFile)
            .Where(i => familyIds.Contains(i.FamilyId));
        if (status is not null)
            query = query.Where(i => i.Status == status);
        if (before is not null)
            query = query.Where(i => i.Id.CompareTo(before.Value) < 0);
        return query.OrderByDescending(i => i.Id).Take(take).ToListAsync(ct);
    }

    public void Add(Incident incident) => db.Incidents.Add(incident);

    public void Remove(Incident incident) => db.Incidents.Remove(incident);
}
