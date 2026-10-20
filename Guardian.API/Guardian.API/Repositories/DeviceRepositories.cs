using Guardian.API.Data;
using Guardian.API.Models.Entities;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Repositories;

public sealed class DeviceRepository(GuardianDbContext db)
{
    public Task<Device?> FindActiveByKeyHashAsync(string keyHash, CancellationToken ct) =>
        db.Devices.AsNoTracking().FirstOrDefaultAsync(d => d.ApiKeyHash == keyHash && d.RevokedAt == null, ct);

    public Task<Device?> FindAsync(Guid familyId, Guid deviceId, CancellationToken ct) =>
        db.Devices.FirstOrDefaultAsync(d => d.FamilyId == familyId && d.Id == deviceId, ct);

    public Task<Device?> FindWithFamilyAsync(Guid deviceId, CancellationToken ct) =>
        db.Devices.Include(d => d.Family).FirstOrDefaultAsync(d => d.Id == deviceId, ct);

    public Task<List<Device>> ListForFamilyAsync(Guid familyId, CancellationToken ct) =>
        db.Devices.AsNoTracking().Where(d => d.FamilyId == familyId).OrderBy(d => d.CreatedAt).ToListAsync(ct);

    /// <summary>Czy w którejś rodzinie użytkownika działa stacja (heartbeat po <paramref name="since"/>).</summary>
    public Task<bool> AnyOnlineForUserAsync(Guid userId, DateTime since, CancellationToken ct) =>
        db.Devices.AnyAsync(d => d.RevokedAt == null && d.LastSeenAt >= since
            && db.FamilyMembers.Any(m => m.FamilyId == d.FamilyId && m.UserId == userId), ct);

    public void Add(Device device) => db.Devices.Add(device);
}

public sealed class CameraRepository(GuardianDbContext db)
{
    public Task<List<Camera>> ListForDeviceAsync(Guid deviceId, CancellationToken ct) =>
        db.Cameras.Where(c => c.DeviceId == deviceId).OrderBy(c => c.LocalId).ToListAsync(ct);

    public Task<Camera?> FindByLocalIdAsync(Guid deviceId, string localId, CancellationToken ct) =>
        db.Cameras.FirstOrDefaultAsync(c => c.DeviceId == deviceId && c.LocalId == localId, ct);

    public void Add(Camera camera) => db.Cameras.Add(camera);
}
