using Guardian.API.Data;
using Guardian.API.Models.Entities;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Repositories;

public sealed class PushTokenRepository(GuardianDbContext db)
{
    public Task<PushToken?> FindAsync(string token, CancellationToken ct) =>
        db.PushTokens.FirstOrDefaultAsync(t => t.Token == token, ct);

    public void Add(PushToken token) => db.PushTokens.Add(token);

    public void Remove(PushToken token) => db.PushTokens.Remove(token);
}
