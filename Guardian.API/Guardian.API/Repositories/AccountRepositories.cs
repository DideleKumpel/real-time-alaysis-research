using Guardian.API.Data;
using Guardian.API.Models.Entities;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Repositories;

public sealed class UserRepository(GuardianDbContext db)
{
    public Task<User?> FindByIdAsync(Guid id, CancellationToken ct) =>
        db.Users.FirstOrDefaultAsync(u => u.Id == id, ct);

    public Task<User?> FindByEmailAsync(string normalizedEmail, CancellationToken ct) =>
        db.Users.FirstOrDefaultAsync(u => u.Email == normalizedEmail, ct);

    public Task<bool> EmailExistsAsync(string normalizedEmail, CancellationToken ct) =>
        db.Users.AnyAsync(u => u.Email == normalizedEmail, ct);

    public Task<User?> FindWithFamiliesAsync(Guid id, CancellationToken ct) =>
        db.Users.AsNoTracking()
            .Include(u => u.Memberships).ThenInclude(m => m.Family)
            .FirstOrDefaultAsync(u => u.Id == id, ct);

    public void Add(User user) => db.Users.Add(user);

    public void Remove(User user) => db.Users.Remove(user);
}

public sealed class AccountTokenRepository(GuardianDbContext db)
{
    public Task<AccountToken?> FindByHashAsync(string tokenHash, AccountTokenPurpose purpose, CancellationToken ct) =>
        db.AccountTokens.Include(t => t.User).FirstOrDefaultAsync(t => t.TokenHash == tokenHash && t.Purpose == purpose, ct);

    public void Add(AccountToken token) => db.AccountTokens.Add(token);

    /// <summary>Nowy link unieważnia poprzednie niewykorzystane linki tego samego rodzaju.</summary>
    public Task<int> InvalidateUnusedAsync(Guid userId, AccountTokenPurpose purpose, DateTime now, CancellationToken ct) =>
        db.AccountTokens
            .Where(t => t.UserId == userId && t.Purpose == purpose && t.UsedAt == null)
            .ExecuteUpdateAsync(s => s.SetProperty(t => t.UsedAt, now), ct);
}

public sealed class RefreshTokenRepository(GuardianDbContext db)
{
    public Task<RefreshToken?> FindByHashAsync(string tokenHash, CancellationToken ct) =>
        db.RefreshTokens.Include(t => t.User).FirstOrDefaultAsync(t => t.TokenHash == tokenHash, ct);

    public void Add(RefreshToken token) => db.RefreshTokens.Add(token);

    public Task<int> RevokeAllForUserAsync(Guid userId, DateTime now, CancellationToken ct) =>
        db.RefreshTokens
            .Where(t => t.UserId == userId && t.RevokedAt == null)
            .ExecuteUpdateAsync(s => s.SetProperty(t => t.RevokedAt, now), ct);
}
