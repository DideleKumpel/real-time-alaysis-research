using Guardian.API.Data;
using Microsoft.EntityFrameworkCore.Storage;

namespace Guardian.API.Repositories;

/// <summary>Zatwierdzanie zmian wspólne dla wszystkich repozytoriów (jeden DbContext na żądanie).</summary>
public sealed class UnitOfWork(GuardianDbContext db)
{
    public Task SaveChangesAsync(CancellationToken ct) => db.SaveChangesAsync(ct);

    public Task<IDbContextTransaction> BeginTransactionAsync(CancellationToken ct) => db.Database.BeginTransactionAsync(ct);
}
