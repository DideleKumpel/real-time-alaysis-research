using Microsoft.EntityFrameworkCore;
using Npgsql;

namespace Guardian.API.Repositories;

public static class DbErrors
{
    /// <summary>Naruszenie unikalnego indeksu — np. dwa równoległe żądania z tym samym e-mailem lub id.</summary>
    public static bool IsUniqueViolation(DbUpdateException ex) =>
        ex.InnerException is PostgresException { SqlState: PostgresErrorCodes.UniqueViolation };
}
