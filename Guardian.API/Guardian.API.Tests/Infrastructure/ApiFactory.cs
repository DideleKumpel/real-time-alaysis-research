using System.Text.Json;
using Guardian.API.Data;
using Guardian.API.Infrastructure.Email;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Infrastructure.Push;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using Npgsql;
using Respawn;

namespace Guardian.API.Tests.Infrastructure;

/// <summary>
/// Aplikacja na bazie testowej. Raz na start: migracje; przed każdym testem Respawn czyści tabele.
/// Baza: zmienna GUARDIAN_TEST_CONNECTION albo connection string z Guardian.API/appsettings.Local.json z bazą guardian_test.
/// </summary>
public sealed class ApiFactory : WebApplicationFactory<Program>, IAsyncLifetime
{
    public const string JwtSigningKey = "test-jwt-signing-key-0123456789-abcdefghijklmnopqrstuvwxyz";
    public const string StorageSigningKey = "test-storage-signing-key-0123456789-abcdefghijklmnopqrstuvwxyz";
    public const long MaxVideoBytes = 1024 * 1024;

    private readonly string _storageRoot = Path.Combine(Path.GetTempPath(), $"guardian-tests-{Guid.NewGuid():N}");
    private Respawner? _respawner;

    public string ConnectionString { get; } = ResolveConnectionString();

    /// <summary>Zamiast FCM — zapisuje wysłane powiadomienia.</summary>
    public FakePushSender Push { get; } = new();

    /// <summary>Zamiast SMTP — zapisuje e-maile (linki aktywacyjne i resetu hasła).</summary>
    public FakeEmailSender Email { get; } = new();

    /// <summary>Ustawienia e-maili hosta testowego. Domyślnie bez wymaganej aktywacji; testy aktywacji ją włączają.</summary>
    public EmailOptions EmailOptions => Services.GetRequiredService<IOptions<EmailOptions>>().Value;

    protected override void ConfigureWebHost(IWebHostBuilder builder)
    {
        builder.UseEnvironment("Testing");
        builder.UseSetting("ConnectionStrings:Guardian", ConnectionString);
        builder.UseSetting("Jwt:SigningKey", JwtSigningKey);
        builder.UseSetting("Storage:SigningKey", StorageSigningKey);
        builder.UseSetting("Storage:RootPath", _storageRoot);
        builder.UseSetting("Storage:MaxVideoBytes", MaxVideoBytes.ToString());
        builder.UseSetting("RateLimit:AuthPermitLimit", "100000"); // limit sprawdza osobny test z własnym hostem
        builder.UseSetting("Email:RequireConfirmation", "false");
        builder.UseSetting("Email:PublicBaseUrl", "http://localhost");
        builder.ConfigureTestServices(services =>
        {
            services.RemoveAll<IPushSender>();
            services.AddSingleton<IPushSender>(Push);
            services.RemoveAll<IEmailSender>();
            services.AddSingleton<IEmailSender>(Email);
        });
    }

    public async Task InitializeAsync()
    {
        var schema = new NpgsqlConnectionStringBuilder(ConnectionString).SearchPath;
        await using var connection = new NpgsqlConnection(ConnectionString);
        await connection.OpenAsync();
        if (schema is not null)
        {
            await using var create = new NpgsqlCommand($"CREATE SCHEMA IF NOT EXISTS \"{schema}\"", connection);
            await create.ExecuteNonQueryAsync();
        }

        using (var scope = Services.CreateScope())
            await scope.ServiceProvider.GetRequiredService<GuardianDbContext>().Database.MigrateAsync();

        _respawner = await Respawner.CreateAsync(connection, new RespawnerOptions
        {
            DbAdapter = DbAdapter.Postgres,
            SchemasToInclude = [schema ?? "public"],
            TablesToIgnore = ["__EFMigrationsHistory"],
        });
    }

    public async Task ResetDatabaseAsync()
    {
        Push.Clear();
        Email.Clear();
        EmailOptions.RequireConfirmation = false;
        await using var connection = new NpgsqlConnection(ConnectionString);
        await connection.OpenAsync();
        await _respawner!.ResetAsync(connection);
    }

    async Task IAsyncLifetime.DisposeAsync()
    {
        await DisposeAsync();
        if (Directory.Exists(_storageRoot))
            Directory.Delete(_storageRoot, recursive: true);
    }

    private static string ResolveConnectionString()
    {
        var fromEnv = Environment.GetEnvironmentVariable("GUARDIAN_TEST_CONNECTION");
        var connectionString = string.IsNullOrWhiteSpace(fromEnv) ? FromApiLocalSettings() : fromEnv;

        // Respawn czyści wszystkie tabele — nigdy nie pozwalamy mu działać na schemacie public bazy deweloperskiej.
        var builder = new NpgsqlConnectionStringBuilder(connectionString);
        if (builder.Database == "guardian" && builder.SearchPath is null)
            throw new InvalidOperationException("Testy nie mogą działać na bazie deweloperskiej 'guardian' (użyj guardian_test).");
        return connectionString;
    }

    private static string FromApiLocalSettings()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "Guardian.API", "appsettings.Local.json")))
            dir = dir.Parent;
        if (dir is null)
            throw new InvalidOperationException("Brak Guardian.API/appsettings.Local.json i zmiennej GUARDIAN_TEST_CONNECTION.");

        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir.FullName, "Guardian.API", "appsettings.Local.json")));
        var devConnection = json.RootElement.GetProperty("ConnectionStrings").GetProperty("Guardian").GetString();
        return new NpgsqlConnectionStringBuilder(devConnection) { Database = "guardian_test" }.ConnectionString;
    }
}

[CollectionDefinition(Name)]
public sealed class ApiCollection : ICollectionFixture<ApiFactory>
{
    public const string Name = "api";
}
