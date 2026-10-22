using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Data;

public class GuardianDbContext(DbContextOptions<GuardianDbContext> options) : DbContext(options)
{
    public DbSet<User> Users => Set<User>();
    public DbSet<RefreshToken> RefreshTokens => Set<RefreshToken>();
    public DbSet<AccountToken> AccountTokens => Set<AccountToken>();
    public DbSet<PushToken> PushTokens => Set<PushToken>();
    public DbSet<Family> Families => Set<Family>();
    public DbSet<FamilyMember> FamilyMembers => Set<FamilyMember>();
    public DbSet<FamilyInvitation> FamilyInvitations => Set<FamilyInvitation>();
    public DbSet<Device> Devices => Set<Device>();
    public DbSet<Camera> Cameras => Set<Camera>();
    public DbSet<FaceIdentity> FaceIdentities => Set<FaceIdentity>();
    public DbSet<FaceSample> FaceSamples => Set<FaceSample>();
    public DbSet<FaceEmbedding> FaceEmbeddings => Set<FaceEmbedding>();
    public DbSet<Incident> Incidents => Set<Incident>();
    public DbSet<IncidentIdentity> IncidentIdentities => Set<IncidentIdentity>();
    public DbSet<IncidentRead> IncidentReads => Set<IncidentRead>();
    public DbSet<StoredFile> StoredFiles => Set<StoredFile>();
    public DbSet<AuditLog> AuditLogs => Set<AuditLog>();

    protected override void ConfigureConventions(ModelConfigurationBuilder configurationBuilder)
    {
        // Enumy zapisywane jako tekst — czytelne w pgAdmin i odporne na zmianę kolejności wartości.
        configurationBuilder.Properties<FamilyRole>().HaveConversion<string>().HaveMaxLength(32);
        configurationBuilder.Properties<AccountTokenPurpose>().HaveConversion<string>().HaveMaxLength(32);
        configurationBuilder.Properties<IncidentReason>().HaveConversion<string>().HaveMaxLength(32);
        configurationBuilder.Properties<IncidentStatus>().HaveConversion<string>().HaveMaxLength(32);
        configurationBuilder.Properties<FaceSampleStatus>().HaveConversion<string>().HaveMaxLength(32);
        configurationBuilder.Properties<FaceSampleSource>().HaveConversion<string>().HaveMaxLength(32);
        configurationBuilder.Properties<StorageProvider>().HaveConversion<string>().HaveMaxLength(32);
        configurationBuilder.Properties<PushPlatform>().HaveConversion<string>().HaveMaxLength(32);
    }

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        modelBuilder.ApplyConfigurationsFromAssembly(typeof(GuardianDbContext).Assembly);
    }
}
