using Guardian.API.Models.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Metadata.Builders;

namespace Guardian.API.Data.Configurations;

public class IncidentConfiguration : IEntityTypeConfiguration<Incident>
{
    public void Configure(EntityTypeBuilder<Incident> builder)
    {
        builder.HasKey(i => i.Id);
        builder.Property(i => i.Note).HasMaxLength(1000);
        builder.HasIndex(i => new { i.FamilyId, i.StartedAt }).IsDescending(false, true);
        builder.HasIndex(i => new { i.FamilyId, i.Status });

        builder.HasOne(i => i.Family).WithMany(f => f.Incidents).HasForeignKey(i => i.FamilyId).OnDelete(DeleteBehavior.Cascade);
        // Usunięcie stacji, kamery, pliku lub użytkownika nie kasuje historii zdarzeń.
        builder.HasOne(i => i.Device).WithMany().HasForeignKey(i => i.DeviceId).OnDelete(DeleteBehavior.SetNull);
        builder.HasOne(i => i.Camera).WithMany().HasForeignKey(i => i.CameraId).OnDelete(DeleteBehavior.SetNull);
        builder.HasOne(i => i.VideoFile).WithMany().HasForeignKey(i => i.VideoFileId).OnDelete(DeleteBehavior.SetNull);
        builder.HasOne(i => i.ThumbnailFile).WithMany().HasForeignKey(i => i.ThumbnailFileId).OnDelete(DeleteBehavior.SetNull);
        builder.HasOne(i => i.ReviewedBy).WithMany().HasForeignKey(i => i.ReviewedById).OnDelete(DeleteBehavior.SetNull);
    }
}

public class IncidentIdentityConfiguration : IEntityTypeConfiguration<IncidentIdentity>
{
    public void Configure(EntityTypeBuilder<IncidentIdentity> builder)
    {
        builder.HasKey(x => new { x.IncidentId, x.IdentityId });
        builder.HasOne(x => x.Incident).WithMany(i => i.RecognizedIdentities).HasForeignKey(x => x.IncidentId).OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(x => x.Identity).WithMany().HasForeignKey(x => x.IdentityId).OnDelete(DeleteBehavior.Cascade);
    }
}

public class IncidentReadConfiguration : IEntityTypeConfiguration<IncidentRead>
{
    public void Configure(EntityTypeBuilder<IncidentRead> builder)
    {
        builder.HasKey(r => new { r.IncidentId, r.UserId });
        builder.HasIndex(r => new { r.UserId, r.IncidentId }); // licznik nieprzeczytanych per użytkownik
        builder.HasOne(r => r.Incident).WithMany(i => i.Reads).HasForeignKey(r => r.IncidentId).OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(r => r.User).WithMany().HasForeignKey(r => r.UserId).OnDelete(DeleteBehavior.Cascade);
    }
}

public class StoredFileConfiguration : IEntityTypeConfiguration<StoredFile>
{
    public void Configure(EntityTypeBuilder<StoredFile> builder)
    {
        builder.HasKey(f => f.Id);
        builder.Property(f => f.Bucket).HasMaxLength(128);
        builder.Property(f => f.ObjectKey).HasMaxLength(512).IsRequired();
        builder.HasIndex(f => f.ObjectKey).IsUnique();
        builder.Property(f => f.ContentType).HasMaxLength(128).IsRequired();
        builder.Property(f => f.Sha256).HasMaxLength(64);
    }
}

public class AuditLogConfiguration : IEntityTypeConfiguration<AuditLog>
{
    public void Configure(EntityTypeBuilder<AuditLog> builder)
    {
        // Bez kluczy obcych — wpis zostaje także po usunięciu użytkownika lub rodziny.
        builder.HasKey(a => a.Id);
        builder.Property(a => a.Action).HasMaxLength(64).IsRequired();
        builder.Property(a => a.Entity).HasMaxLength(64).IsRequired();
        builder.Property(a => a.Details).HasColumnType("jsonb");
        builder.HasIndex(a => new { a.FamilyId, a.CreatedAt });
    }
}
