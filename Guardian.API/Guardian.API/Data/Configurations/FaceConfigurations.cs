using Guardian.API.Models.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Metadata.Builders;

namespace Guardian.API.Data.Configurations;

public class FaceIdentityConfiguration : IEntityTypeConfiguration<FaceIdentity>
{
    public void Configure(EntityTypeBuilder<FaceIdentity> builder)
    {
        builder.HasKey(i => i.Id);
        builder.Property(i => i.DisplayName).HasMaxLength(100).IsRequired();
        builder.HasIndex(i => i.UserId).IsUnique();
        builder.HasIndex(i => i.FamilyId);

        // Profil należy dokładnie do jednego właściciela: użytkownika albo rodziny.
        builder.ToTable(t => t.HasCheckConstraint(
            "ck_face_identities_single_owner", "(user_id IS NULL) <> (family_id IS NULL)"));

        builder.HasOne(i => i.User).WithOne(u => u.FaceIdentity).HasForeignKey<FaceIdentity>(i => i.UserId)
            .OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(i => i.Family).WithMany(f => f.FaceIdentities).HasForeignKey(i => i.FamilyId)
            .OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(i => i.ConsentGivenBy).WithMany().HasForeignKey(i => i.ConsentGivenById)
            .OnDelete(DeleteBehavior.SetNull);
    }
}

public class FaceSampleConfiguration : IEntityTypeConfiguration<FaceSample>
{
    public void Configure(EntityTypeBuilder<FaceSample> builder)
    {
        builder.HasKey(s => s.Id);
        builder.Property(s => s.RejectionReason).HasMaxLength(256);
        builder.HasIndex(s => new { s.IdentityId, s.Status });
        builder.HasOne(s => s.Identity).WithMany(i => i.Samples).HasForeignKey(s => s.IdentityId).OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(s => s.File).WithMany().HasForeignKey(s => s.FileId).OnDelete(DeleteBehavior.Restrict);
        builder.HasOne(s => s.ProcessedByDevice).WithMany().HasForeignKey(s => s.ProcessedByDeviceId).OnDelete(DeleteBehavior.SetNull);
        builder.HasOne(s => s.CreatedBy).WithMany().HasForeignKey(s => s.CreatedById).OnDelete(DeleteBehavior.SetNull);
    }
}

public class FaceEmbeddingConfiguration : IEntityTypeConfiguration<FaceEmbedding>
{
    public void Configure(EntityTypeBuilder<FaceEmbedding> builder)
    {
        builder.HasKey(e => e.Id);
        builder.Property(e => e.Model).HasMaxLength(64).IsRequired();
        builder.Property(e => e.Variant).HasMaxLength(32).IsRequired();
        builder.Property(e => e.Vector).HasColumnType("real[]").IsRequired();
        builder.HasIndex(e => new { e.SampleId, e.Model, e.Variant }).IsUnique();
        builder.HasOne(e => e.Sample).WithMany(s => s.Embeddings).HasForeignKey(e => e.SampleId).OnDelete(DeleteBehavior.Cascade);
    }
}
