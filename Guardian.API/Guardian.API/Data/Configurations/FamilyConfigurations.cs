using Guardian.API.Models.Entities;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Metadata.Builders;

namespace Guardian.API.Data.Configurations;

public class FamilyConfiguration : IEntityTypeConfiguration<Family>
{
    public void Configure(EntityTypeBuilder<Family> builder)
    {
        builder.HasKey(f => f.Id);
        builder.Property(f => f.Name).HasMaxLength(100).IsRequired();
    }
}

public class FamilyMemberConfiguration : IEntityTypeConfiguration<FamilyMember>
{
    public void Configure(EntityTypeBuilder<FamilyMember> builder)
    {
        builder.HasKey(m => new { m.FamilyId, m.UserId });
        builder.HasIndex(m => m.UserId);
        builder.HasOne(m => m.Family).WithMany(f => f.Members).HasForeignKey(m => m.FamilyId).OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(m => m.User).WithMany(u => u.Memberships).HasForeignKey(m => m.UserId).OnDelete(DeleteBehavior.Cascade);
    }
}

public class FamilyInvitationConfiguration : IEntityTypeConfiguration<FamilyInvitation>
{
    public void Configure(EntityTypeBuilder<FamilyInvitation> builder)
    {
        builder.HasKey(i => i.Id);
        builder.Property(i => i.Code).HasMaxLength(32).IsRequired();
        builder.HasIndex(i => i.Code).IsUnique();
        builder.Property(i => i.Email).HasMaxLength(256);
        builder.HasOne(i => i.Family).WithMany(f => f.Invitations).HasForeignKey(i => i.FamilyId).OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(i => i.InvitedBy).WithMany().HasForeignKey(i => i.InvitedById).OnDelete(DeleteBehavior.Cascade);
        builder.HasOne(i => i.AcceptedBy).WithMany().HasForeignKey(i => i.AcceptedById).OnDelete(DeleteBehavior.SetNull);
    }
}

public class DeviceConfiguration : IEntityTypeConfiguration<Device>
{
    public void Configure(EntityTypeBuilder<Device> builder)
    {
        builder.HasKey(d => d.Id);
        builder.Property(d => d.Name).HasMaxLength(100).IsRequired();
        builder.Property(d => d.ApiKeyHash).HasMaxLength(128).IsRequired();
        builder.HasIndex(d => d.ApiKeyHash).IsUnique();
        builder.Property(d => d.AppVersion).HasMaxLength(32);
        builder.Property(d => d.Settings).HasColumnType("jsonb");
        builder.HasOne(d => d.Family).WithMany(f => f.Devices).HasForeignKey(d => d.FamilyId).OnDelete(DeleteBehavior.Cascade);
    }
}

public class CameraConfiguration : IEntityTypeConfiguration<Camera>
{
    public void Configure(EntityTypeBuilder<Camera> builder)
    {
        builder.HasKey(c => c.Id);
        builder.Property(c => c.LocalId).HasMaxLength(64).IsRequired();
        builder.Property(c => c.Name).HasMaxLength(100).IsRequired();
        builder.HasIndex(c => new { c.DeviceId, c.LocalId }).IsUnique();
        builder.HasOne(c => c.Device).WithMany(d => d.Cameras).HasForeignKey(c => c.DeviceId).OnDelete(DeleteBehavior.Cascade);
    }
}
