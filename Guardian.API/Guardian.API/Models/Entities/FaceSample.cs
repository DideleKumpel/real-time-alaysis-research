using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Entities;

/// <summary>Zdjęcie twarzy. Embeddingi liczy stacja desktopowa i odsyła do API.</summary>
public class FaceSample
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid IdentityId { get; set; }
    public Guid FileId { get; set; }
    public FaceSampleSource Source { get; set; }
    public FaceSampleStatus Status { get; set; } = FaceSampleStatus.Pending;
    public string? RejectionReason { get; set; }
    public DateTime? ProcessedAt { get; set; }
    public Guid? ProcessedByDeviceId { get; set; }
    public Guid? CreatedById { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public FaceIdentity Identity { get; set; } = null!;
    public StoredFile File { get; set; } = null!;
    public Device? ProcessedByDevice { get; set; }
    public User? CreatedBy { get; set; }
    public ICollection<FaceEmbedding> Embeddings { get; set; } = [];
}
