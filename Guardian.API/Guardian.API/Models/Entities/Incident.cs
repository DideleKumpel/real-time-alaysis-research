using Guardian.API.Models.Enums;

namespace Guardian.API.Models.Entities;

public class Incident
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid FamilyId { get; set; }
    public Guid? DeviceId { get; set; }
    public Guid? CameraId { get; set; }
    public IncidentReason Reason { get; set; }
    public IncidentStatus Status { get; set; } = IncidentStatus.New;
    public DateTime StartedAt { get; set; }
    public DateTime EndedAt { get; set; }
    public int PersonsCount { get; set; }
    public Guid? VideoFileId { get; set; }
    public Guid? ThumbnailFileId { get; set; }
    public Guid? ReviewedById { get; set; }
    public DateTime? ReviewedAt { get; set; }
    public string? Note { get; set; }
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public Family Family { get; set; } = null!;
    public Device? Device { get; set; }
    public Camera? Camera { get; set; }
    public StoredFile? VideoFile { get; set; }
    public StoredFile? ThumbnailFile { get; set; }
    public User? ReviewedBy { get; set; }
    public ICollection<IncidentIdentity> RecognizedIdentities { get; set; } = [];
    public ICollection<IncidentRead> Reads { get; set; } = [];
}
