namespace Guardian.API.Models.Entities;

/// <summary>Domownik rozpoznany podczas zdarzenia.</summary>
public class IncidentIdentity
{
    public Guid IncidentId { get; set; }
    public Guid IdentityId { get; set; }

    public Incident Incident { get; set; } = null!;
    public FaceIdentity Identity { get; set; } = null!;
}
