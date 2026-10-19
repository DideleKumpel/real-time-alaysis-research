namespace Guardian.API.Models.Entities;

public class Family
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public string Name { get; set; } = string.Empty;

    /// <summary>Rośnie przy każdej zmianie twarzy członków — desktop odpytuje tylko tę wartość.</summary>
    public int FaceDataVersion { get; set; }

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public ICollection<FamilyMember> Members { get; set; } = [];
    public ICollection<FamilyInvitation> Invitations { get; set; } = [];
    public ICollection<Device> Devices { get; set; } = [];
    public ICollection<FaceIdentity> FaceIdentities { get; set; } = [];
    public ICollection<Incident> Incidents { get; set; } = [];
}
