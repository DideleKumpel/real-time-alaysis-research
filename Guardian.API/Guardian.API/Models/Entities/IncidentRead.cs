namespace Guardian.API.Models.Entities;

/// <summary>Odczytanie zdarzenia przez członka rodziny ("nowe" liczone per użytkownik).</summary>
public class IncidentRead
{
    public Guid IncidentId { get; set; }
    public Guid UserId { get; set; }
    public DateTime ReadAt { get; set; } = DateTime.UtcNow;

    public Incident Incident { get; set; } = null!;
    public User User { get; set; } = null!;
}
