namespace Guardian.API.Models.Entities;

/// <summary>
/// Profil twarzy: należy do użytkownika (rozpoznawany we wszystkich jego rodzinach)
/// albo do rodziny (osoba bez konta, np. dziecko). Dokładnie jedno z UserId / FamilyId.
/// </summary>
public class FaceIdentity
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid? UserId { get; set; }
    public Guid? FamilyId { get; set; }
    public string DisplayName { get; set; } = string.Empty;

    /// <summary>Zgoda na przetwarzanie danych biometrycznych (RODO).</summary>
    public DateTime? ConsentAt { get; set; }

    /// <summary>Kto zarejestrował zgodę: sam użytkownik albo administrator w imieniu domownika.</summary>
    public Guid? ConsentGivenById { get; set; }

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public User? User { get; set; }
    public User? ConsentGivenBy { get; set; }
    public Family? Family { get; set; }
    public ICollection<FaceSample> Samples { get; set; } = [];
}
