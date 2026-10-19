namespace Guardian.API.Models.Entities;

/// <summary>Wektor cech twarzy dla danego modelu (np. Facenet512) i wariantu augmentacji (np. low_res).</summary>
public class FaceEmbedding
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid SampleId { get; set; }
    public string Model { get; set; } = string.Empty;
    public string Variant { get; set; } = "original";
    public float[] Vector { get; set; } = [];
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public FaceSample Sample { get; set; } = null!;
}
