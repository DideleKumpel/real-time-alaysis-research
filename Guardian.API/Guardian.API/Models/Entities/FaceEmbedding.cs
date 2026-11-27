namespace Guardian.API.Models.Entities;

/// <summary>Wektor cech twarzy (model SFace — <see cref="Services.EmbeddingValidator.Model"/>) dla wariantu augmentacji (np. low_res).</summary>
public class FaceEmbedding
{
    public Guid Id { get; set; } = Guid.CreateVersion7();
    public Guid SampleId { get; set; }
    public string Variant { get; set; } = "original";
    public float[] Vector { get; set; } = [];
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public FaceSample Sample { get; set; } = null!;
}
