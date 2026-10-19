using Guardian.API.Infrastructure.Errors;
using Guardian.API.Models.Dtos;

namespace Guardian.API.Services;

public static class Guard
{
    /// <summary>Nazwa po <c>Trim()</c>: 1..max znaków.</summary>
    public static string Name(string? value, string field, int max = 100)
    {
        var trimmed = value?.Trim();
        if (string.IsNullOrEmpty(trimmed))
            throw new ValidationException(field, "Pole jest wymagane.");
        if (trimmed.Length > max)
            throw new ValidationException(field, $"Maksymalnie {max} znaków.");
        return trimmed;
    }

    public static string NormalizeEmail(string email) => email.Trim().ToLowerInvariant();

    /// <summary>PostgreSQL (timestamptz) przyjmuje tylko daty UTC; data bez strefy jest traktowana jako UTC.</summary>
    public static DateTime Utc(DateTime value) => value.Kind switch
    {
        DateTimeKind.Utc => value,
        DateTimeKind.Local => value.ToUniversalTime(),
        _ => DateTime.SpecifyKind(value, DateTimeKind.Utc),
    };
}

/// <summary>Wspólna walidacja wektorów twarzy wysyłanych przez stacje.</summary>
public static class EmbeddingValidator
{
    public const int MaxVariants = 10;
    public const int MinLength = 64;
    public const int MaxLength = 4096;
    public const string OriginalVariant = "original";

    public static string Validate(string? model, IReadOnlyList<EmbeddingDto>? embeddings, bool requireOriginal)
    {
        var errors = new Dictionary<string, string[]>();
        var trimmedModel = model?.Trim() ?? string.Empty;
        if (trimmedModel.Length is < 1 or > 64)
            errors["model"] = ["Model: 1–64 znaki."];

        if (embeddings is null || embeddings.Count == 0)
            errors["embeddings"] = ["Wymagany co najmniej jeden embedding."];
        else if (embeddings.Count > MaxVariants)
            errors["embeddings"] = [$"Maksymalnie {MaxVariants} wariantów w jednym żądaniu."];
        else
        {
            var variants = new HashSet<string>(StringComparer.Ordinal);
            int? length = null;
            for (var i = 0; i < embeddings.Count; i++)
            {
                var e = embeddings[i];
                var field = $"embeddings[{i}]";
                if (string.IsNullOrWhiteSpace(e.Variant) || e.Variant.Length > 32)
                    errors[$"{field}.variant"] = ["Wariant: 1–32 znaki."];
                else if (!variants.Add(e.Variant))
                    errors[$"{field}.variant"] = ["Powtórzony wariant."];

                var vector = e.Vector ?? [];
                if (vector.Length is < MinLength or > MaxLength)
                    errors[$"{field}.vector"] = [$"Wektor musi mieć {MinLength}–{MaxLength} elementów."];
                else if (!vector.All(float.IsFinite))
                    errors[$"{field}.vector"] = ["Wektor zawiera wartości NaN lub nieskończone."];
                else if (length is not null && vector.Length != length)
                    errors[$"{field}.vector"] = ["Wszystkie wektory jednego modelu muszą mieć tę samą długość."];
                length ??= vector.Length;
            }
            if (requireOriginal && !variants.Contains(OriginalVariant))
                errors["embeddings"] = [$"Wymagany wariant \"{OriginalVariant}\"."];
        }

        if (errors.Count > 0)
            throw new ValidationException(errors);
        return trimmedModel;
    }
}
