using Guardian.API.Models.Entities;

namespace Guardian.API.Infrastructure.Storage;

/// <summary>Magazyn plików. <see cref="SaveAsync"/> zwraca nieśledzony <see cref="StoredFile"/> z rozmiarem i sumą SHA-256.</summary>
public interface IFileStorage
{
    Task<StoredFile> SaveAsync(string objectKey, Stream content, string contentType, long maxBytes, CancellationToken ct);
    Task<Stream> OpenReadAsync(StoredFile file, CancellationToken ct);
    Task DeleteAsync(StoredFile file, CancellationToken ct);
}

public static class FileKeys
{
    public static string IncidentVideo(Guid familyId, Guid incidentId) => $"families/{familyId}/incidents/{incidentId}/video.mp4";
    public static string IncidentThumbnail(Guid familyId, Guid incidentId) => $"families/{familyId}/incidents/{incidentId}/thumbnail.jpg";
    public static string FaceSample(Guid identityId, Guid sampleId, string extension) => $"faces/{identityId}/{sampleId}.{extension}";
}
