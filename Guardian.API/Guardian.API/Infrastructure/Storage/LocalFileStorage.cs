using System.Security.Cryptography;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Models.Entities;
using Guardian.API.Models.Enums;
using Microsoft.Extensions.Options;

namespace Guardian.API.Infrastructure.Storage;

/// <summary>Pliki na dysku serwera: zapis do *.part i zmiana nazwy, więc przerwany upload nie zostawia uszkodzonego pliku.</summary>
public sealed class LocalFileStorage(IOptions<StorageOptions> options, IHostEnvironment env, TimeProvider time) : IFileStorage
{
    private const int BufferSize = 81920;

    private readonly string _root = Path.GetFullPath(Path.Combine(env.ContentRootPath, options.Value.RootPath));

    public async Task<StoredFile> SaveAsync(string objectKey, Stream content, string contentType, long maxBytes, CancellationToken ct)
    {
        var path = ResolvePath(objectKey);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var tempPath = $"{path}.{Guid.NewGuid():N}.part";

        long total = 0;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        try
        {
            await using (var output = new FileStream(tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, BufferSize, useAsync: true))
            {
                var buffer = new byte[BufferSize];
                int read;
                while ((read = await content.ReadAsync(buffer, ct)) > 0)
                {
                    total += read;
                    if (total > maxBytes)
                        throw new PayloadTooLargeException();
                    hash.AppendData(buffer, 0, read);
                    await output.WriteAsync(buffer.AsMemory(0, read), ct);
                }
            }
            File.Move(tempPath, path, overwrite: true);
        }
        finally
        {
            if (File.Exists(tempPath))
                File.Delete(tempPath);
        }

        return new StoredFile
        {
            Provider = StorageProvider.Local,
            ObjectKey = objectKey,
            ContentType = contentType,
            SizeBytes = total,
            Sha256 = Convert.ToHexStringLower(hash.GetHashAndReset()),
            UploadedAt = time.GetUtcNow().UtcDateTime,
        };
    }

    public Task<Stream> OpenReadAsync(StoredFile file, CancellationToken ct)
    {
        var path = ResolvePath(file.ObjectKey);
        if (!File.Exists(path))
            throw new NotFoundException();
        Stream stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize, useAsync: true);
        return Task.FromResult(stream);
    }

    public Task DeleteAsync(StoredFile file, CancellationToken ct)
    {
        var path = ResolvePath(file.ObjectKey);
        if (File.Exists(path))
            File.Delete(path);
        return Task.CompletedTask;
    }

    /// <summary>Ochrona przed path traversal: klucz musi wskazywać plik wewnątrz katalogu magazynu.</summary>
    private string ResolvePath(string objectKey)
    {
        if (string.IsNullOrWhiteSpace(objectKey) || objectKey.Contains("..") || objectKey.Contains('\\')
            || objectKey.StartsWith('/') || Path.IsPathRooted(objectKey))
            throw new ArgumentException($"Niedozwolony klucz pliku: {objectKey}", nameof(objectKey));

        var full = Path.GetFullPath(Path.Combine(_root, objectKey));
        if (!full.StartsWith(_root + Path.DirectorySeparatorChar, StringComparison.Ordinal))
            throw new ArgumentException($"Niedozwolony klucz pliku: {objectKey}", nameof(objectKey));
        return full;
    }
}
