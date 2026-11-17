using System.Buffers.Text;
using System.Security.Cryptography;
using System.Text;
using Guardian.API.Infrastructure.Options;
using Microsoft.Extensions.Options;

namespace Guardian.API.Infrastructure.Storage;

public sealed record SignedUrl(string Url, DateTime ExpiresAt);

/// <summary>Krótko ważne URL-e do plików podpisane HMAC-SHA256 — podpis zastępuje logowanie przy pobieraniu.</summary>
public sealed class FileUrlSigner(IOptions<StorageOptions> options, TimeProvider time, IHttpContextAccessor http)
{
    private readonly byte[] _key = Encoding.UTF8.GetBytes(options.Value.SigningKey);

    public SignedUrl CreateUrl(Guid fileId)
    {
        var exp = time.GetUtcNow().AddMinutes(options.Value.UrlLifetimeMinutes).ToUnixTimeSeconds();
        var url = $"{BaseUrl()}/api/v1/files/{fileId}?exp={exp}&sig={Sign(fileId, exp)}";
        return new SignedUrl(url, DateTimeOffset.FromUnixTimeSeconds(exp).UtcDateTime);
    }

    public bool Verify(Guid fileId, long exp, string? signature)
    {
        if (string.IsNullOrEmpty(signature) || exp < time.GetUtcNow().ToUnixTimeSeconds())
            return false;
        var expected = Encoding.ASCII.GetBytes(Sign(fileId, exp));
        var actual = Encoding.ASCII.GetBytes(signature);
        return CryptographicOperations.FixedTimeEquals(expected, actual);
    }

    private string Sign(Guid fileId, long exp) =>
        Base64Url.EncodeToString(HMACSHA256.HashData(_key, Encoding.UTF8.GetBytes($"{fileId}:{exp}")));

    private string BaseUrl()
    {
        var request = http.HttpContext?.Request;
        return request is null ? string.Empty : $"{request.Scheme}://{request.Host}{request.PathBase}";
    }
}
