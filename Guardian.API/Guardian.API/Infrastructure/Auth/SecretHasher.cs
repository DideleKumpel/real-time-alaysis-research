using System.Buffers.Text;
using System.Security.Cryptography;
using System.Text;

namespace Guardian.API.Infrastructure.Auth;

/// <summary>Losowe sekrety (refresh tokeny, klucze stacji) i ich skróty SHA-256 przechowywane w bazie.</summary>
public static class SecretHasher
{
    public static string RandomToken(int bytes) => Base64Url.EncodeToString(RandomNumberGenerator.GetBytes(bytes));

    public static string Sha256Hex(string value) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(value)));
}
