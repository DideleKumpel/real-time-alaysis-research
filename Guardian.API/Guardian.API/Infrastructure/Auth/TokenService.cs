using System.Text;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Models.Entities;
using Microsoft.Extensions.Options;
using Microsoft.IdentityModel.JsonWebTokens;
using Microsoft.IdentityModel.Tokens;

namespace Guardian.API.Infrastructure.Auth;

public sealed record IssuedRefreshToken(string Token, string Hash, DateTime ExpiresAt);

public sealed class TokenService(IOptions<JwtOptions> options, TimeProvider time)
{
    private readonly JsonWebTokenHandler _handler = new();

    public static SymmetricSecurityKey SigningKey(JwtOptions jwt) => new(Encoding.UTF8.GetBytes(jwt.SigningKey));

    /// <summary>JWT bez ról — rola zależy od rodziny i jest sprawdzana w serwisach.</summary>
    public (string Token, DateTime ExpiresAt) CreateAccessToken(User user)
    {
        var jwt = options.Value;
        var now = time.GetUtcNow().UtcDateTime;
        var expiresAt = now.AddMinutes(jwt.AccessTokenMinutes);
        var token = _handler.CreateToken(new SecurityTokenDescriptor
        {
            Issuer = jwt.Issuer,
            Audience = jwt.Audience,
            IssuedAt = now,
            NotBefore = now,
            Expires = expiresAt,
            SigningCredentials = new SigningCredentials(SigningKey(jwt), SecurityAlgorithms.HmacSha256),
            Claims = new Dictionary<string, object>
            {
                [JwtRegisteredClaimNames.Sub] = user.Id.ToString(),
                [JwtRegisteredClaimNames.Email] = user.Email,
                [JwtRegisteredClaimNames.Jti] = Guid.NewGuid().ToString(),
            },
        });
        return (token, expiresAt);
    }

    /// <summary>64 losowe bajty; do bazy trafia tylko skrót SHA-256.</summary>
    public IssuedRefreshToken CreateRefreshToken()
    {
        var token = SecretHasher.RandomToken(64);
        return new IssuedRefreshToken(token, SecretHasher.Sha256Hex(token),
            time.GetUtcNow().UtcDateTime.AddDays(options.Value.RefreshTokenDays));
    }
}
