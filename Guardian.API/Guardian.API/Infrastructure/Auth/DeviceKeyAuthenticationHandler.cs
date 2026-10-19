using System.Security.Claims;
using System.Text.Encodings.Web;
using Guardian.API.Repositories;
using Microsoft.AspNetCore.Authentication;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Options;

namespace Guardian.API.Infrastructure.Auth;

/// <summary>Uwierzytelnia stację Guardian.Desktop nagłówkiem <c>X-Device-Key</c> (w bazie tylko skrót SHA-256).</summary>
public sealed class DeviceKeyAuthenticationHandler(
    IOptionsMonitor<AuthenticationSchemeOptions> options,
    ILoggerFactory logger,
    UrlEncoder encoder,
    DeviceRepository devices,
    IProblemDetailsService problems)
    : AuthenticationHandler<AuthenticationSchemeOptions>(options, logger, encoder)
{
    protected override async Task<AuthenticateResult> HandleAuthenticateAsync()
    {
        var key = Request.Headers[AuthConstants.DeviceKeyHeader].ToString();
        if (string.IsNullOrWhiteSpace(key))
            return AuthenticateResult.NoResult();

        var device = await devices.FindActiveByKeyHashAsync(SecretHasher.Sha256Hex(key), Context.RequestAborted);
        if (device is null)
            return AuthenticateResult.Fail("Nieprawidłowy klucz stacji.");

        var identity = new ClaimsIdentity(
        [
            new Claim(AuthConstants.DeviceIdClaim, device.Id.ToString()),
            new Claim(AuthConstants.FamilyIdClaim, device.FamilyId.ToString()),
        ], Scheme.Name);
        return AuthenticateResult.Success(new AuthenticationTicket(new ClaimsPrincipal(identity), Scheme.Name));
    }

    protected override async Task HandleChallengeAsync(AuthenticationProperties properties)
    {
        Response.StatusCode = StatusCodes.Status401Unauthorized;
        var problem = new ProblemDetails
        {
            Status = StatusCodes.Status401Unauthorized,
            Title = "Brak lub nieprawidłowy klucz stacji, albo stacja została odłączona.",
        };
        problem.Extensions["code"] = "invalid_device_key";
        await problems.WriteAsync(new ProblemDetailsContext { HttpContext = Context, ProblemDetails = problem });
    }
}
