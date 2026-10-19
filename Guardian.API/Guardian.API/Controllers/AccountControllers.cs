using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Services;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Controllers;

/// <summary>Rejestracja, logowanie i odświeżanie tokenów.</summary>
[ApiController]
[Route("api/v1/auth")]
[AllowAnonymous]
[Tags("Konto")]
public sealed class AuthController(AuthService auth) : ControllerBase
{
    /// <summary>Zakłada konto i od razu loguje.</summary>
    [HttpPost("register")]
    [ProducesResponseType<AuthResponse>(StatusCodes.Status201Created)]
    public async Task<ActionResult<AuthResponse>> Register(RegisterRequest request, CancellationToken ct) =>
        StatusCode(StatusCodes.Status201Created, await auth.RegisterAsync(request, ct));

    /// <summary>Logowanie e-mailem i hasłem.</summary>
    [HttpPost("login")]
    public async Task<ActionResult<AuthResponse>> Login(LoginRequest request, CancellationToken ct) =>
        Ok(await auth.LoginAsync(request, ct));

    /// <summary>Wymiana refresh tokenu na nową parę tokenów (stary przestaje działać).</summary>
    [HttpPost("refresh")]
    public async Task<ActionResult<AuthResponse>> Refresh(RefreshRequest request, CancellationToken ct) =>
        Ok(await auth.RefreshAsync(request, ct));

    /// <summary>Unieważnia refresh token (idempotentne).</summary>
    [HttpPost("logout")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Logout(RefreshRequest request, CancellationToken ct)
    {
        await auth.LogoutAsync(request, ct);
        return NoContent();
    }
}

/// <summary>Profil zalogowanego użytkownika.</summary>
[ApiController]
[Route("api/v1/me")]
[Authorize]
[Tags("Konto")]
public sealed class MeController(UserService users) : ControllerBase
{
    /// <summary>Profil i lista rodzin z rolami.</summary>
    [HttpGet]
    public async Task<ActionResult<MeResponse>> Get(CancellationToken ct) =>
        Ok(await users.GetMeAsync(User.GetUserId(), ct));

    [HttpPatch]
    public async Task<ActionResult<UserDto>> Update(UpdateMeRequest request, CancellationToken ct) =>
        Ok(await users.UpdateMeAsync(User.GetUserId(), request, ct));

    /// <summary>Zmiana hasła; unieważnia wszystkie refresh tokeny.</summary>
    [HttpPost("password")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> ChangePassword(ChangePasswordRequest request, CancellationToken ct)
    {
        await users.ChangePasswordAsync(User.GetUserId(), request, ct);
        return NoContent();
    }
}
