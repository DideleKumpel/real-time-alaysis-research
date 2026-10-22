using Guardian.API.Infrastructure.Auth;
using Guardian.API.Models.Dtos;
using Guardian.API.Services;
using Guardian.API.Infrastructure.Options;
using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.RateLimiting;
using Microsoft.AspNetCore.Mvc;

namespace Guardian.API.Controllers;

/// <summary>Rejestracja, logowanie i odświeżanie tokenów.</summary>
[ApiController]
[Route("api/v1/auth")]
[AllowAnonymous]
[Tags("Konto")]
public sealed class AuthController(AuthService auth, AccountEmailService accountEmails) : ControllerBase
{
    /// <summary>
    /// Zakłada konto. Bez wymaganej aktywacji — od razu loguje (201 + tokeny). Z aktywacją (Email:RequireConfirmation)
    /// — 202: link aktywacyjny wysłany na e-mail, logowanie po kliknięciu linku.
    /// </summary>
    [HttpPost("register")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
    [ProducesResponseType<AuthResponse>(StatusCodes.Status201Created)]
    [ProducesResponseType<RegisterPendingResponse>(StatusCodes.Status202Accepted)]
    public async Task<IActionResult> Register(RegisterRequest request, CancellationToken ct)
    {
        var result = await auth.RegisterAsync(request, ct);
        return result.Auth is not null
            ? StatusCode(StatusCodes.Status201Created, result.Auth)
            : Accepted(result.Pending);
    }

    /// <summary>Ponowny link aktywacyjny. Zawsze 204 — nie zdradza, czy konto istnieje.</summary>
    [HttpPost("resend-confirmation")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> ResendConfirmation(EmailRequest request, CancellationToken ct)
    {
        await accountEmails.ResendConfirmationAsync(request.Email, ct);
        return NoContent();
    }

    /// <summary>„Nie pamiętam hasła” — link do ustawienia nowego hasła. Zawsze 204.</summary>
    [HttpPost("forgot-password")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> ForgotPassword(EmailRequest request, CancellationToken ct)
    {
        await accountEmails.ForgotPasswordAsync(request.Email, ct);
        return NoContent();
    }

    /// <summary>Nowe hasło z tokenem z linku (400 <c>invalid_token</c>, gdy link wygasł lub był użyty).</summary>
    [HttpPost("reset-password")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> ResetPassword(ResetPasswordRequest request, CancellationToken ct)
    {
        await accountEmails.ResetPasswordAsync(request.Token, request.NewPassword, ct);
        return NoContent();
    }

    /// <summary>Logowanie e-mailem i hasłem.</summary>
    [HttpPost("login")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
    public async Task<ActionResult<AuthResponse>> Login(LoginRequest request, CancellationToken ct) =>
        Ok(await auth.LoginAsync(request, ct));

    /// <summary>Wymiana refresh tokenu na nową parę tokenów (stary przestaje działać).</summary>
    [HttpPost("refresh")]
    [EnableRateLimiting(RateLimitOptions.AuthPolicy)]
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
public sealed class MeController(UserService users, AccountDeletionService accounts) : ControllerBase
{
    /// <summary>Profil i lista rodzin z rolami.</summary>
    [HttpGet]
    public async Task<ActionResult<MeResponse>> Get(CancellationToken ct) =>
        Ok(await users.GetMeAsync(User.GetUserId(), ct));

    [HttpPatch]
    public async Task<ActionResult<UserDto>> Update(UpdateMeRequest request, CancellationToken ct) =>
        Ok(await users.UpdateMeAsync(User.GetUserId(), request, ct));

    /// <summary>Zmiana e-maila (loginu); wymaga obecnego hasła. 409 <c>email_taken</c>, gdy adres jest zajęty.</summary>
    [HttpPost("email")]
    public async Task<ActionResult<UserDto>> ChangeEmail(ChangeEmailRequest request, CancellationToken ct) =>
        Ok(await users.ChangeEmailAsync(User.GetUserId(), request, ct));

    /// <summary>Zmiana hasła; unieważnia wszystkie refresh tokeny.</summary>
    [HttpPost("password")]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> ChangePassword(ChangePasswordRequest request, CancellationToken ct)
    {
        await users.ChangePasswordAsync(User.GetUserId(), request, ct);
        return NoContent();
    }

    /// <summary>
    /// Usuwa konto razem z członkostwami, profilem twarzy i telefonami (RODO). Rodziny, w których użytkownik jest
    /// jedynym członkiem, są usuwane; ostatni Owner rodziny z innymi członkami dostaje 409 <c>owner_must_transfer</c>.
    /// </summary>
    [HttpDelete]
    [ProducesResponseType(StatusCodes.Status204NoContent)]
    public async Task<IActionResult> Delete(DeleteAccountRequest request, CancellationToken ct)
    {
        await accounts.DeleteAsync(User.GetUserId(), request, ct);
        return NoContent();
    }
}
