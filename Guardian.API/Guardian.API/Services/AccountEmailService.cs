using Guardian.API.Infrastructure.Auth;
using Guardian.API.Infrastructure.Email;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Infrastructure.Options;
using Guardian.API.Models.Entities;
using Guardian.API.Repositories;
using Microsoft.AspNetCore.Identity;
using Microsoft.Extensions.Options;

namespace Guardian.API.Services;

/// <summary>Link do wysłania po zapisie zmian (żeby nie wysłać e-maila do konta, którego zapis się nie udał).</summary>
public sealed record PendingAccountEmail(User User, AccountTokenPurpose Purpose, string Token);

/// <summary>
/// Aktywacja konta i reset hasła linkiem z e-maila. Tokeny są jednorazowe, z terminem ważności; w bazie tylko skrót.
/// Odpowiedzi na „wyślij link” są takie same niezależnie od tego, czy konto istnieje (nie zdradzamy kont).
/// </summary>
public sealed class AccountEmailService(
    UserRepository users,
    AccountTokenRepository tokens,
    RefreshTokenRepository refreshTokens,
    UnitOfWork uow,
    IEmailSender sender,
    IPasswordHasher<User> hasher,
    IOptions<EmailOptions> options,
    TimeProvider time,
    ILogger<AccountEmailService> logger)
{
    public const int MinPasswordLength = 8;
    public const int MaxPasswordLength = 128;

    public bool RequireConfirmation => options.Value.RequireConfirmation;

    // ---- wysyłka ----

    /// <summary>Dodaje token do kontekstu (bez zapisu) i unieważnia poprzednie linki tego rodzaju.</summary>
    public async Task<PendingAccountEmail> PrepareAsync(User user, AccountTokenPurpose purpose, CancellationToken ct)
    {
        var now = time.GetUtcNow().UtcDateTime;
        await tokens.InvalidateUnusedAsync(user.Id, purpose, now, ct);
        var token = SecretHasher.RandomToken(32);
        var lifetime = purpose == AccountTokenPurpose.EmailConfirmation
            ? TimeSpan.FromHours(options.Value.ConfirmationTokenHours)
            : TimeSpan.FromMinutes(options.Value.ResetTokenMinutes);
        tokens.Add(new AccountToken
        {
            UserId = user.Id,
            Purpose = purpose,
            TokenHash = SecretHasher.Sha256Hex(token),
            ExpiresAt = now + lifetime,
            CreatedAt = now,
        });
        return new PendingAccountEmail(user, purpose, token);
    }

    /// <summary>Błąd wysyłki trafia do logu — konto zostaje, a link można wysłać ponownie.</summary>
    public async Task SendAsync(PendingAccountEmail pending, CancellationToken ct)
    {
        var settings = options.Value;
        var baseUrl = settings.PublicBaseUrl.TrimEnd('/');
        var name = pending.User.FirstName;
        var message = pending.Purpose == AccountTokenPurpose.EmailConfirmation
            ? EmailTemplates.Confirmation(pending.User.Email, name, $"{baseUrl}/account/confirm-email?token={pending.Token}",
                settings.ConfirmationTokenHours)
            : EmailTemplates.PasswordReset(pending.User.Email, name, $"{baseUrl}/account/reset-password?token={pending.Token}",
                settings.ResetTokenMinutes);
        try
        {
            await sender.SendAsync(message, ct);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            logger.LogError(ex, "Nie udało się wysłać e-maila ({Purpose}) do {Email}", pending.Purpose, pending.User.Email);
        }
    }

    /// <summary>Ponowny link aktywacyjny — tylko dla istniejącego, aktywnego i niepotwierdzonego konta.</summary>
    public async Task ResendConfirmationAsync(string email, CancellationToken ct)
    {
        var user = await users.FindByEmailAsync(Guard.NormalizeEmail(email), ct);
        if (user is null || !user.IsActive || user.EmailConfirmedAt is not null)
            return;
        var pending = await PrepareAsync(user, AccountTokenPurpose.EmailConfirmation, ct);
        await uow.SaveChangesAsync(ct);
        await SendAsync(pending, ct);
    }

    public async Task ForgotPasswordAsync(string email, CancellationToken ct)
    {
        var user = await users.FindByEmailAsync(Guard.NormalizeEmail(email), ct);
        if (user is null || !user.IsActive)
            return;
        var pending = await PrepareAsync(user, AccountTokenPurpose.PasswordReset, ct);
        await uow.SaveChangesAsync(ct);
        await SendAsync(pending, ct);
    }

    // ---- linki ----

    /// <summary>Aktywacja konta. Zwraca e-mail konta.</summary>
    public async Task<string> ConfirmEmailAsync(string? token, CancellationToken ct)
    {
        var accountToken = await RequireValidAsync(token, AccountTokenPurpose.EmailConfirmation, ct);
        var now = time.GetUtcNow().UtcDateTime;
        accountToken.UsedAt = now;
        accountToken.User.EmailConfirmedAt ??= now;
        await uow.SaveChangesAsync(ct);
        logger.LogInformation("Aktywowano konto {Email}", accountToken.User.Email);
        return accountToken.User.Email;
    }

    /// <summary>Czy link resetu jest ważny (strona z formularzem nie zużywa tokenu).</summary>
    public async Task<bool> IsResetTokenValidAsync(string? token, CancellationToken ct) =>
        await FindValidAsync(token, AccountTokenPurpose.PasswordReset, ct) is not null;

    /// <summary>Nowe hasło z linku: potwierdza też e-mail (dostęp do skrzynki) i wylogowuje wszystkie urządzenia.</summary>
    public async Task<string> ResetPasswordAsync(string? token, string? newPassword, CancellationToken ct)
    {
        if (newPassword is null || newPassword.Length < MinPasswordLength || newPassword.Length > MaxPasswordLength)
            throw new ValidationException("newPassword", $"Hasło musi mieć od {MinPasswordLength} do {MaxPasswordLength} znaków.");
        var accountToken = await RequireValidAsync(token, AccountTokenPurpose.PasswordReset, ct);
        var now = time.GetUtcNow().UtcDateTime;
        var user = accountToken.User;
        accountToken.UsedAt = now;
        user.PasswordHash = hasher.HashPassword(user, newPassword);
        user.EmailConfirmedAt ??= now;
        await uow.SaveChangesAsync(ct);
        await refreshTokens.RevokeAllForUserAsync(user.Id, now, ct);
        logger.LogInformation("Zresetowano hasło konta {Email}", user.Email);
        return user.Email;
    }

    private async Task<AccountToken?> FindValidAsync(string? token, AccountTokenPurpose purpose, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(token) || token.Length > 200)
            return null;
        var found = await tokens.FindByHashAsync(SecretHasher.Sha256Hex(token), purpose, ct);
        var now = time.GetUtcNow().UtcDateTime;
        return found is { UsedAt: null } && found.ExpiresAt > now && found.User.IsActive ? found : null;
    }

    private async Task<AccountToken> RequireValidAsync(string? token, AccountTokenPurpose purpose, CancellationToken ct) =>
        await FindValidAsync(token, purpose, ct) ?? throw InvalidToken();

    public static ApiException InvalidToken() =>
        new(StatusCodes.Status400BadRequest, "invalid_token", "Link jest nieprawidłowy, wygasł albo został już użyty.");
}
