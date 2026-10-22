using Guardian.API.Infrastructure.Auth;
using Guardian.API.Infrastructure.Errors;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Entities;
using Guardian.API.Repositories;
using Microsoft.AspNetCore.Identity;
using Microsoft.EntityFrameworkCore;

namespace Guardian.API.Services;

/// <summary>Wynik rejestracji: od razu sesja albo (gdy wymagana aktywacja) informacja o wysłanym linku.</summary>
public sealed record RegisterResult(AuthResponse? Auth, RegisterPendingResponse? Pending);

public sealed class AuthService(
    UserService userService,
    AccountEmailService accountEmails,
    UserRepository users,
    RefreshTokenRepository refreshTokens,
    UnitOfWork uow,
    TokenService tokens,
    IPasswordHasher<User> hasher,
    TimeProvider time)
{
    public async Task<RegisterResult> RegisterAsync(RegisterRequest request, CancellationToken ct)
    {
        var user = await userService.CreateAccountAsync(request.Email, request.Password, request.FirstName, request.LastName, ct);
        if (accountEmails.RequireConfirmation)
        {
            var activation = await accountEmails.PrepareAsync(user, AccountTokenPurpose.EmailConfirmation, ct);
            await userService.SaveNewAccountAsync(ct);
            await accountEmails.SendAsync(activation, ct);
            return new RegisterResult(null, new RegisterPendingResponse(user.Email, ConfirmationRequired: true));
        }

        var response = Issue(user);
        await userService.SaveNewAccountAsync(ct);
        return new RegisterResult(response, null);
    }

    public async Task<AuthResponse> LoginAsync(LoginRequest request, CancellationToken ct)
    {
        var user = await users.FindByEmailAsync(Guard.NormalizeEmail(request.Email), ct);
        // Ten sam komunikat dla nieznanego e-maila i złego hasła — nie zdradzamy, które konta istnieją.
        var result = user is null ? PasswordVerificationResult.Failed : hasher.VerifyHashedPassword(user, user.PasswordHash, request.Password);
        if (user is null || result == PasswordVerificationResult.Failed)
            throw new UnauthorizedException("invalid_credentials", "Nieprawidłowy e-mail lub hasło.");
        if (!user.IsActive)
            throw new ForbiddenException("account_disabled", "Konto zostało zablokowane.");
        // Dopiero po poprawnym haśle — bez hasła nie da się sprawdzić, czy konto istnieje.
        if (accountEmails.RequireConfirmation && user.EmailConfirmedAt is null)
            throw new ForbiddenException("email_not_confirmed",
                "Konto nie zostało aktywowane — kliknij link z e-maila aktywacyjnego (możesz wysłać go ponownie).");

        if (result == PasswordVerificationResult.SuccessRehashNeeded)
            user.PasswordHash = hasher.HashPassword(user, request.Password);
        user.LastLoginAt = time.GetUtcNow().UtcDateTime;
        var response = Issue(user);
        await uow.SaveChangesAsync(ct);
        return response;
    }

    /// <summary>Rotacja: stary token jest unieważniany. Ponowne użycie unieważnionego tokenu unieważnia wszystkie tokeny użytkownika.</summary>
    public async Task<AuthResponse> RefreshAsync(RefreshRequest request, CancellationToken ct)
    {
        var now = time.GetUtcNow().UtcDateTime;
        var token = await refreshTokens.FindByHashAsync(SecretHasher.Sha256Hex(request.RefreshToken), ct)
            ?? throw InvalidRefreshToken();

        if (token.RevokedAt is not null)
        {
            // Ktoś użył tokenu, który został już wymieniony — mógł zostać wykradziony.
            await refreshTokens.RevokeAllForUserAsync(token.UserId, now, ct);
            throw InvalidRefreshToken();
        }
        if (token.ExpiresAt <= now)
            throw InvalidRefreshToken();
        if (!token.User.IsActive)
            throw new ForbiddenException("account_disabled", "Konto zostało zablokowane.");

        token.RevokedAt = now;
        var response = Issue(token.User);
        await uow.SaveChangesAsync(ct);
        return response;
    }

    /// <summary>Idempotentne: nieznany lub już unieważniony token też kończy się sukcesem.</summary>
    public async Task LogoutAsync(RefreshRequest request, CancellationToken ct)
    {
        var token = await refreshTokens.FindByHashAsync(SecretHasher.Sha256Hex(request.RefreshToken), ct);
        if (token is { RevokedAt: null })
        {
            token.RevokedAt = time.GetUtcNow().UtcDateTime;
            await uow.SaveChangesAsync(ct);
        }
    }

    private AuthResponse Issue(User user)
    {
        var (accessToken, accessExpiresAt) = tokens.CreateAccessToken(user);
        var refresh = tokens.CreateRefreshToken();
        refreshTokens.Add(new RefreshToken { UserId = user.Id, TokenHash = refresh.Hash, ExpiresAt = refresh.ExpiresAt });
        return new AuthResponse(accessToken, accessExpiresAt, refresh.Token, refresh.ExpiresAt, UserService.ToDto(user));
    }

    private static UnauthorizedException InvalidRefreshToken() =>
        new("invalid_refresh_token", "Token odświeżania jest nieważny, wygasł albo został już użyty.");
}

public sealed class UserService(
    UserRepository users,
    RefreshTokenRepository refreshTokens,
    UnitOfWork uow,
    IPasswordHasher<User> hasher,
    TimeProvider time)
{
    public static UserDto ToDto(User user) => new(user.Id, user.Email, user.FirstName, user.LastName);

    /// <summary>Dodaje konto do kontekstu (bez zapisu). Używane przy rejestracji i przy zakładaniu konta domownikowi.</summary>
    public async Task<User> CreateAccountAsync(string email, string password, string firstName, string lastName, CancellationToken ct)
    {
        var normalized = Guard.NormalizeEmail(email);
        if (await users.EmailExistsAsync(normalized, ct))
            throw EmailTaken();

        var user = new User
        {
            Email = normalized,
            FirstName = Guard.Name(firstName, "firstName"),
            LastName = Guard.Name(lastName, "lastName"),
        };
        user.PasswordHash = hasher.HashPassword(user, password);
        users.Add(user);
        return user;
    }

    /// <summary>Zapis nowego konta; równoległa rejestracja tego samego e-maila kończy się 409 zamiast 500.</summary>
    public async Task SaveNewAccountAsync(CancellationToken ct)
    {
        try
        {
            await uow.SaveChangesAsync(ct);
        }
        catch (DbUpdateException ex) when (DbErrors.IsUniqueViolation(ex))
        {
            throw EmailTaken();
        }
    }

    public async Task<MeResponse> GetMeAsync(Guid userId, CancellationToken ct)
    {
        var user = await users.FindWithFamiliesAsync(userId, ct) ?? throw new NotFoundException();
        var families = user.Memberships
            .OrderBy(m => m.JoinedAt)
            .Select(m => new FamilyDto(m.FamilyId, m.Family.Name, m.Role))
            .ToList();
        return new MeResponse(user.Id, user.Email, user.FirstName, user.LastName, families);
    }

    public async Task<UserDto> UpdateMeAsync(Guid userId, UpdateMeRequest request, CancellationToken ct)
    {
        var user = await users.FindByIdAsync(userId, ct) ?? throw new NotFoundException();
        if (request.FirstName is not null)
            user.FirstName = Guard.Name(request.FirstName, "firstName");
        if (request.LastName is not null)
            user.LastName = Guard.Name(request.LastName, "lastName");
        await uow.SaveChangesAsync(ct);
        return ToDto(user);
    }

    /// <summary>Zmiana e-maila (loginu). Wymaga obecnego hasła; adres musi być wolny. Sesje pozostają ważne.</summary>
    public async Task<UserDto> ChangeEmailAsync(Guid userId, ChangeEmailRequest request, CancellationToken ct)
    {
        var user = await users.FindByIdAsync(userId, ct) ?? throw new NotFoundException();
        if (hasher.VerifyHashedPassword(user, user.PasswordHash, request.Password) == PasswordVerificationResult.Failed)
            throw new ValidationException("password", "Nieprawidłowe hasło.");

        var normalized = Guard.NormalizeEmail(request.Email);
        if (normalized == user.Email)
            return ToDto(user);
        if (await users.EmailExistsAsync(normalized, ct))
            throw EmailTaken();

        user.Email = normalized;
        await SaveNewAccountAsync(ct); // równoległa zmiana na ten sam adres → 409 zamiast 500
        return ToDto(user);
    }

    /// <summary>Po zmianie hasła wszystkie sesje (refresh tokeny) są unieważniane.</summary>
    public async Task ChangePasswordAsync(Guid userId, ChangePasswordRequest request, CancellationToken ct)
    {
        var user = await users.FindByIdAsync(userId, ct) ?? throw new NotFoundException();
        if (hasher.VerifyHashedPassword(user, user.PasswordHash, request.CurrentPassword) == PasswordVerificationResult.Failed)
            throw new ValidationException("currentPassword", "Nieprawidłowe obecne hasło.");

        user.PasswordHash = hasher.HashPassword(user, request.NewPassword);
        await uow.SaveChangesAsync(ct);
        await refreshTokens.RevokeAllForUserAsync(userId, time.GetUtcNow().UtcDateTime, ct);
    }

    private static ConflictException EmailTaken() =>
        new("email_taken", "Konto z tym adresem e-mail już istnieje.");
}
