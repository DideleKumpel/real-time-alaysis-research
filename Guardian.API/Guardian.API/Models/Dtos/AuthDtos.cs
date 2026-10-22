using System.ComponentModel.DataAnnotations;

namespace Guardian.API.Models.Dtos;

public sealed record RegisterRequest
{
    [Required, EmailAddress, MaxLength(256)]
    public string Email { get; init; } = string.Empty;

    [Required, MinLength(8), MaxLength(128)]
    public string Password { get; init; } = string.Empty;

    [Required, MaxLength(100)]
    public string FirstName { get; init; } = string.Empty;

    [Required, MaxLength(100)]
    public string LastName { get; init; } = string.Empty;
}

public sealed record LoginRequest
{
    [Required, MaxLength(256)]
    public string Email { get; init; } = string.Empty;

    [Required, MaxLength(128)]
    public string Password { get; init; } = string.Empty;
}

public sealed record RefreshRequest
{
    [Required, MaxLength(512)]
    public string RefreshToken { get; init; } = string.Empty;
}

public sealed record UpdateMeRequest
{
    [MaxLength(100)]
    public string? FirstName { get; init; }

    [MaxLength(100)]
    public string? LastName { get; init; }
}

/// <summary>Rejestracja wymagająca aktywacji: konto założone, link wysłany na e-mail (202 Accepted).</summary>
public sealed record RegisterPendingResponse(string Email, bool ConfirmationRequired);

/// <summary>Ponowny link aktywacyjny / link do resetu hasła.</summary>
public sealed record EmailRequest
{
    [Required, EmailAddress, MaxLength(256)]
    public string Email { get; init; } = string.Empty;
}

public sealed record ResetPasswordRequest
{
    [Required, MaxLength(200)]
    public string Token { get; init; } = string.Empty;

    [Required, MinLength(8), MaxLength(128)]
    public string NewPassword { get; init; } = string.Empty;
}

/// <summary>Zmiana adresu e-mail (loginu) — potwierdzana obecnym hasłem.</summary>
public sealed record ChangeEmailRequest
{
    [Required, EmailAddress, MaxLength(256)]
    public string Email { get; init; } = string.Empty;

    [Required, MaxLength(128)]
    public string Password { get; init; } = string.Empty;
}

public sealed record ChangePasswordRequest
{
    [Required, MaxLength(128)]
    public string CurrentPassword { get; init; } = string.Empty;

    [Required, MinLength(8), MaxLength(128)]
    public string NewPassword { get; init; } = string.Empty;
}

public sealed record UserDto(Guid Id, string Email, string FirstName, string LastName);

public sealed record AuthResponse(
    string AccessToken,
    DateTime AccessTokenExpiresAt,
    string RefreshToken,
    DateTime RefreshTokenExpiresAt,
    UserDto User);

public sealed record MeResponse(Guid Id, string Email, string FirstName, string LastName, IReadOnlyList<FamilyDto> Families);
