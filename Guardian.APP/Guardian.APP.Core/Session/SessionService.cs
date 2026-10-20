using Guardian.API.Models.Dtos;
using Guardian.APP.Core.Api;

namespace Guardian.APP.Core.Session;

/// <summary>Bezpieczne miejsce na refresh token (na telefonie: Android Keystore przez SecureStorage).</summary>
public interface ITokenStore
{
    Task<string?> GetRefreshTokenAsync();
    Task SetRefreshTokenAsync(string? refreshToken);
}

/// <summary>Access token (15 min) — tylko w pamięci, nigdy nie zapisywany.</summary>
public sealed class TokenState
{
    public string? AccessToken { get; set; }
}

public interface ITokenRefresher
{
    /// <summary>
    /// Odświeża tokeny, jeśli <paramref name="usedAccessToken"/> jest wciąż aktualny (inaczej ktoś już odświeżył).
    /// False = sesja wygasła (użytkownik musi zalogować się ponownie).
    /// </summary>
    Task<bool> RefreshAsync(string? usedAccessToken, CancellationToken ct);
}

public enum RestoreResult
{
    SignedIn,
    SignedOut,
    Offline,
}

/// <summary>Logowanie, rejestracja, odtworzenie sesji po uruchomieniu i wspólne odświeżanie tokenu.</summary>
public sealed class SessionService(AuthApi auth, ITokenStore store, TokenState tokens) : ITokenRefresher
{
    private readonly SemaphoreSlim _refreshLock = new(1, 1);

    public UserDto? CurrentUser { get; private set; }

    /// <summary>Sesja wygasła w trakcie pracy (np. refresh token unieważniony) — aplikacja wraca do logowania.</summary>
    public event EventHandler? SessionExpired;

    public bool IsSignedIn => CurrentUser is not null;

    public async Task<RestoreResult> TryRestoreAsync(CancellationToken ct = default)
    {
        if (await store.GetRefreshTokenAsync() is null)
            return RestoreResult.SignedOut;
        try
        {
            return await RefreshAsync(null, ct) ? RestoreResult.SignedIn : RestoreResult.SignedOut;
        }
        catch (ApiUnavailableException)
        {
            return RestoreResult.Offline;
        }
    }

    public async Task<UserDto> LoginAsync(string email, string password, CancellationToken ct = default) =>
        await StoreAsync(await auth.LoginAsync(email, password, ct));

    public async Task<UserDto> RegisterAsync(RegisterRequest request, CancellationToken ct = default) =>
        await StoreAsync(await auth.RegisterAsync(request, ct));

    /// <summary>Wylogowanie działa także bez sieci (token na serwerze wygaśnie sam).</summary>
    public async Task LogoutAsync(CancellationToken ct = default)
    {
        var refreshToken = await store.GetRefreshTokenAsync();
        await ClearAsync();
        if (refreshToken is null)
            return;
        try
        {
            await auth.LogoutAsync(refreshToken, ct);
        }
        catch (Exception ex) when (ex is ApiUnavailableException or ApiException)
        {
        }
    }

    public async Task<bool> RefreshAsync(string? usedAccessToken, CancellationToken ct)
    {
        await _refreshLock.WaitAsync(ct);
        try
        {
            if (tokens.AccessToken is not null && tokens.AccessToken != usedAccessToken)
                return true; // inne żądanie już odświeżyło token

            var refreshToken = await store.GetRefreshTokenAsync();
            if (refreshToken is null)
                return Expire();
            try
            {
                await StoreAsync(await auth.RefreshAsync(refreshToken, ct));
                return true;
            }
            catch (ApiException ex) when (ex.Status is 401 or 403)
            {
                await ClearAsync();
                return Expire();
            }
        }
        finally
        {
            _refreshLock.Release();
        }
    }

    private bool Expire()
    {
        var wasSignedIn = CurrentUser is not null;
        CurrentUser = null;
        if (wasSignedIn)
            SessionExpired?.Invoke(this, EventArgs.Empty);
        return false;
    }

    private async Task<UserDto> StoreAsync(AuthResponse response)
    {
        tokens.AccessToken = response.AccessToken;
        await store.SetRefreshTokenAsync(response.RefreshToken);
        CurrentUser = response.User;
        return response.User;
    }

    private async Task ClearAsync()
    {
        tokens.AccessToken = null;
        await store.SetRefreshTokenAsync(null);
    }
}
