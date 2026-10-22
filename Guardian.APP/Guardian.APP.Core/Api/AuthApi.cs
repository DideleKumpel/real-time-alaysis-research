using Guardian.API.Models.Dtos;

namespace Guardian.APP.Core.Api;

/// <summary>Endpointy bez tokenu: health, rejestracja, logowanie, odświeżenie i unieważnienie tokenu.</summary>
public sealed class AuthApi(HttpClient http, IServerSettings settings)
{
    public async Task<bool> HealthAsync(CancellationToken ct = default)
    {
        using var response = await ApiHttp.SendAsync(http, new HttpRequestMessage(HttpMethod.Get, ApiHttp.BuildUri(settings, "/health", api: false)), ct);
        return (await response.Content.ReadAsStringAsync(ct)).Trim() == "Healthy";
    }

    public Task<AuthResponse> LoginAsync(string email, string password, CancellationToken ct = default) =>
        PostAsync<AuthResponse>("/auth/login", new LoginRequest { Email = email.Trim(), Password = password }, ct);

    /// <summary>
    /// Konto i sesja (201). Gdy serwer wymaga aktywacji konta linkiem z e-maila (202) —
    /// <see cref="ConfirmationRequiredException"/>: logowanie dopiero po kliknięciu linku.
    /// </summary>
    public async Task<AuthResponse> RegisterAsync(RegisterRequest request, CancellationToken ct = default)
    {
        using var response = await ApiHttp.SendAsync(http, ApiHttp.Request(HttpMethod.Post, ApiHttp.BuildUri(settings, "/auth/register"), request), ct);
        if (response.StatusCode == System.Net.HttpStatusCode.Accepted)
        {
            var pending = await ApiHttp.ReadAsync<RegisterPendingResponse>(response, ct);
            throw new ConfirmationRequiredException(pending.Email);
        }
        return await ApiHttp.ReadAsync<AuthResponse>(response, ct);
    }

    /// <summary>„Nie pamiętam hasła” — link do ustawienia nowego hasła (odpowiedź taka sama dla nieznanego e-maila).</summary>
    public Task ForgotPasswordAsync(string email, CancellationToken ct = default) =>
        PostAsync("/auth/forgot-password", new EmailRequest { Email = email.Trim() }, ct);

    /// <summary>Ponowny link aktywacyjny.</summary>
    public Task ResendConfirmationAsync(string email, CancellationToken ct = default) =>
        PostAsync("/auth/resend-confirmation", new EmailRequest { Email = email.Trim() }, ct);

    public Task<AuthResponse> RefreshAsync(string refreshToken, CancellationToken ct = default) =>
        PostAsync<AuthResponse>("/auth/refresh", new RefreshRequest { RefreshToken = refreshToken }, ct);

    public async Task LogoutAsync(string refreshToken, CancellationToken ct = default)
    {
        using var response = await ApiHttp.SendAsync(http,
            ApiHttp.Request(HttpMethod.Post, ApiHttp.BuildUri(settings, "/auth/logout"), new RefreshRequest { RefreshToken = refreshToken }), ct);
    }

    private async Task PostAsync(string path, object body, CancellationToken ct)
    {
        using var response = await ApiHttp.SendAsync(http, ApiHttp.Request(HttpMethod.Post, ApiHttp.BuildUri(settings, path), body), ct);
    }

    private async Task<T> PostAsync<T>(string path, object body, CancellationToken ct)
    {
        using var response = await ApiHttp.SendAsync(http, ApiHttp.Request(HttpMethod.Post, ApiHttp.BuildUri(settings, path), body), ct);
        return await ApiHttp.ReadAsync<T>(response, ct);
    }
}
