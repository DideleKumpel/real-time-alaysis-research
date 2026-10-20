using Guardian.APP.Core.Api;

namespace Guardian.APP.Core.Session;

/// <summary>Token powiadomień urządzenia (FCM). Null, gdy powiadomienia nie są skonfigurowane (brak projektu Firebase).</summary>
public interface IPushTokenProvider
{
    Task<string?> GetTokenAsync();
}

/// <summary>
/// Rejestruje telefon w API po zalogowaniu i przy zmianie tokenu; wyrejestrowuje przy wylogowaniu.
/// Błędy nie blokują aplikacji — powiadomienia to dodatek do listy zdarzeń.
/// </summary>
public sealed class PushRegistration(IPushTokenProvider provider, GuardianApi api, string deviceLabel, string appVersion)
{
    public string? RegisteredToken { get; private set; }

    public async Task RegisterAsync(CancellationToken ct = default)
    {
        var token = await provider.GetTokenAsync();
        if (token is not null)
            await RegisterTokenAsync(token, ct);
    }

    /// <summary>FCM wydał nowy token (np. po reinstalacji usług Google) — wołane przez usługę powiadomień.</summary>
    public async Task RegisterTokenAsync(string token, CancellationToken ct = default)
    {
        try
        {
            await api.RegisterPushTokenAsync(token, deviceLabel, appVersion, ct);
            RegisteredToken = token;
        }
        catch (Exception ex) when (ex is ApiException or ApiUnavailableException)
        {
        }
    }

    /// <summary>Przed wylogowaniem (wymaga jeszcze ważnej sesji).</summary>
    public async Task UnregisterAsync(CancellationToken ct = default)
    {
        if (RegisteredToken is not { } token)
            return;
        try
        {
            await api.UnregisterPushTokenAsync(token, ct);
        }
        catch (Exception ex) when (ex is ApiException or ApiUnavailableException)
        {
        }
        RegisteredToken = null;
    }
}

/// <summary>Brak skonfigurowanego Firebase — aplikacja działa, tylko bez powiadomień push.</summary>
public sealed class NoPushTokenProvider : IPushTokenProvider
{
    public Task<string?> GetTokenAsync() => Task.FromResult<string?>(null);
}
