using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;

namespace Guardian.APP.Services;

/// <summary>Refresh token w SecureStorage (Android Keystore) — przeżywa restart aplikacji, nie jest czytelny dla innych aplikacji.</summary>
public sealed class SecureTokenStore : ITokenStore
{
    private const string Key = "guardian.refresh_token";

    public async Task<string?> GetRefreshTokenAsync()
    {
        try
        {
            return await SecureStorage.Default.GetAsync(Key);
        }
        catch (Exception)
        {
            // uszkodzony magazyn kluczy (np. po przywróceniu kopii zapasowej) — trzeba zalogować się ponownie
            SecureStorage.Default.Remove(Key);
            return null;
        }
    }

    public async Task SetRefreshTokenAsync(string? refreshToken)
    {
        if (refreshToken is null)
            SecureStorage.Default.Remove(Key);
        else
            await SecureStorage.Default.SetAsync(Key, refreshToken);
    }
}

/// <summary>
/// Adres serwera zapamiętany w ustawieniach aplikacji. Domyślnie emulator Androida (10.0.2.2 = komputer-host);
/// na telefonie w sieci domowej: adres IP komputera z uruchomionym API (profil „lan”).
/// </summary>
public sealed class PreferencesServerSettings : IServerSettings
{
    private const string Key = "guardian.server_url";
    public const string EmulatorUrl = "http://10.0.2.2:5138";

    public string BaseUrl
    {
        get => Preferences.Default.Get(Key, EmulatorUrl);
        set => Preferences.Default.Set(Key, value.Trim().TrimEnd('/'));
    }
}
