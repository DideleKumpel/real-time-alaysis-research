using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Guardian.API.Models.Dtos;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;
using Guardian.APP.Services;

namespace Guardian.APP.ViewModels;

/// <summary>Ekran startowy: odtworzenie sesji z zapisanego refresh tokenu.</summary>
public sealed partial class StartupViewModel(SessionService session, SessionCoordinator coordinator) : ViewModelBase
{
    [ObservableProperty]
    private bool _isOffline;

    [RelayCommand]
    public async Task StartAsync()
    {
        IsOffline = false;
        switch (await session.TryRestoreAsync())
        {
            case RestoreResult.SignedIn:
                await coordinator.AfterSignInAsync();
                await GoToAsync(Routes.Main);
                await PendingNavigation.OpenIfPendingAsync();
                break;
            case RestoreResult.SignedOut:
                await GoToAsync(Routes.Login);
                break;
            default:
                IsOffline = true; // jest zapisana sesja, ale brak połączenia — „Spróbuj ponownie” albo zmiana serwera
                break;
        }
    }

    [RelayCommand]
    private Task OpenServerSettingsAsync() => GoToAsync(Routes.ServerSettings);
}

public sealed partial class LoginViewModel(SessionService session, SessionCoordinator coordinator) : ViewModelBase
{
    [ObservableProperty]
    private string _email = "";

    [ObservableProperty]
    private string _password = "";

    [RelayCommand]
    private Task LoginAsync() => RunAsync(async () =>
    {
        if (string.IsNullOrWhiteSpace(Email) || string.IsNullOrEmpty(Password))
        {
            ErrorMessage = "Wprowadź e-mail i hasło.";
            return;
        }
        await session.LoginAsync(Email, Password);
        Password = "";
        await coordinator.AfterSignInAsync();
        await GoToAsync(Routes.Main);
        await PendingNavigation.OpenIfPendingAsync();
    });

    [RelayCommand]
    private Task OpenRegisterAsync() => GoToAsync(Routes.Register);

    [RelayCommand]
    private Task OpenServerSettingsAsync() => GoToAsync(Routes.ServerSettings);
}

public sealed partial class RegisterViewModel(SessionService session, SessionCoordinator coordinator) : ViewModelBase
{
    [ObservableProperty]
    private string _firstName = "";

    [ObservableProperty]
    private string _lastName = "";

    [ObservableProperty]
    private string _email = "";

    [ObservableProperty]
    private string _password = "";

    [ObservableProperty]
    private string _passwordRepeat = "";

    [RelayCommand]
    private Task RegisterAsync() => RunAsync(async () =>
    {
        if (new[] { FirstName, LastName, Email, Password }.Any(string.IsNullOrWhiteSpace))
        {
            ErrorMessage = "Wypełnij wszystkie pola.";
            return;
        }
        if (Password != PasswordRepeat)
        {
            ErrorMessage = "Hasła nie są takie same.";
            return;
        }
        await session.RegisterAsync(new RegisterRequest
        {
            Email = Email.Trim(), Password = Password, FirstName = FirstName.Trim(), LastName = LastName.Trim(),
        });
        await coordinator.AfterSignInAsync();
        await GoToAsync(Routes.Main);
    });
}

/// <summary>Adres serwera (emulator / telefon w sieci domowej / serwer publiczny) ze sprawdzeniem połączenia.</summary>
public sealed partial class ServerSettingsViewModel(IServerSettings settings, AuthApi auth) : ViewModelBase
{
    [ObservableProperty]
    private string _baseUrl = settings.BaseUrl;

    [ObservableProperty]
    private string? _status;

    [RelayCommand]
    private Task SaveAsync() => RunAsync(async () =>
    {
        var url = BaseUrl.Trim().TrimEnd('/');
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) || uri.Scheme is not ("http" or "https"))
        {
            ErrorMessage = "Adres musi zaczynać się od http:// albo https://";
            return;
        }
        var previous = settings.BaseUrl;
        settings.BaseUrl = url;
        Status = null;
        try
        {
            Status = await auth.HealthAsync() ? "Połączono z serwerem Guardian." : "Serwer odpowiada, ale jego baza danych nie działa.";
        }
        catch
        {
            settings.BaseUrl = previous;
            throw;
        }
    });

    [RelayCommand]
    private void UseEmulator() => BaseUrl = PreferencesServerSettings.EmulatorUrl;
}
