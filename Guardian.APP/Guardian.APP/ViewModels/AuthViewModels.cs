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

public sealed partial class LoginViewModel(SessionService session, SessionCoordinator coordinator, AuthApi auth) : ViewModelBase
{
    [ObservableProperty]
    private string _email = "";

    [ObservableProperty]
    private string _password = "";

    /// <summary>Informacja (np. „wysłaliśmy link”).</summary>
    [ObservableProperty]
    private string? _info;

    /// <summary>Poprawne hasło, ale konto nieaktywowane — pokazujemy „Wyślij link aktywacyjny”.</summary>
    [ObservableProperty]
    private bool _needsActivation;

    [RelayCommand]
    private Task LoginAsync() => RunAsync(async () =>
    {
        Info = null;
        NeedsActivation = false;
        if (string.IsNullOrWhiteSpace(Email) || string.IsNullOrEmpty(Password))
        {
            ErrorMessage = "Wprowadź e-mail i hasło.";
            return;
        }
        try
        {
            await session.LoginAsync(Email, Password);
        }
        catch (ApiException ex) when (ex.Code == "email_not_confirmed")
        {
            NeedsActivation = true;
            throw; // komunikat pokazuje RunAsync
        }
        Password = "";
        await coordinator.AfterSignInAsync();
        await GoToAsync(Routes.Main);
        await PendingNavigation.OpenIfPendingAsync();
    });

    /// <summary>„Nie pamiętasz hasła?” — link do ustawienia nowego hasła na wpisany adres.</summary>
    [RelayCommand]
    private Task ForgotPasswordAsync() => SendEmailLinkAsync(auth.ForgotPasswordAsync,
        email => $"Jeśli konto {email} istnieje, wysłaliśmy na nie link do ustawienia nowego hasła (ważny 1 godz.).");

    [RelayCommand]
    private Task ResendActivationAsync() => SendEmailLinkAsync(auth.ResendConfirmationAsync,
        email => $"Wysłaliśmy nowy link aktywacyjny na {email}. Kliknij go, a potem się zaloguj.");

    private Task SendEmailLinkAsync(Func<string, CancellationToken, Task> send, Func<string, string> message) => RunAsync(async () =>
    {
        Info = null;
        var email = Email.Trim();
        if (!email.Contains('@'))
        {
            ErrorMessage = "Wpisz adres e-mail konta w polu powyżej.";
            return;
        }
        await send(email, CancellationToken.None);
        Info = message(email);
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

    /// <summary>Konto czeka na aktywację linkiem z e-maila (serwer z wymaganą aktywacją).</summary>
    [ObservableProperty]
    private string? _info;

    [RelayCommand]
    private Task BackToLoginAsync() => GoToAsync("..");

    [RelayCommand]
    private Task RegisterAsync() => RunAsync(async () =>
    {
        Info = null;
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
        try
        {
            await session.RegisterAsync(new RegisterRequest
            {
                Email = Email.Trim(), Password = Password, FirstName = FirstName.Trim(), LastName = LastName.Trim(),
            });
        }
        catch (ConfirmationRequiredException pending)
        {
            Info = pending.Message;
            Password = PasswordRepeat = "";
            return;
        }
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
