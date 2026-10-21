using Guardian.APP.Core.Session;

namespace Guardian.APP.Services;

/// <summary>Okna dialogowe — za interfejsem, żeby ViewModele nie zależały od bieżącej strony.</summary>
public interface IDialogs
{
    Task<bool> ConfirmAsync(string title, string message, string accept, string cancel = "Anuluj");
    Task AlertAsync(string title, string message);
}

public sealed class ShellDialogs : IDialogs
{
    private static Page Page => Shell.Current.CurrentPage;

    public Task<bool> ConfirmAsync(string title, string message, string accept, string cancel = "Anuluj") =>
        Page.DisplayAlertAsync(title, message, accept, cancel);

    public Task AlertAsync(string title, string message) => Page.DisplayAlertAsync(title, message, "OK");
}

/// <summary>
/// Zdjęcie twarzy przygotowane do wysyłki: JPEG (≤ 1600 px, bez EXIF) i ewentualny problem z jakością.
/// <see cref="CanSendAnyway"/> = problem to tylko ostrzeżenie (detektor na telefonie bywa zawodny) — użytkownik może wysłać mimo to.
/// </summary>
public sealed record FacePhoto(byte[] Jpeg, string? Problem, bool CanSendAnyway = false);

/// <summary>Przetwarzanie zdjęcia na telefonie (implementacja w Platforms/Android).</summary>
public interface IFacePhotoProcessor
{
    Task<FacePhoto> ProcessAsync(FileResult photo);
}

/// <summary>
/// Zdarzenie wskazane przez powiadomienie (dotknięcie powiadomienia przy zamkniętej aplikacji) —
/// otwierane po zalogowaniu i przejściu na listę zdarzeń.
/// </summary>
public static class PendingNavigation
{
    public static Guid? IncidentId { get; set; }

    public static async Task OpenIfPendingAsync()
    {
        if (IncidentId is not { } id)
            return;
        IncidentId = null;
        await Shell.Current.GoToAsync(Routes.Incident(id));
    }
}

/// <summary>Czynności po zalogowaniu i przy wylogowaniu, wspólne dla logowania, rejestracji i startu aplikacji.</summary>
public sealed class SessionCoordinator(SessionService session, FamilyState families, PushRegistration push, IPushTokenProvider pushProvider)
{
    public async Task AfterSignInAsync()
    {
        try
        {
            await families.RefreshAsync();
        }
        catch (Exception)
        {
            // lista rodzin odświeży się na ekranach; brak sieci nie blokuje wejścia do aplikacji
        }

        if (pushProvider is not NoPushTokenProvider)
        {
            await Permissions.RequestAsync<Permissions.PostNotifications>();
            await push.RegisterAsync();
        }
    }

    public async Task SignOutAsync()
    {
        await push.UnregisterAsync();
        await session.LogoutAsync();
        families.Clear();
    }
}
