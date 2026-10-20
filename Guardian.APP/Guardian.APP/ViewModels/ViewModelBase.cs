using CommunityToolkit.Mvvm.ComponentModel;
using Guardian.APP.Core.Api;

namespace Guardian.APP.ViewModels;

/// <summary>Wspólne: stan „w trakcie”, komunikat błędu i wykonywanie wywołań API z czytelnym błędem.</summary>
public abstract partial class ViewModelBase : ObservableObject
{
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsNotBusy))]
    private bool _isBusy;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    private string? _errorMessage;

    public bool IsNotBusy => !IsBusy;
    public bool HasError => !string.IsNullOrEmpty(ErrorMessage);

    /// <summary>Uruchamia akcję; błąd API (także brak sieci) trafia do <see cref="ErrorMessage"/>.</summary>
    protected async Task RunAsync(Func<Task> action)
    {
        if (IsBusy)
            return;
        IsBusy = true;
        ErrorMessage = null;
        try
        {
            await action();
        }
        catch (Exception ex) when (ex is ApiException or ApiUnavailableException)
        {
            ErrorMessage = ErrorMessages.Describe(ex);
        }
        finally
        {
            IsBusy = false;
        }
    }

    protected static Task GoToAsync(string route) => Shell.Current.GoToAsync(route);
}
