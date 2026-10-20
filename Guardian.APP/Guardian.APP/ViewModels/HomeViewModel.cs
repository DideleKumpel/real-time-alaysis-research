using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;

namespace Guardian.APP.ViewModels;

/// <summary>Zdarzenie na liście — teksty i kolory gotowe do wyświetlenia.</summary>
public sealed record IncidentItem(Guid Id, string Title, string Details, string Status, bool IsUnread, Color ReasonColor)
{
    public static IncidentItem From(IncidentListItemDto i) => new(
        i.Id,
        i.Reason == IncidentReason.UnknownFace ? "Obca osoba" : "Osoba bez widocznej twarzy",
        $"{i.StartedAt.ToLocalTime():dd.MM HH:mm} · {i.CameraName ?? "kamera"} · {i.DeviceName ?? "stacja"} · {i.DurationSeconds} s",
        i.Status switch { IncidentStatus.Confirmed => "Potwierdzone", IncidentStatus.FalseAlarm => "Fałszywy alarm", _ => "Nowe" },
        !i.IsRead,
        i.Reason == IncidentReason.UnknownFace ? Color.FromArgb("#EF4444") : Color.FromArgb("#F59E0B"));
}

/// <summary>
/// Ekran główny szkieletu: rodziny, licznik nieprzeczytanych, ostatnie zdarzenia, dołączenie kodem.
/// Pełna lista zdarzeń, szczegóły z wideo i „Moja twarz” — kolejne kroki etapu 4.
/// </summary>
public sealed partial class HomeViewModel(SessionService session, GuardianApi api) : ViewModelBase
{
    [ObservableProperty]
    private string _greeting = "";

    [ObservableProperty]
    private string _familiesText = "";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasNoFamily))]
    private bool _hasFamily;

    [ObservableProperty]
    private int _unreadCount;

    [ObservableProperty]
    private string _joinCode = "";

    public bool HasNoFamily => !HasFamily;

    public ObservableCollection<IncidentItem> Incidents { get; } = [];

    /// <summary>Stan „pociągnij, aby odświeżyć” — osobno od <see cref="ViewModelBase.IsBusy"/>, bo ustawia go kontrolka.</summary>
    [ObservableProperty]
    private bool _isRefreshing;

    [RelayCommand]
    public async Task LoadAsync()
    {
        await RunAsync(LoadCoreAsync);
        IsRefreshing = false;
    }

    private async Task LoadCoreAsync()
    {
        var me = await api.GetMeAsync();
        Greeting = $"Cześć, {me.FirstName}!";
        HasFamily = me.Families.Count > 0;
        FamiliesText = HasFamily ? "Rodziny: " + string.Join(", ", me.Families.Select(f => f.Name)) : "";
        if (!HasFamily)
        {
            UnreadCount = 0;
            Incidents.Clear();
            return;
        }

        UnreadCount = (await api.GetUnreadCountAsync()).Total;
        var page = await api.GetIncidentsAsync(limit: 10);
        Incidents.Clear();
        foreach (var incident in page.Items)
            Incidents.Add(IncidentItem.From(incident));
    }

    [RelayCommand]
    private Task JoinFamilyAsync() => RunAsync(async () =>
    {
        if (JoinCode.Trim().Length != 8)
        {
            ErrorMessage = "Kod zaproszenia ma 8 znaków.";
            return;
        }
        await api.JoinFamilyAsync(JoinCode);
        JoinCode = "";
        await LoadCoreAsync();
    });

    [RelayCommand]
    private async Task LogoutAsync()
    {
        await session.LogoutAsync();
        await GoToAsync(Routes.Login);
    }

    [RelayCommand]
    private Task OpenServerSettingsAsync() => GoToAsync(Routes.ServerSettings);
}
