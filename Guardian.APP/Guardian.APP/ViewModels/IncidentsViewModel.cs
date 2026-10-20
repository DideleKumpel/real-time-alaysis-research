using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CommunityToolkit.Mvvm.Messaging;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.APP.Core;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Incidents;
using Guardian.APP.Core.Session;

namespace Guardian.APP.ViewModels;

/// <summary>Zmiana zdarzenia na ekranie szczegółów (odczyt, status, usunięcie) — lista aktualizuje element bez przeładowania.</summary>
public sealed record IncidentChangedMessage(Guid Id, IncidentStatus? Status, bool Deleted = false);

/// <summary>Nowe zdarzenie (powiadomienie push przy otwartej aplikacji) — przeładowanie listy.</summary>
public sealed record IncidentsRefreshMessage;

/// <summary>Zdarzenie na liście — teksty i kolory gotowe do wyświetlenia.</summary>
public sealed partial class IncidentItem : ObservableObject
{
    public IncidentItem(IncidentListItemDto dto, string familyName)
    {
        Id = dto.Id;
        LocalStartedAt = dto.StartedAt.ToLocalTime();
        Title = Labels.Reason(dto.Reason);
        Details = $"{LocalStartedAt:HH:mm} · {dto.CameraName ?? "kamera"} · {dto.DeviceName ?? "stacja"} · {dto.DurationSeconds} s"
                  + (string.IsNullOrEmpty(familyName) ? "" : $" · {familyName}");
        Thumbnail = dto.ThumbnailUrl is null ? null : ImageSource.FromUri(new Uri(dto.ThumbnailUrl));
        ReasonColor = dto.Reason == IncidentReason.UnknownFace ? Color.FromArgb("#EF4444") : Color.FromArgb("#F59E0B");
        _status = Labels.Status(dto.Status);
        _isUnread = !dto.IsRead;
    }

    public Guid Id { get; }
    public DateTime LocalStartedAt { get; }
    public string Title { get; }
    public string Details { get; }
    public ImageSource? Thumbnail { get; }
    public Color ReasonColor { get; }

    [ObservableProperty]
    private string _status;

    [ObservableProperty]
    private bool _isUnread;

    public IAsyncRelayCommand? OpenCommand { get; init; }
}

/// <summary>Grupa zdarzeń jednego dnia („Dzisiaj”, „Wczoraj”, data).</summary>
public sealed class IncidentGroup(string title, DateTime day) : ObservableCollection<IncidentItem>
{
    public string Title { get; } = title;
    public DateTime Day { get; } = day;
}

/// <summary>Opcja w polu wyboru — Picker wyświetla <see cref="ToString"/>.</summary>
public sealed record FamilyOption(Guid? Id, string Name)
{
    public override string ToString() => Name;
}

public sealed record FilterOption(IncidentFilter Filter, string Name)
{
    public override string ToString() => Name;
}

/// <summary>Lista zdarzeń: wybór rodziny, filtry, stronicowanie, licznik nieprzeczytanych, dołączenie do rodziny.</summary>
public sealed partial class IncidentsViewModel : ViewModelBase, IRecipient<IncidentChangedMessage>, IRecipient<IncidentsRefreshMessage>
{
    private readonly GuardianApi _api;
    private readonly FamilyState _families;
    private readonly IncidentFeed _feed;
    private bool _suppressReload;

    public IncidentsViewModel(GuardianApi api, FamilyState families)
    {
        _api = api;
        _families = families;
        _feed = new IncidentFeed(api);
        FilterOptions = IncidentFeed.FilterLabels.Select(p => new FilterOption(p.Key, p.Value)).ToList();
        WeakReferenceMessenger.Default.Register<IncidentChangedMessage>(this);
        WeakReferenceMessenger.Default.Register<IncidentsRefreshMessage>(this);
    }

    public ObservableCollection<IncidentGroup> Groups { get; } = [];
    public ObservableCollection<FamilyOption> FamilyOptions { get; } = [];
    public IReadOnlyList<FilterOption> FilterOptions { get; }

    /// <summary>
    /// Wybór w polach Picker (po indeksie). Picker ustawia −1, gdy przebudowujemy listę opcji —
    /// <see cref="SyncPickers"/> przywraca wtedy zaznaczenie.
    /// </summary>
    [ObservableProperty]
    private int _selectedFamilyIndex = -1;

    [ObservableProperty]
    private int _selectedFilterIndex = -1;

    public FamilyOption? SelectedFamily => SelectedFamilyIndex >= 0 && SelectedFamilyIndex < FamilyOptions.Count ? FamilyOptions[SelectedFamilyIndex] : null;
    public FilterOption SelectedFilter => FilterOptions[Math.Max(0, SelectedFilterIndex)];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasNoFamily))]
    private bool _hasFamily = true;

    [ObservableProperty]
    private int _unreadCount;

    [ObservableProperty]
    private bool _isRefreshing;

    [ObservableProperty]
    private string _joinCode = "";

    public bool HasNoFamily => !HasFamily;

    partial void OnSelectedFamilyIndexChanged(int value)
    {
        if (value >= 0 && !_suppressReload)
            _ = LoadAsync();
    }

    partial void OnSelectedFilterIndexChanged(int value)
    {
        if (value >= 0 && !_suppressReload)
            _ = LoadAsync();
    }

    /// <summary>Po przebudowie listy rodzin przywraca wybór (Picker w tym czasie ustawił indeks −1).</summary>
    private void SyncPickers(Guid? familyId)
    {
        _suppressReload = true;
        var familyIndex = FamilyOptions.ToList().FindIndex(f => f.Id == familyId);
        SelectedFamilyIndex = -1;
        SelectedFamilyIndex = FamilyOptions.Count == 0 ? -1 : Math.Max(0, familyIndex);
        var filterIndex = Math.Max(0, SelectedFilterIndex);
        SelectedFilterIndex = -1;
        SelectedFilterIndex = filterIndex;
        _suppressReload = false;
    }

    /// <summary>Pierwsza strona + licznik; wołane przy wejściu na ekran i przy przeciągnięciu w dół.</summary>
    [RelayCommand]
    public async Task LoadAsync()
    {
        await RunAsync(async () =>
        {
            await RefreshFamiliesAsync();
            if (!HasFamily)
            {
                Groups.Clear();
                UnreadCount = 0;
                return;
            }
            _feed.FamilyId = SelectedFamily?.Id;
            _feed.Filter = SelectedFilter.Filter;
            var items = await _feed.LoadFirstAsync();
            Groups.Clear();
            Append(items);
            UnreadCount = (await _api.GetUnreadCountAsync()).Total;
        });
        IsRefreshing = false;
    }

    /// <summary>Kolejna strona przy przewinięciu do końca listy.</summary>
    [RelayCommand]
    private async Task LoadMoreAsync()
    {
        if (!_feed.HasMore || IsBusy)
            return;
        try
        {
            Append(await _feed.LoadNextAsync());
        }
        catch (Exception ex) when (ex is ApiException or ApiUnavailableException)
        {
            ErrorMessage = ErrorMessages.Describe(ex);
        }
    }

    [RelayCommand]
    private Task MarkAllReadAsync() => RunAsync(async () =>
    {
        await _api.MarkAllReadAsync(SelectedFamily?.Id);
        foreach (var item in Groups.SelectMany(g => g))
            item.IsUnread = false;
        UnreadCount = (await _api.GetUnreadCountAsync()).Total;
    });

    [RelayCommand]
    private async Task JoinFamilyAsync()
    {
        await RunAsync(async () =>
        {
            if (JoinCode.Trim().Length != 8)
            {
                ErrorMessage = "Kod zaproszenia ma 8 znaków.";
                return;
            }
            await _api.JoinFamilyAsync(JoinCode);
            JoinCode = "";
        });
        if (!HasError)
            await LoadAsync();
    }

    public void Receive(IncidentsRefreshMessage message) => MainThread.BeginInvokeOnMainThread(async () => await LoadAsync());

    public void Receive(IncidentChangedMessage message)
    {
        var item = Groups.SelectMany(g => g).FirstOrDefault(i => i.Id == message.Id);
        if (item is null)
            return;
        if (message.Deleted)
        {
            var group = Groups.First(g => g.Contains(item));
            group.Remove(item);
            if (group.Count == 0)
                Groups.Remove(group);
        }
        else
        {
            if (item.IsUnread)
                UnreadCount = Math.Max(0, UnreadCount - 1);
            item.IsUnread = false;
            if (message.Status is { } status)
                item.Status = Labels.Status(status);
        }
    }

    private async Task RefreshFamiliesAsync()
    {
        var families = await _families.RefreshAsync();
        HasFamily = families.Count > 0;
        var selectedId = SelectedFamily?.Id;
        _suppressReload = true;
        FamilyOptions.Clear();
        if (families.Count > 1)
            FamilyOptions.Add(new FamilyOption(null, "Wszystkie rodziny"));
        foreach (var family in families)
            FamilyOptions.Add(new FamilyOption(family.Id, family.Name));
        SyncPickers(selectedId);
    }

    private void Append(IEnumerable<IncidentListItemDto> items)
    {
        var showFamily = _families.Families.Count > 1 && SelectedFamily?.Id is null;
        foreach (var dto in items)
        {
            var item = new IncidentItem(dto, showFamily ? _families.NameOf(dto.FamilyId) : "")
            {
                OpenCommand = new AsyncRelayCommand(() => GoToAsync(Routes.Incident(dto.Id))),
            };
            var day = item.LocalStartedAt.Date;
            var group = Groups.LastOrDefault();
            if (group is null || group.Day != day)
            {
                group = new IncidentGroup(IncidentFeed.DayTitle(item.LocalStartedAt, DateTime.Now), day);
                Groups.Add(group);
            }
            group.Add(item);
        }
    }
}
