using CommunityToolkit.Maui.Views;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using CommunityToolkit.Mvvm.Messaging;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.APP.Core;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;
using Guardian.APP.Services;

namespace Guardian.APP.ViewModels;

/// <summary>Szczegóły zdarzenia: nagranie (podpisany URL), dane, oznaczanie, usunięcie (Admin/Owner).</summary>
public sealed partial class IncidentDetailsViewModel(GuardianApi api, FamilyState families, IDialogs dialogs)
    : ViewModelBase, IQueryAttributable
{
    private Guid _id;

    [ObservableProperty]
    private string _title = "";

    [ObservableProperty]
    private string _when = "";

    [ObservableProperty]
    private string _where = "";

    [ObservableProperty]
    private string _people = "";

    [ObservableProperty]
    private string _status = "";

    [ObservableProperty]
    private string? _review;

    [ObservableProperty]
    private string? _readBy;

    [ObservableProperty]
    private string _note = "";

    [ObservableProperty]
    private ImageSource? _thumbnail;

    [ObservableProperty]
    private bool _hasVideo;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ShowPlayButton))]
    private MediaSource? _videoSource;

    [ObservableProperty]
    private bool _canDelete;

    [ObservableProperty]
    private bool _isLoaded;

    public bool ShowPlayButton => HasVideo && VideoSource is null;

    partial void OnHasVideoChanged(bool value) => OnPropertyChanged(nameof(ShowPlayButton));

    public void ApplyQueryAttributes(IDictionary<string, object> query)
    {
        if (query.TryGetValue("id", out var value) && Guid.TryParse(value?.ToString(), out var id))
            _id = id;
    }

    [RelayCommand]
    public Task LoadAsync() => RunAsync(async () =>
    {
        var incident = await api.GetIncidentAsync(_id);
        Show(incident);
        if (!incident.IsRead)
        {
            await api.MarkReadAsync(_id); // otwarcie szczegółów = przeczytane
            WeakReferenceMessenger.Default.Send(new IncidentChangedMessage(_id, null));
        }
        IsLoaded = true;
    });

    /// <summary>Podpisany URL (~15 min) pobierany dopiero przy odtwarzaniu.</summary>
    [RelayCommand]
    private Task PlayAsync() => RunAsync(async () =>
    {
        var url = await api.GetVideoUrlAsync(_id);
        VideoSource = MediaSource.FromUri(url.Url);
    });

    /// <summary>Link wygasł w trakcie oglądania — nowy URL; strona przewija do zapamiętanej pozycji.</summary>
    public async Task<bool> RenewVideoAsync()
    {
        try
        {
            var url = await api.GetVideoUrlAsync(_id);
            VideoSource = MediaSource.FromUri(url.Url);
            return true;
        }
        catch (Exception ex) when (ex is ApiException or ApiUnavailableException)
        {
            ErrorMessage = ErrorMessages.Describe(ex);
            return false;
        }
    }

    [RelayCommand]
    private Task ConfirmAsync() => SetStatusAsync(IncidentStatus.Confirmed);

    [RelayCommand]
    private Task FalseAlarmAsync() => SetStatusAsync(IncidentStatus.FalseAlarm);

    [RelayCommand]
    private Task ResetAsync() => SetStatusAsync(IncidentStatus.New);

    [RelayCommand]
    private async Task DeleteAsync()
    {
        if (!await dialogs.ConfirmAsync("Usuń zdarzenie", "Usunąć zdarzenie razem z nagraniem? Tej operacji nie można cofnąć.", "Usuń"))
            return;
        await RunAsync(async () =>
        {
            await api.DeleteIncidentAsync(_id);
            WeakReferenceMessenger.Default.Send(new IncidentChangedMessage(_id, null, Deleted: true));
            await Shell.Current.GoToAsync("..");
        });
    }

    private Task SetStatusAsync(IncidentStatus status) => RunAsync(async () =>
    {
        var note = string.IsNullOrWhiteSpace(Note) ? null : Note.Trim();
        var incident = await api.SetIncidentStatusAsync(_id, status, note);
        Show(incident);
        WeakReferenceMessenger.Default.Send(new IncidentChangedMessage(_id, status));
    });

    private void Show(IncidentDetailsDto i)
    {
        var started = i.StartedAt.ToLocalTime();
        Title = Labels.Reason(i.Reason);
        When = $"{started:dd.MM.yyyy HH:mm:ss} · {i.DurationSeconds} s";
        Where = $"{i.CameraName ?? "kamera"} · {i.DeviceName ?? "stacja"}" +
                (families.Families.Count > 1 ? $" · {families.NameOf(i.FamilyId)}" : "");
        People = $"Osób: {i.PersonsCount}" + (i.RecognizedIdentities.Count > 0
            ? $" · rozpoznani domownicy: {string.Join(", ", i.RecognizedIdentities.Select(r => r.DisplayName))}" : "");
        Status = Labels.Status(i.Status);
        Review = i.ReviewedBy is null ? null
            : $"Oznaczył(a): {i.ReviewedBy.FirstName} {i.ReviewedBy.LastName}, {i.ReviewedAt?.ToLocalTime():dd.MM HH:mm}";
        ReadBy = i.ReadBy.Count == 0 ? null : "Widzieli: " + string.Join(", ", i.ReadBy.Select(r => r.FirstName));
        Note = i.Note ?? "";
        Thumbnail = i.ThumbnailUrl is null ? null : ImageSource.FromUri(new Uri(i.ThumbnailUrl));
        HasVideo = i.HasVideo;
        CanDelete = families.IsAdmin(i.FamilyId);
    }
}
