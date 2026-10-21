using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Guardian.API.Models.Dtos;
using Guardian.API.Models.Enums;
using Guardian.APP.Core;
using Guardian.APP.Core.Api;
using Guardian.APP.Services;

namespace Guardian.APP.ViewModels;

public sealed class SampleItem(MyFaceSampleDto dto, Func<MyFaceSampleDto, Task> delete)
{
    public ImageSource Image { get; } = ImageSource.FromUri(new Uri(dto.ImageUrl));
    public string Status { get; } = Labels.Sample(dto.Status, dto.RejectionReason);
    public Color StatusColor { get; } = dto.Status switch
    {
        FaceSampleStatus.Accepted => Color.FromArgb("#16A34A"),
        FaceSampleStatus.Rejected => Color.FromArgb("#EF4444"),
        _ => Color.FromArgb("#F59E0B"),
    };
    public string Added { get; } = $"Dodane {dto.CreatedAt.ToLocalTime():dd.MM.yyyy HH:mm}";
    public IAsyncRelayCommand DeleteCommand { get; } = new AsyncRelayCommand(() => delete(dto));
}

/// <summary>
/// „Moja twarz”: zgoda RODO, zdjęcia (kontrola jakości na telefonie, wysyłka jako Pending — wektory liczy stacja),
/// statusy zdjęć, usunięcie danych.
/// </summary>
public sealed partial class MyFaceViewModel(GuardianApi api, IFacePhotoProcessor processor, IDialogs dialogs) : ViewModelBase
{
    public const string ConsentText =
        "Guardian rozpoznaje domowników, żeby nie wywoływali alarmu. Zdjęcia twarzy trafiają na serwer rodziny, " +
        "a komputer z kamerami wylicza z nich cechy twarzy (wektory). Dane są widoczne tylko dla stacji Twoich rodzin. " +
        "W każdej chwili możesz usunąć wszystkie zdjęcia i dane twarzy przyciskiem na tym ekranie.";

    public ObservableCollection<SampleItem> Samples { get; } = [];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(NeedsConsent))]
    private bool _hasConsent;

    [ObservableProperty]
    private string _summary = "";

    [ObservableProperty]
    private bool _noStation;

    [ObservableProperty]
    private string? _info;

    [ObservableProperty]
    private bool _isLoaded;

    /// <summary>Ile zdjęć można jeszcze dodać (limit liczy oczekujące i przyjęte).</summary>
    private int FreeSlots { get; set; }

    public bool NeedsConsent => IsLoaded && !HasConsent;

    partial void OnIsLoadedChanged(bool value) => OnPropertyChanged(nameof(NeedsConsent));

    [RelayCommand]
    public Task LoadAsync() => RunAsync(async () =>
    {
        var face = await api.GetMyFaceAsync();
        HasConsent = face.ConsentAt is not null;
        Summary = $"Przyjęte: {face.AcceptedCount} · oczekujące: {face.PendingCount} · odrzucone: {face.RejectedCount}" +
                  $" (limit {face.MaxSamples})";
        NoStation = face.PendingCount > 0 && !face.StationsAvailable;
        FreeSlots = Math.Max(0, face.MaxSamples - face.AcceptedCount - face.PendingCount); // odrzucone nie liczą się do limitu
        var samples = HasConsent ? await api.GetMySamplesAsync() : [];
        Samples.Clear();
        foreach (var sample in samples.OrderByDescending(s => s.CreatedAt))
            Samples.Add(new SampleItem(sample, DeleteSampleAsync));
        IsLoaded = true;
    });

    [RelayCommand]
    private async Task GiveConsentAsync()
    {
        await RunAsync(() => api.ConsentAsync());
        await LoadAsync();
    }

    [RelayCommand]
    private Task TakePhotoAsync() => AddPhotosAsync(async () => await MediaPicker.Default.CapturePhotoAsync() is { } photo ? [photo] : []);

    /// <summary>Galeria: można zaznaczyć kilka zdjęć naraz (najwyżej tyle, ile zostało do limitu).</summary>
    [RelayCommand]
    private Task PickPhotoAsync()
    {
        if (FreeSlots <= 0)
        {
            ErrorMessage = "Osiągnięto limit zdjęć — usuń któreś, żeby dodać nowe.";
            return Task.CompletedTask;
        }
        return AddPhotosAsync(async () =>
            (await MediaPicker.Default.PickPhotosAsync(new MediaPickerOptions { SelectionLimit = FreeSlots }))?
            .Where(p => p is not null).Take(FreeSlots).ToList() ?? []);
    }

    [RelayCommand]
    private async Task DeleteAllAsync()
    {
        if (!await dialogs.ConfirmAsync("Usuń dane twarzy",
                "Usunąć wszystkie zdjęcia i dane twarzy? Kamery przestaną Cię rozpoznawać, a Twoje pojawienie się może wywołać alarm.",
                "Usuń wszystko"))
            return;
        await RunAsync(() => api.DeleteMyFaceAsync());
        await LoadAsync();
    }

    private async Task AddPhotosAsync(Func<Task<IReadOnlyList<FileResult>>> pick)
    {
        Info = null;
        ErrorMessage = null;
        IReadOnlyList<FileResult> photos;
        try
        {
            photos = await pick();
        }
        catch (PermissionException)
        {
            ErrorMessage = "Brak zgody na użycie aparatu lub galerii.";
            return;
        }
        if (photos.Count == 0)
            return;

        var sent = 0;
        var problems = new List<string>();
        await RunAsync(async () =>
        {
            for (var i = 0; i < photos.Count; i++)
            {
                // przy kilku zdjęciach komunikat mówi, którego dotyczy
                var label = photos.Count > 1 ? $"Zdjęcie {i + 1} z {photos.Count}: " : "";
                FacePhoto processed;
                try
                {
                    processed = await processor.ProcessAsync(photos[i]);
                }
                catch (Exception)
                {
                    problems.Add(label + "nie udało się odczytać zdjęcia — wybierz inne.");
                    continue;
                }
                if (processed.Problem is not null)
                {
                    // kontrola jakości na telefonie — przy twardym problemie zdjęcie nie jest wysyłane,
                    // przy ostrzeżeniu decyduje użytkownik (ostateczną ocenę i tak robi stacja)
                    if (!processed.CanSendAnyway)
                    {
                        problems.Add(label + processed.Problem);
                        continue;
                    }
                    var send = await MainThread.InvokeOnMainThreadAsync(() => dialogs.ConfirmAsync(
                        photos.Count > 1 ? $"Sprawdź zdjęcie {i + 1} z {photos.Count}" : "Sprawdź zdjęcie",
                        processed.Problem + "\n\nJeśli na zdjęciu dobrze widać Twoją twarz, możesz je wysłać — komputer z Guardian oceni je dokładniej.",
                        "Wyślij mimo to", "Pomiń"));
                    if (!send)
                        continue;
                }
                await api.UploadMySampleAsync(processed.Jpeg, Guid.CreateVersion7());
                sent++;
            }
        });

        // błąd API przerywa wysyłkę (RunAsync ustawia ErrorMessage) — dopisujemy problemy z wcześniejszych zdjęć
        if (problems.Count > 0)
            ErrorMessage = string.Join("\n", HasError ? problems.Append(ErrorMessage!) : problems);
        if (sent > 0)
            Info = (sent == 1 ? "Zdjęcie wysłane." : $"Wysłano zdjęcia: {sent} z {photos.Count}.") +
                   " Komputer z Guardian przetworzy je przy najbliższej synchronizacji (do 30 s).";
        if (sent > 0)
        {
            var error = ErrorMessage;
            await LoadAsync();
            ErrorMessage ??= error; // odświeżenie listy czyści błąd — zachowujemy informację o pominiętych zdjęciach
        }
    }

    private async Task DeleteSampleAsync(MyFaceSampleDto sample)
    {
        if (!await dialogs.ConfirmAsync("Usuń zdjęcie", "Usunąć to zdjęcie twarzy?", "Usuń"))
            return;
        await RunAsync(() => api.DeleteMySampleAsync(sample.Id));
        await LoadAsync();
    }
}
