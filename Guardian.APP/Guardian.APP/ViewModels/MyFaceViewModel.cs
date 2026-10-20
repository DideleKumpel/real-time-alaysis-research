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
    private Task TakePhotoAsync() => AddPhotoAsync(() => MediaPicker.Default.CapturePhotoAsync());

    [RelayCommand]
    private Task PickPhotoAsync() => AddPhotoAsync(async () => (await MediaPicker.Default.PickPhotosAsync())?.FirstOrDefault());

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

    private async Task AddPhotoAsync(Func<Task<FileResult?>> pick)
    {
        Info = null;
        FileResult? photo;
        try
        {
            photo = await pick();
        }
        catch (PermissionException)
        {
            ErrorMessage = "Brak zgody na użycie aparatu lub galerii.";
            return;
        }
        if (photo is null)
            return;

        await RunAsync(async () =>
        {
            FacePhoto processed;
            try
            {
                processed = await processor.ProcessAsync(photo);
            }
            catch (Exception)
            {
                ErrorMessage = "Nie udało się odczytać zdjęcia — wybierz inne.";
                return;
            }
            if (processed.Problem is not null)
            {
                ErrorMessage = processed.Problem; // kontrola jakości na telefonie — zdjęcie nie jest wysyłane
                return;
            }
            await api.UploadMySampleAsync(processed.Jpeg, Guid.CreateVersion7());
            Info = "Zdjęcie wysłane. Komputer z Guardian przetworzy je przy najbliższej synchronizacji (do 30 s).";
        });
        if (!HasError)
            await LoadAsync();
    }

    private async Task DeleteSampleAsync(MyFaceSampleDto sample)
    {
        if (!await dialogs.ConfirmAsync("Usuń zdjęcie", "Usunąć to zdjęcie twarzy?", "Usuń"))
            return;
        await RunAsync(() => api.DeleteMySampleAsync(sample.Id));
        await LoadAsync();
    }
}
