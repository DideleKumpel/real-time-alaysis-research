using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Guardian.API.Models.Dtos;
using Guardian.APP.Core;
using Guardian.APP.Core.Api;
using Guardian.APP.Core.Session;
using Guardian.APP.Services;

namespace Guardian.APP.ViewModels;

/// <summary>Rodzina na ekranie profilu: powiadomienia (przełącznik), domownicy, opuszczenie.</summary>
public sealed partial class FamilyRow : ObservableObject
{
    private readonly Func<FamilyRow, bool, Task> _setNotifications;
    private bool _loading = true;

    public FamilyRow(FamilyDto family, bool notificationsEnabled, Func<FamilyRow, bool, Task> setNotifications,
        Func<FamilyRow, Task> leave, Func<FamilyRow, Task> members)
    {
        Id = family.Id;
        Name = family.Name;
        Role = Labels.Role(family.Role);
        _notificationsEnabled = notificationsEnabled;
        _setNotifications = setNotifications;
        LeaveCommand = new AsyncRelayCommand(() => leave(this));
        MembersCommand = new AsyncRelayCommand(() => members(this));
        _loading = false;
    }

    public Guid Id { get; }
    public string Name { get; }
    public string Role { get; }
    public IAsyncRelayCommand LeaveCommand { get; }
    public IAsyncRelayCommand MembersCommand { get; }

    [ObservableProperty]
    private bool _notificationsEnabled;

    partial void OnNotificationsEnabledChanged(bool value)
    {
        if (!_loading)
            _ = _setNotifications(this, value);
    }

    /// <summary>Cofnięcie przełącznika po błędzie, bez ponownego wywołania API.</summary>
    public void Revert(bool value)
    {
        _loading = true;
        NotificationsEnabled = value;
        _loading = false;
    }
}

/// <summary>Opcja motywu w ustawieniach „Wygląd” (przycisk w przełączniku segmentowym).</summary>
public sealed partial class ThemeOption(ThemeMode mode, string label, string icon, Action<ThemeOption> select) : ObservableObject
{
    public ThemeMode Mode { get; } = mode;
    public string Label { get; } = label;
    public string Icon { get; } = icon;

    [ObservableProperty]
    private bool _isSelected;

    [RelayCommand]
    private void Select() => select(this);
}

/// <summary>Profil: dane konta, hasło, rodziny i powiadomienia, dołączenie kodem, wygląd, serwer, wylogowanie, usunięcie konta.</summary>
public sealed partial class ProfileViewModel : ViewModelBase
{
    private readonly GuardianApi api;
    private readonly SessionService session;
    private readonly SessionCoordinator coordinator;
    private readonly FamilyState families;
    private readonly IDialogs dialogs;
    private readonly ThemeService theme;

    public ProfileViewModel(GuardianApi api, SessionService session, SessionCoordinator coordinator,
        FamilyState families, IDialogs dialogs, ThemeService theme)
    {
        this.api = api;
        this.session = session;
        this.coordinator = coordinator;
        this.families = families;
        this.dialogs = dialogs;
        this.theme = theme;

        ThemeOptions =
        [
            new(ThemeMode.Dark, "Ciemny", Icons.DarkMode, SelectTheme),
            new(ThemeMode.Light, "Jasny", Icons.LightMode, SelectTheme),
            new(ThemeMode.System, "Systemowy", Icons.Contrast, SelectTheme),
        ];
        foreach (var option in ThemeOptions)
            option.IsSelected = option.Mode == theme.Mode;
    }

    public ObservableCollection<FamilyRow> Families { get; } = [];

    /// <summary>Motyw aplikacji: ciemny (domyślny), jasny albo zgodny z ustawieniem telefonu.</summary>
    public IReadOnlyList<ThemeOption> ThemeOptions { get; }

    private void SelectTheme(ThemeOption selected)
    {
        foreach (var option in ThemeOptions)
            option.IsSelected = option == selected;
        theme.SetMode(selected.Mode);
    }

    [ObservableProperty]
    private string _email = "";

    [ObservableProperty]
    private string _firstName = "";

    [ObservableProperty]
    private string _lastName = "";

    [ObservableProperty]
    private string _currentPassword = "";

    [ObservableProperty]
    private string _newPassword = "";

    [ObservableProperty]
    private string _newPasswordRepeat = "";

    [ObservableProperty]
    private string _joinCode = "";

    [ObservableProperty]
    private string _deletePassword = "";

    [ObservableProperty]
    private string? _info;

    [RelayCommand]
    public Task LoadAsync() => RunAsync(async () =>
    {
        var me = await api.GetMeAsync();
        Email = me.Email;
        FirstName = me.FirstName;
        LastName = me.LastName;
        await families.RefreshAsync();

        Families.Clear();
        foreach (var family in families.Families)
        {
            var members = await api.GetMembersAsync(family.Id);
            var self = members.FirstOrDefault(m => m.UserId == me.Id);
            Families.Add(new FamilyRow(family, self?.NotificationsEnabled ?? true, SetNotificationsAsync, LeaveAsync, OpenMembersAsync));
        }
    });

    [RelayCommand]
    private Task SaveNameAsync() => RunAsync(async () =>
    {
        if (string.IsNullOrWhiteSpace(FirstName) || string.IsNullOrWhiteSpace(LastName))
        {
            ErrorMessage = "Podaj imię i nazwisko.";
            return;
        }
        await api.UpdateMeAsync(FirstName, LastName);
        Info = "Zapisano imię i nazwisko.";
    });

    /// <summary>API unieważnia wszystkie sesje po zmianie hasła — od razu logujemy się nowym hasłem.</summary>
    [RelayCommand]
    private Task ChangePasswordAsync() => RunAsync(async () =>
    {
        if (NewPassword.Length < 8)
        {
            ErrorMessage = "Nowe hasło musi mieć co najmniej 8 znaków.";
            return;
        }
        if (NewPassword != NewPasswordRepeat)
        {
            ErrorMessage = "Nowe hasła nie są takie same.";
            return;
        }
        await api.ChangePasswordAsync(CurrentPassword, NewPassword);
        await session.LoginAsync(Email, NewPassword);
        CurrentPassword = NewPassword = NewPasswordRepeat = "";
        Info = "Hasło zmienione. Inne urządzenia zostały wylogowane.";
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
            var family = await api.JoinFamilyAsync(JoinCode);
            JoinCode = "";
            Info = $"Dołączono do rodziny „{family.Name}”.";
        });
        if (!HasError)
            await LoadAsync();
    }

    [RelayCommand]
    private Task OpenServerSettingsAsync() => GoToAsync(Routes.ServerSettings);

    [RelayCommand]
    private async Task LogoutAsync()
    {
        await coordinator.SignOutAsync();
        await GoToAsync(Routes.Login);
    }

    [RelayCommand]
    private async Task DeleteAccountAsync()
    {
        if (string.IsNullOrEmpty(DeletePassword))
        {
            ErrorMessage = "Wpisz hasło, aby potwierdzić usunięcie konta.";
            return;
        }
        if (!await dialogs.ConfirmAsync("Usuń konto",
                "Konto, członkostwa w rodzinach i dane twarzy zostaną trwale usunięte. Kontynuować?", "Usuń konto"))
            return;
        await RunAsync(async () =>
        {
            await api.DeleteAccountAsync(DeletePassword);
            await session.LogoutAsync();
            families.Clear();
            await GoToAsync(Routes.Login);
        });
        DeletePassword = "";
    }

    private async Task SetNotificationsAsync(FamilyRow row, bool enabled)
    {
        try
        {
            await api.SetNotificationsAsync(row.Id, enabled);
        }
        catch (Exception ex) when (ex is ApiException or ApiUnavailableException)
        {
            row.Revert(!enabled);
            ErrorMessage = ErrorMessages.Describe(ex);
        }
    }

    private async Task LeaveAsync(FamilyRow row)
    {
        if (!await dialogs.ConfirmAsync("Opuść rodzinę", $"Opuścić rodzinę „{row.Name}”? Stracisz dostęp do jej zdarzeń i alertów.", "Opuść"))
            return;
        await RunAsync(() => api.LeaveFamilyAsync(row.Id));
        if (!HasError)
            await LoadAsync();
    }

    private Task OpenMembersAsync(FamilyRow row) => GoToAsync(Routes.FamilyMembers(row.Id));
}

/// <summary>Domownicy rodziny (podgląd — zarządza nimi administrator w aplikacji desktopowej).</summary>
public sealed partial class MembersViewModel(GuardianApi api, FamilyState families) : ViewModelBase, IQueryAttributable
{
    private Guid _familyId;

    public ObservableCollection<MemberRow> Members { get; } = [];

    [ObservableProperty]
    private string _familyName = "";

    public void ApplyQueryAttributes(IDictionary<string, object> query)
    {
        if (query.TryGetValue("familyId", out var value) && Guid.TryParse(value?.ToString(), out var id))
            _familyId = id;
    }

    [RelayCommand]
    public Task LoadAsync() => RunAsync(async () =>
    {
        FamilyName = families.NameOf(_familyId);
        var members = await api.GetMembersAsync(_familyId);
        Members.Clear();
        foreach (var member in members.OrderBy(m => m.Role).ThenBy(m => m.LastName))
            Members.Add(new MemberRow($"{member.FirstName} {member.LastName}", member.Email,
                Labels.Role(member.Role) + (member.HasFaceProfile ? " · profil twarzy" : "")));
    });
}

public sealed record MemberRow(string Name, string Email, string Details);
