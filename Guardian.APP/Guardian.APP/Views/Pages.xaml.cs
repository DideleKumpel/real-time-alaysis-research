using CommunityToolkit.Maui.Core;
using Guardian.APP.ViewModels;

namespace Guardian.APP.Views;

public partial class StartupPage : ContentPage
{
    private readonly StartupViewModel _viewModel;

    public StartupPage(StartupViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = _viewModel = viewModel;
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        await _viewModel.StartAsync();
    }
}

public partial class LoginPage : ContentPage
{
    public LoginPage(LoginViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = viewModel;
    }
}

public partial class RegisterPage : ContentPage
{
    public RegisterPage(RegisterViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = viewModel;
    }
}

public partial class ServerSettingsPage : ContentPage
{
    public ServerSettingsPage(ServerSettingsViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = viewModel;
    }
}

public partial class IncidentsPage : ContentPage
{
    private readonly IncidentsViewModel _viewModel;
    private bool _loaded;

    public IncidentsPage(IncidentsViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = _viewModel = viewModel;
    }

    /// <summary>Pierwsze wejście ładuje listę; powrót ze szczegółów aktualizuje element komunikatem (bez przeładowania).</summary>
    protected override async void OnAppearing()
    {
        base.OnAppearing();
        if (_loaded)
            return;
        _loaded = true;
        await _viewModel.LoadAsync();
    }
}

public partial class IncidentDetailsPage : ContentPage
{
    private readonly IncidentDetailsViewModel _viewModel;
    private TimeSpan? _resumeAt;

    public IncidentDetailsPage(IncidentDetailsViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = _viewModel = viewModel;
        Player.MediaFailed += OnMediaFailed;
        Player.MediaOpened += OnMediaOpened;
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        await _viewModel.LoadAsync();
    }

    protected override void OnDisappearing()
    {
        base.OnDisappearing();
        Player.Stop();
    }

    /// <summary>Podpisany link wygasł (≈15 min) — nowy link i kontynuacja od tej samej pozycji.</summary>
    private async void OnMediaFailed(object? sender, MediaFailedEventArgs e)
    {
        _resumeAt = Player.Position;
        await _viewModel.RenewVideoAsync();
    }

    private async void OnMediaOpened(object? sender, EventArgs e)
    {
        if (_resumeAt is { } position && position > TimeSpan.Zero)
        {
            _resumeAt = null;
            await Player.SeekTo(position);
        }
    }
}

public partial class MyFacePage : ContentPage
{
    private readonly MyFaceViewModel _viewModel;

    public MyFacePage(MyFaceViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = _viewModel = viewModel;
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        await _viewModel.LoadAsync(); // statusy zdjęć zmieniają się po przetworzeniu przez stację
    }
}

public partial class ProfilePage : ContentPage
{
    private readonly ProfileViewModel _viewModel;

    public ProfilePage(ProfileViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = _viewModel = viewModel;
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        await _viewModel.LoadAsync();
    }
}

public partial class MembersPage : ContentPage
{
    private readonly MembersViewModel _viewModel;

    public MembersPage(MembersViewModel viewModel)
    {
        InitializeComponent();
        BindingContext = _viewModel = viewModel;
    }

    protected override async void OnAppearing()
    {
        base.OnAppearing();
        await _viewModel.LoadAsync();
    }
}
