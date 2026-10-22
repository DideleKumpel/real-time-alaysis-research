using Guardian.APP.Resources.Styles;

namespace Guardian.APP.Services;

/// <summary>Wybór motywu w ustawieniach (Profil → Wygląd).</summary>
public enum ThemeMode
{
    Dark,
    Light,
    System,
}

/// <summary>
/// Jasny / ciemny motyw: zapamiętany wybór (Preferences), podmiana palety kolorów w zasobach aplikacji
/// (DarkTheme.xaml ↔ LightTheme.xaml) i kolory pasków systemowych Androida. Widoki używają {DynamicResource},
/// więc zmiana działa od razu, bez restartu. Domyślnie ciemny — jak aplikacja desktopowa.
/// </summary>
public sealed class ThemeService
{
    private const string Key = "guardian.theme";

    public ThemeMode Mode
    {
        get => Enum.TryParse<ThemeMode>(Preferences.Default.Get(Key, nameof(ThemeMode.Dark)), out var mode) ? mode : ThemeMode.Dark;
        private set => Preferences.Default.Set(Key, value.ToString());
    }

    /// <summary>Motyw faktycznie widoczny (dla „Jak w systemie” — bieżące ustawienie telefonu).</summary>
    public static bool IsDark => Application.Current?.RequestedTheme != AppTheme.Light;

    /// <summary>Wywoływane raz przy starcie aplikacji (przed utworzeniem pierwszej strony).</summary>
    public void Initialize(Application app)
    {
        app.RequestedThemeChanged += (_, _) =>
        {
            if (Mode == ThemeMode.System)
                MainThread.BeginInvokeOnMainThread(() => ApplyPalette(app));
        };
        Apply(app, Mode);
    }

    public void SetMode(ThemeMode mode)
    {
        Mode = mode;
        if (Application.Current is { } app)
            Apply(app, mode);
    }

    /// <summary>Po utworzeniu okna Androida (przy starcie aplikacji okna jeszcze nie ma) — MainActivity.</summary>
    public static void RefreshSystemBars() => UpdateSystemBars(IsDark);

    private static void Apply(Application app, ThemeMode mode)
    {
        // UserAppTheme ustawia też motyw okien systemowych (np. dialogi potwierdzenia).
        app.UserAppTheme = mode switch
        {
            ThemeMode.Light => AppTheme.Light,
            ThemeMode.Dark => AppTheme.Dark,
            _ => AppTheme.Unspecified,
        };
        ApplyPalette(app);
    }

    private static void ApplyPalette(Application app)
    {
        var dark = IsDark;
        var merged = app.Resources.MergedDictionaries;
        var current = merged.FirstOrDefault(d => d is DarkTheme or LightTheme);
        if (current is not null && (current is DarkTheme) == dark)
        {
            UpdateSystemBars(dark);
            return;
        }
        if (current is not null)
            merged.Remove(current);
        merged.Add(dark ? new DarkTheme() : new LightTheme());
        UpdateSystemBars(dark);
    }

    /// <summary>Pasek stanu i nawigacji Androida w kolorze tła, z ikonami czytelnymi na tym tle.</summary>
    private static void UpdateSystemBars(bool dark)
    {
#if ANDROID
        if (Platform.CurrentActivity?.Window is not { } window)
            return;
        var background = Android.Graphics.Color.ParseColor(dark ? "#0F172A" : "#F1F5F9");
#pragma warning disable CA1422 // od Androida 15 (edge-to-edge) kolor paska jest ignorowany — zostaje kolor ikon
        window.SetStatusBarColor(background);
        window.SetNavigationBarColor(background);
#pragma warning restore CA1422
        if (AndroidX.Core.View.WindowCompat.GetInsetsController(window, window.DecorView) is not { } insets)
            return;
        insets.AppearanceLightStatusBars = !dark;
        insets.AppearanceLightNavigationBars = !dark;
#endif
    }
}
