namespace Guardian.APP;

/// <summary>
/// Paleta wspólna z aplikacją desktopową (Guardian.Desktop/app/views/components.py → COLORS): ciemny motyw „slate”
/// i niebieski akcent. Te same wartości są w Resources/Styles/Colors.xaml — tu dla kolorów liczonych w ViewModelach.
/// </summary>
public static class Palette
{
    public static readonly Color Ok = Color.FromArgb("#22C55E");
    public static readonly Color Warn = Color.FromArgb("#FBBF24");
    public static readonly Color Danger = Color.FromArgb("#EF4444");
    public static readonly Color Alert = Color.FromArgb("#F97316");
    public static readonly Color Subtle = Color.FromArgb("#94A3B8");
}

/// <summary>
/// Ikony z fontu Google Material Icons Round (Resources/Fonts/MaterialIconsRound-Regular.otf, licencja Apache 2.0,
/// github.com/google/material-design-icons). W XAML: <c>Glyph="{x:Static app:Icons.Face}"</c>.
/// </summary>
public static class Icons
{
    public const string FontFamily = "MaterialIcons";

    public const string Notifications = "\ue7f4";
    public const string NotificationsActive = "\ue7f7";
    public const string Face = "\ue87c";
    public const string Person = "\ue7fd";
    public const string Shield = "\ue9e0";
    public const string VerifiedUser = "\ue8e8";
    public const string Videocam = "\ue04b";
    public const string Play = "\ue037";
    public const string Camera = "\ue412";
    public const string Gallery = "\ue413";
    public const string Delete = "\ue872";
    public const string DeleteForever = "\ue92b";
    public const string Logout = "\ue9ba";
    public const string Login = "\uea77";
    public const string Lock = "\ue897";
    public const string Mail = "\ue158";
    public const string Badge = "\uea67";
    public const string Group = "\ue7ef";
    public const string CheckCircle = "\ue86c";
    public const string Cancel = "\ue5c9";
    public const string Schedule = "\ue8b5";
    public const string Error = "\ue000";
    public const string Warning = "\ue002";
    public const string Info = "\ue88e";
    public const string Server = "\ue875";
    public const string Refresh = "\ue5d5";
    public const string DoneAll = "\ue877";
    public const string PersonAdd = "\ue7fe";
    public const string Key = "\ue73c";
    public const string Family = "\uf1a2";
    public const string Location = "\ue0c8";
    public const string Save = "\ue161";
    public const string CloudOff = "\ue2c1";
}
