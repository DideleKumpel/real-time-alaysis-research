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

    public const string Notifications = "";
    public const string NotificationsActive = "";
    public const string Face = "";
    public const string Person = "";
    public const string Shield = "";
    public const string VerifiedUser = "";
    public const string Videocam = "";
    public const string Play = "";
    public const string Camera = "";
    public const string Gallery = "";
    public const string Delete = "";
    public const string DeleteForever = "";
    public const string Logout = "";
    public const string Login = "";
    public const string Lock = "";
    public const string Mail = "";
    public const string Badge = "";
    public const string Group = "";
    public const string CheckCircle = "";
    public const string Cancel = "";
    public const string Schedule = "";
    public const string Error = "";
    public const string Warning = "";
    public const string Info = "";
    public const string Server = "";
    public const string Refresh = "";
    public const string DoneAll = "";
    public const string PersonAdd = "";
    public const string Key = "";
    public const string Family = "";
    public const string Location = "";
    public const string Save = "";
    public const string CloudOff = "";
}
