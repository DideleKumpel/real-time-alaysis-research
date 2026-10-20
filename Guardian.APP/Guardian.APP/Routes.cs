namespace Guardian.APP;

/// <summary>Trasy nawigacji Shell. „//” = zastąpienie stosu (np. po zalogowaniu nie da się cofnąć do logowania).</summary>
public static class Routes
{
    public const string Startup = "//startup";
    public const string Login = "//login";
    public const string Home = "//home";
    public const string Register = "register";
    public const string ServerSettings = "server";
}
