namespace Guardian.APP;

/// <summary>Trasy nawigacji Shell. „//” = zastąpienie stosu (np. po zalogowaniu nie da się cofnąć do logowania).</summary>
public static class Routes
{
    public const string Startup = "//startup";
    public const string Login = "//login";
    public const string Main = "//main/incidents";
    public const string MyFace = "//main/myface";
    public const string Register = "register";
    public const string ServerSettings = "server";
    public const string IncidentDetails = "incident";
    public const string Members = "members";

    public static string Incident(Guid id) => $"{IncidentDetails}?id={id}";
    public static string FamilyMembers(Guid familyId) => $"{Members}?familyId={familyId}";
}
