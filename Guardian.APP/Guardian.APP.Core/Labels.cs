using Guardian.API.Models.Enums;

namespace Guardian.APP.Core;

/// <summary>Polskie nazwy wartości z API (te same co w aplikacji desktopowej).</summary>
public static class Labels
{
    public static string Reason(IncidentReason reason) => reason switch
    {
        IncidentReason.UnknownFace => "Obca osoba",
        _ => "Osoba bez widocznej twarzy",
    };

    public static string Status(IncidentStatus status) => status switch
    {
        IncidentStatus.Confirmed => "Potwierdzone",
        IncidentStatus.FalseAlarm => "Fałszywy alarm",
        _ => "Nowe",
    };

    public static string Role(FamilyRole role) => role switch
    {
        FamilyRole.Owner => "Właściciel",
        FamilyRole.Admin => "Administrator",
        _ => "Członek rodziny",
    };

    public static string Sample(FaceSampleStatus status, string? rejectionReason) => status switch
    {
        FaceSampleStatus.Accepted => "Przyjęte — jesteś rozpoznawany przez kamery",
        FaceSampleStatus.Rejected => $"Odrzucone: {rejectionReason ?? "zdjęcie nie nadaje się do rozpoznawania"}",
        _ => "Czeka na komputer z Guardian",
    };
}
